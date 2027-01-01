"""Haas mobile weights. A matrix stores integer codes and two fp16 scale vectors."""

import ctypes
import os
from functools import cache
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# 量子化した1行列は、重みの名前（key）に次の接尾辞を付けて持つ。lengthsは列を組に分けた行列だけ、
# binsはhaas-rans-v2で列の組の番号を持つ行列だけにある
ROW, COL, CODES, LENGTHS, FREQ, BINS = ".row", ".col", ".codes", ".lengths", ".freq", ".bins"
MATRIX_SUFFIXES = (ROW, COL, CODES, LENGTHS, FREQ, BINS)


def compressed_keys(names):
    """重みの名前の並びから、量子化して持っている行列のkeyを取り出す。"""
    return [name.removesuffix(CODES) for name in names if name.endswith(CODES)]


@cache
def codec():
    try:
        lib = ctypes.CDLL(os.environ.get("HAAS_CODEC", str(Path(__file__).with_name("mobile_codec.dylib"))))
    except OSError as exc:
        raise ImportError("Build mobile_codec.cpp and set HAAS_CODEC to the library path (see docs/mobile.md)") from exc
    for fn in (lib.pack_codes, lib.unpack_codes):
        fn.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
        fn.restype = ctypes.c_int
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    lib.haas_unpack_matrix.argtypes = (pointer, integer, pointer, pointer, pointer, integer, integer, integer, pointer)
    lib.haas_unpack_matrix.restype = integer
    if hasattr(lib, "haas_unpack_indexed"):
        lib.haas_unpack_indexed.argtypes = (pointer, integer, pointer, pointer, pointer, integer, integer, pointer)
        lib.haas_unpack_indexed.restype = integer
    return lib


def pack(codes):
    a = np.ascontiguousarray(codes, dtype=np.int8).view(np.uint8)
    counts = np.bincount(a.ravel(), minlength=256)
    exact = counts * ((1 << 14) / a.size)
    freq = np.maximum(np.floor(exact), counts > 0).astype(np.uint16)
    gap = (1 << 14) - int(freq.sum())
    if gap > 0:
        freq[np.argsort(freq - exact)[:gap]] += 1
    elif gap < 0:
        freq[counts.argmax()] = int(freq.max()) + gap
    out = np.empty(2 * a.size + 4, np.uint8)
    offset = codec().pack_codes(a.ctypes.data, a.size, freq.ctypes.data, out.ctypes.data, out.size)
    if offset < 0:
        raise ValueError("invalid codes")
    return mx.array(out[offset:]), mx.array(freq)


def unpack(data, freq, shape):
    data, freq = np.ascontiguousarray(data), np.ascontiguousarray(freq)
    if freq.dtype != np.uint16 or freq.shape != (256,) or data.dtype != np.uint8 or data.ndim != 1:
        raise ValueError("invalid code stream")
    out = np.empty(shape, dtype=np.int8)
    if codec().unpack_codes(data.ctypes.data, data.size, freq.ctypes.data, out.ctypes.data, out.size):
        raise ValueError("corrupt code stream")
    return mx.array(out)


def pack_matrix(codes, col):
    """Sort by fp16 step and model eight equal-width groups independently."""
    order = np.argsort(col, kind="stable")
    chunks = np.split(np.ascontiguousarray(codes[:, order]), 8, axis=1)
    streams, tables = zip(*(pack(chunk) for chunk in chunks), strict=True)
    return mx.concatenate(streams), mx.stack(tables), mx.array([s.size for s in streams])


def trim_frequencies(table):
    """Keep symbols [0, k) and [-k, 0), dropping only unused bins."""
    a = np.asarray(table)
    if a.shape not in ((8, 256), (16, 256)) or a.dtype != np.uint16:
        raise ValueError("expected eight or sixteen full frequency tables")
    used = np.flatnonzero(np.any(a, axis=0))
    k = int(np.minimum(used + 1, 256 - used).max(initial=1))
    return mx.array(np.concatenate((a[:, :k], a[:, -k:]), axis=1))


def expand_frequencies(table):
    """Rebuild the 256-entry tables expected by haas_unpack_matrix."""
    if table.ndim != 2 or table.shape[0] not in (8, 16) or table.dtype != np.uint16:
        raise ValueError("invalid frequency table")
    width = table.shape[1]
    if width < 2 or width > 256 or width % 2:
        raise ValueError("invalid frequency width")
    if width == 256:
        return table
    k = width // 2
    full = np.zeros((table.shape[0], 256), np.uint16)
    full[:, :k], full[:, -k:] = table[:, :k], table[:, k:]
    return full


def decode_matrix(weights, key):
    row = weights[key + ROW]
    col = np.ascontiguousarray(weights[key + COL])
    data = np.ascontiguousarray(weights[key + CODES])
    freq = np.ascontiguousarray(weights[key + FREQ])
    if col.dtype != np.float16 or col.ndim != 1 or row.dtype != mx.float16 or max(row.size, col.size) > 4096:
        raise ValueError(f"invalid scales for {key}")
    if data.dtype != np.uint8 or data.ndim != 1 or data.size >= 2**31 or freq.dtype != np.uint16:
        raise ValueError(f"invalid code stream for {key}")
    if key + LENGTHS not in weights:
        return unpack(data, freq, (row.size, col.size))
    lengths = np.ascontiguousarray(weights[key + LENGTHS])
    freq = expand_frequencies(freq)
    indexed = key + BINS in weights
    groups = 16 if indexed else 8
    if lengths.shape != (groups,) or lengths.dtype != np.int32 or freq.shape[0] != groups:
        raise ValueError("invalid grouped stream")
    out = np.empty((row.size, col.size), np.int8)
    stream = (data.ctypes.data, data.size, freq.ctypes.data, lengths.ctypes.data)
    target = (row.size, col.size, out.ctypes.data)
    if indexed:
        bins = np.ascontiguousarray(weights[key + BINS])
        if bins.dtype != np.uint8 or bins.shape != (col.size // 2,):
            raise ValueError("invalid column labels")
        if not hasattr(codec(), "haas_unpack_indexed"):
            raise ImportError("Rebuild mobile_codec.cpp to read haas-rans-v2")
        rc = codec().haas_unpack_indexed(*stream, bins.ctypes.data, *target)
    else:
        rc = codec().haas_unpack_matrix(*stream, col.ctypes.data, 8, *target)
    if rc:
        raise ValueError(f"corrupt grouped stream for {key}")
    return mx.array(out)


def restore(weights):
    for key in compressed_keys(weights):
        codes = decode_matrix(weights, key)
        weights.pop(key + CODES)
        weights.pop(key + FREQ)
        weights.pop(key + LENGTHS, None)
        weights.pop(key + BINS, None)
        row = weights.pop(key + ROW)
        col = weights.pop(key + COL)
        weights[key] = (codes.reshape(row.shape[0], -1) * row.reshape(-1, 1).astype(mx.float32) * col).reshape(
            *row.shape, col.size
        )
    return weights


@mx.compile
def _expand(q, row, col):
    return (q * row[:, None].astype(mx.float32) * col).astype(mx.bfloat16)


class ExpandedPointwise(nn.Conv1d):
    """Preserve checkpoint shape but use the same bf16 reduction order as CompactLinear."""

    def __call__(self, x):
        return x @ self.weight[:, 0, :].T


class CompactLinear(nn.Module):
    """Store signed bytes. Reconstruct just the current matrix for the matmul."""

    def __init__(self, m, n):
        super().__init__()
        self.q = mx.zeros((m, n), dtype=mx.int8)
        self.row = mx.ones((m,), dtype=mx.float16)
        self.col = mx.ones((n,), dtype=mx.float16)

    def __call__(self, x):
        return x @ _expand(self.q, self.row, self.col).T


def prepare_encoder(module, weights, compact):
    for name, layer in module.named_modules():
        if not name.startswith("encoder.layers.") or name + ".weight" + CODES not in weights:
            continue
        key = name + ".weight"
        if not isinstance(layer, nn.Linear | nn.Conv1d) or "bias" in layer:
            raise ValueError(f"unexpected compressed module {name}")
        m, n = layer.weight.shape[0], layer.weight.shape[-1]
        if layer.weight.size != m * n or weights[key + ROW].size != m or weights[key + COL].size != n:
            raise ValueError(f"bad shape {key}")
        _, _, index, parent, child = name.split(".")
        if not compact:
            if isinstance(layer, nn.Conv1d):
                module.encoder.layers[int(index)][parent][child] = ExpandedPointwise(n, m, 1, bias=False)
            continue
        weights[name + ".q"] = decode_matrix(weights, key)
        weights[name + ".row"] = weights.pop(key + ROW).flatten()
        weights[name + ".col"] = weights.pop(key + COL)
        for suffix in (CODES, FREQ, LENGTHS):
            del weights[key + suffix]
        weights.pop(key + BINS, None)
        module.encoder.layers[int(index)][parent][child] = CompactLinear(m, n)
