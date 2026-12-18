"""Build an activation-calibrated Haas checkpoint on Apple Silicon."""

import argparse
import ctypes
import json
import math
import shutil
import time
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from haas_ja_local.audio import load_audio
from haas_ja_local.features import log_mel
from haas_ja_local.mlx_model import HaasMLX, rel_positional_encoding
from haas_ja_local.mobile import codec, pack, pack_matrix


def calibrate(model, paths, frames):
    features = []
    for path in paths:
        audio = load_audio(path)
        if len(audio) < 16000:
            raise ValueError(f"Too short: {path}")
        crop = np.resize(audio, frames * 1280)
        mel, _ = log_mel(crop, model.window_np, model.fb_np, model.config)
        features.append(mel.T)
    mel = mx.array(np.stack(features)).astype(mx.bfloat16)
    pre = model.module.encoder.pre_encode
    xs = [pre(chunk, frames * 8)[:, :frames] for chunk in mx.split(mel, len(paths) // 8)]
    x = mx.concatenate(xs) * math.sqrt(model.config.d_model)
    mx.eval(x)
    return x


class Recorder(nn.Module):
    def __init__(self, layer, name, records):
        super().__init__()
        self.layer = layer
        self.name = name
        self._records = records

    def __call__(self, x):
        self._records[self.name] = x
        return self.layer(x)


def observe(layer, x, pos):
    inputs = {}
    for name, mod in layer.named_modules():
        if isinstance(mod, nn.Linear | nn.Conv1d) and mod.weight.size >= 1024**2:
            parent, key = name.split(".")
            layer[parent][key] = Recorder(mod, name + ".weight", inputs)
    y = layer(x, pos)
    for name in inputs:
        parent, key, _ = name.split(".")
        layer[parent][key] = layer[parent][key].layer
    mx.eval(y, inputs)
    return y, inputs


def cholesky(x, damp):
    x = x.reshape(-1, x.shape[-1]).astype(mx.float32)
    h = np.array((x.T @ x) / x.shape[0])
    n = h.shape[0]
    h.flat[:: n + 1] += damp * np.mean(h.diagonal())
    # Put high-energy channels first. Remaining channels absorb rounding errors.
    order = np.argsort(h.diagonal())
    a = np.ascontiguousarray(h[np.ix_(order, order)])
    info = codec().reverse_chol(ctypes.c_void_p(a.ctypes.data), n)
    if info:
        raise ValueError(f"Cholesky failed {x.shape} {info} {h.max()} {h.min()} {h.dtype}")
    return np.tril(a)[::-1, ::-1], order[::-1]


def quantize(w, factor, chol=None):
    m, n = w.shape
    row = np.maximum(np.sqrt(np.mean(w**2, axis=1)), 1e-5)
    if chol is None:
        row = (row * factor).astype(np.float16)
        col = np.ones(n, np.float16)
        q = np.clip(np.rint(w / row[:, None]), -127, 127).astype(np.int8)
    else:
        u, order = chol
        diag = u.diagonal()
        scale = (np.exp(np.log(diag).mean()) / diag) ** 0.75
        scale = np.clip(scale, 0.08, 10)
        row = (row * factor).astype(np.float16)
        col = scale.astype(np.float16)
        # Solve in code units. Normalize each column of diag(scale) @ U.
        upper = np.ascontiguousarray(u * col[:, None] / (diag * col))
        normalized = np.ascontiguousarray(w[:, order] / row[:, None] / col)
        work = np.stack([normalized, normalized])
        result = np.empty_like(normalized)
        ptr = ctypes.c_void_p
        codec().feedback(ptr(work.ctypes.data), ptr(upper.ctypes.data), m, n, ptr(result.ctypes.data))
        inverse = np.argsort(order)
        q = np.ascontiguousarray(result.astype(np.int8)[:, inverse])
        col = col[inverse]
    return q, row, col


def store(out, key, shape, quant):
    q, row, col = quant
    if key.startswith("encoder.layers."):
        out[key + ".codes"], out[key + ".freq"], out[key + ".lengths"] = pack_matrix(q, col)
    else:
        out[key + ".codes"], out[key + ".freq"] = pack(q)
    out[key + ".row"] = mx.array(row.reshape(shape[:-1]))
    out[key + ".col"] = mx.array(col)
    return out[key + ".codes"].size * 8 / q.size


def size(weights):
    return sum(a.nbytes for a in weights.values())


def build(args):
    start = time.monotonic()
    factors = None
    if args.allocation:
        factors = json.loads(args.allocation.read_text())["factors"]
        if len(factors) != 264 or any(not 0.3 <= v <= 3.0 for v in factors.values()):
            raise ValueError("Invalid sensitivity factors")
    model = HaasMLX.load(args.source, cache_limit_bytes=4 << 30)
    if model.config.quantization or model.config.mobile_format:
        raise ValueError("Use bf16 input")
    paths = sorted(args.train.glob("*.wav"))[: args.samples]
    if len(paths) != args.samples or args.samples % 8:
        raise ValueError("Need the requested number of train wav files (multiple of 8)")
    x = calibrate(model, paths, args.frames)
    pos = rel_positional_encoding(args.frames, model.config.d_model, x.dtype)
    raw = mx.load(str(args.source / "model.safetensors"))
    out = {}
    for name, a in raw.items():
        if name.startswith("encoder.layers.") and a.size >= 1024**2:
            continue
        if a.size >= 16384 and a.ndim == 2 and not name.startswith("preprocessor"):
            factor = 0.18 if name.startswith("encoder") else 0.08
            if args.reduce_aux:
                factor = 0.24 if name.startswith("encoder") else 0.16
            store(out, name, a.shape, quantize(np.array(a.astype(mx.float32)), factor))
        else:
            out[name] = a
    print("fixed", size(out), flush=True)
    for i, layer in enumerate(model.module.encoder.layers):
        x, inputs = observe(layer, x, pos)
        weights = dict(tree_flatten(layer.parameters()))
        bits = {}
        for key, activation in inputs.items():
            a = weights[key]
            w = np.array(a.astype(mx.float32)).reshape(a.shape[0], -1)
            is_pos = "linear_pos" in key
            if is_pos:
                activation = rel_positional_encoding(384, 1024, mx.bfloat16)
            chol = cholesky(activation, 0.002 if is_pos else 0.005)
            factor = args.step * (2.0 if is_pos else 0.93 if i in (0, 1, 22, 23) else 1.02)
            if factors is not None:
                factor *= factors[f"encoder.layers.{i}." + key]
            quant = quantize(w, factor, chol)
            bits[key] = round(store(out, f"encoder.layers.{i}." + key, a.shape, quant), 3)
        print(i, size(out), round(time.monotonic() - start, 2), list(bits.values()), flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    mx.save_safetensors(str(args.out / "model.safetensors"), out)
    replace(model.config, mobile_format="haas-rans-v1", beam_width=6).to_json(args.out / "config.json")
    for file in ("tokenizer.model", "LICENSE", "NOTICE"):
        shutil.copyfile(args.source / file, args.out / file)
    print("total", sum(p.stat().st_size for p in args.out.iterdir()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=384)
    parser.add_argument("--frames", type=int, default=128)
    parser.add_argument("--step", type=float, default=1.325)
    parser.add_argument("--allocation", type=Path, help="Sensitivity profile made by sensitivity.py")
    parser.add_argument("--reduce-aux", action="store_true", help="Coarsen decoder, joint and subsampling projection")
    build(parser.parse_args())
