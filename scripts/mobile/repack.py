"""Remove unused rANS frequency bins without changing any quantized value."""

import argparse
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
from bundle import MAX_BUNDLE_BYTES, PROJECTIONS_PER_LAYER, bundle_bytes, copy_files

from haas_ja_local.config import HaasConfig
from haas_ja_local.mobile import (
    BINS,
    CODES,
    FREQ,
    LENGTHS,
    decode_matrix,
    expand_frequencies,
    pack,
    trim_frequencies,
)


def indexed_stream(codes):
    """Bucket columns by code energy, stably ordered within each bucket."""
    energy = np.einsum("ij,ij->j", codes, codes, dtype=np.int64)
    width = codes.shape[1]
    if width % 16:
        raise ValueError("indexed streams require a multiple of 16 columns")
    labels = np.empty(width, np.uint8)
    labels[np.argsort(energy, kind="stable")] = np.arange(width) // (width // 16)
    bins = labels[::2] | (labels[1::2] << 4)
    ordered = np.ascontiguousarray(codes[:, np.argsort(labels, kind="stable")])
    chunks = np.split(ordered, 16, axis=1)
    data, tables = zip(*(pack(chunk) for chunk in chunks), strict=True)
    return {
        BINS: mx.array(bins),
        CODES: mx.concatenate(data),
        FREQ: trim_frequencies(mx.stack(tables)),
        LENGTHS: mx.array([d.size for d in data]),
    }


def repack(model, out):
    config = HaasConfig.from_json(model / "config.json")
    if config.mobile_format != "haas-rans-v1":
        raise ValueError("Expected a v1 mobile model")
    weights = mx.load(str(model / "model.safetensors"))
    count = 0
    for key, table in list(weights.items()):
        if key.endswith(FREQ) and table.ndim == 2:
            trimmed = trim_frequencies(table)
            if not np.array_equal(expand_frequencies(np.asarray(trimmed)), np.asarray(table)):
                raise ValueError(f"Frequency mismatch for {key}")
            prefix = key.removesuffix(FREQ)
            weights[key] = trimmed
            original = np.asarray(decode_matrix(weights, prefix))
            streams = indexed_stream(original)
            old_size = sum(weights[prefix + s].nbytes for s in (CODES, FREQ, LENGTHS))
            # Allow for the extra safetensors header entry before switching.
            if sum(a.nbytes for a in streams.values()) + 160 < old_size:
                weights.update({prefix + s: a for s, a in streams.items()})
                if not np.array_equal(original, np.asarray(decode_matrix(weights, prefix))):
                    raise ValueError(f"Codes changed for {prefix}")
            count += 1
    if count != PROJECTIONS_PER_LAYER * config.n_layers:
        raise ValueError("Incomplete grouped projection set")
    out.mkdir(parents=True, exist_ok=False)
    mx.save_safetensors(str(out / "model.safetensors"), weights)
    replace(config, mobile_format="haas-rans-v2").to_json(out / "config.json")
    copy_files(model, out)
    total = bundle_bytes(out)
    print(out, total)
    if total >= MAX_BUNDLE_BYTES:
        raise ValueError("Over size limit")


if __name__ == "__main__":
    # Packing and the round-trip check operate on CPU buffers.
    mx.set_default_device(mx.cpu)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    repack(args.model, args.out)
