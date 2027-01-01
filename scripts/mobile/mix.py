"""Replace a fixed number of low sensitivity matrices from another tuned v2 model."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
from bundle import SIDE_FILES, bundle_bytes, copy_files

from haas_ja_local.mobile import BINS, CODES, COL, MATRIX_SUFFIXES, ROW, compressed_keys


def mix(base, small, profile, count, out):
    for f in ("config.json", "tokenizer.model"):
        if (base / f).read_bytes() != (small / f).read_bytes():
            raise ValueError(f"Different {f}")
    if json.loads((base / "config.json").read_text())["mobile_format"] != "haas-rans-v2":
        raise ValueError("Expected v2 models")
    weights, donors = (mx.load(str(p / "model.safetensors")) for p in (base, small))
    scores = json.loads(profile.read_text())["scores"]
    expected = {k for k in compressed_keys(weights) if k.startswith("encoder.layers.")}
    if expected != set(scores) or not 0 < count <= len(scores):
        raise ValueError("Invalid profile or matrix count")
    ranked = sorted(scores, key=lambda k: scores[k][0] / weights[k + CODES].size)
    for key in ranked[:count]:
        for suffix in MATRIX_SUFFIXES:
            name = key + suffix
            if suffix == BINS and name not in donors:
                weights.pop(name, None)
                continue
            if suffix in (ROW, COL) and weights[name].shape != donors[name].shape:
                raise ValueError(f"Mismatched shape for {name}")
            weights[name] = donors[name]
    out.mkdir(parents=True, exist_ok=False)
    mx.save_safetensors(str(out / "model.safetensors"), weights)
    copy_files(base, out, ("config.json", *SIDE_FILES))
    print(out, bundle_bytes(out))


if __name__ == "__main__":
    mx.set_default_device(mx.cpu)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("small", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("count", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    mix(args.base, args.small, args.profile, args.count, args.out)
