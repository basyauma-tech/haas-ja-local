"""Allocate quantization steps by measuring the downstream effect of one projection at a time."""

import argparse
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from build_mobile import calibrate
from bundle import MATRIX_COUNT

from haas_ja_local.mlx_model import HaasMLX, rel_positional_encoding


def measure(source, probe, train):
    teacher = HaasMLX.load(source, cache_limit_bytes=4 << 30)
    student = HaasMLX.load(probe, cache_limit_bytes=4 << 30, compact=False)
    paths = sorted(train.glob("*.wav"))[320:336]
    x = calibrate(teacher, paths, 128)
    pos = rel_positional_encoding(128, teacher.config.d_model, x.dtype)
    blocks = teacher.module.encoder.layers
    scores = {}
    for i, layer in enumerate(blocks):
        candidate = dict(student.module.encoder.layers[i].named_modules())
        suffix = blocks[i + 1 : i + 4]

        def future(y, suffix=suffix):
            for block in suffix:
                y = block(y, pos)
            return y.astype(mx.float32)

        clean = layer(x, pos)
        target = future(clean)
        denom = mx.mean(mx.square(target))
        for name, mod in layer.named_modules():
            if "weight" not in mod or mod.weight.size < 1024**2:
                continue
            original = mod.weight
            try:
                mod.weight = candidate[name].weight
                diff = future(layer(x, pos)) - target
                loss = mx.mean(mx.square(diff)) / denom
                scores[f"encoder.layers.{i}.{name}.weight"] = [loss.item(), original.size]
            finally:
                mod.weight = original
        x = clean
        mx.eval(x)
        print(i, len(scores), flush=True)
    if len(scores) != MATRIX_COUNT:
        raise ValueError("Incomplete projection set")
    return scores


def allocate(scores, strength=0.16, within_layer=False):
    names = list(scores)
    losses, sizes = np.array(list(scores.values())).T
    sensitivity = np.log(np.maximum(losses, 1e-12) / sizes)
    centered = sensitivity - np.average(sensitivity, weights=sizes)
    if within_layer:
        # Outputs have different norms and a shorter lookahead in the last blocks.
        # Derive relative precision within each block for this profile.
        layers = np.array([name.split(".")[2] for name in names])
        for layer in np.unique(layers):
            mask = layers == layer
            centered[mask] -= np.average(centered[mask], weights=sizes[mask])
    # Flatter areas can tolerate a larger quantization step. Limit the effect
    # of uncertain single-matrix measurements and center the weighted log rate.
    change = np.clip(-strength * centered, math.log(0.70), math.log(1.45))
    factors = np.exp(change - np.average(change, weights=sizes))
    return dict(zip(names, factors.tolist(), strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--within-layer", action="store_true")
    parser.add_argument("--strength", default=0.16, type=float)
    args = parser.parse_args()
    scores = measure(args.source, args.probe, args.train)
    factors = allocate(scores, args.strength, args.within_layer)
    args.out.write_text(json.dumps({"scores": scores, "factors": factors}, indent=2) + "\n")
