"""Fit row and column scales to full precision Conformer outputs, without transcripts."""

import argparse
import shutil
import time
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from build_mobile import calibrate, store

from haas_ja_local.mlx_model import HaasMLX, rel_positional_encoding
from haas_ja_local.mobile import decode_matrix


class Scaled(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.row = mx.ones(layer.weight.shape[0])
        self.col = mx.ones(layer.weight.shape[-1])

    def __call__(self, x):
        scaled = (x * self.col).astype(x.dtype)
        # Fit the 1x1 projections with the same convolution kernel as the teacher.
        y = nn.Conv1d.__call__(self.layer, scaled) if isinstance(self.layer, nn.Conv1d) else self.layer(scaled)
        return (y * self.row).astype(x.dtype)


def tune(args):
    start = time.monotonic()
    teacher = HaasMLX.load(args.source, cache_limit_bytes=4 << 30)
    student = HaasMLX.load(args.model, cache_limit_bytes=4 << 30, compact=False)
    weights = mx.load(str(args.model / "model.safetensors"))
    if args.steps < 1 or args.start < 0 or args.lr <= 0:
        raise ValueError("invalid step count, sample offset or learning rate")
    paths = sorted(args.train.glob("*.wav"))[args.start : args.start + args.steps * 8]
    if len(paths) != args.steps * 8:
        raise ValueError("Insufficient train audio")
    x = calibrate(teacher, paths, 128)
    pos = rel_positional_encoding(128, teacher.config.d_model, x.dtype)
    adapters = {}
    norms = {}
    for i, layer in enumerate(student.module.encoder.layers):
        target = teacher.module.encoder.layers[i]
        layer.freeze()
        for name, mod in layer.named_modules():
            if args.fit_norms and (name.startswith("norm_") or name == "conv.batch_norm"):
                mod.unfreeze(keys=["weight", "bias"], strict=True)
                norms[f"encoder.layers.{i}.{name}"] = mod
            if isinstance(mod, nn.Linear | nn.Conv1d) and mod.weight.size >= 1024**2:
                parent, key = name.split(".")
                wrapped = Scaled(mod)
                layer[parent][key] = wrapped
                adapters[f"encoder.layers.{i}.{name}.weight"] = wrapped
        if len(adapters) != (i + 1) * 11:
            raise ValueError(f"Expected eleven projection matrices in block {i}")

        if args.global_fit:
            continue

        def loss_fn(net, inputs, targets):
            diff = net(inputs, pos).astype(mx.float32) - targets.astype(mx.float32)
            return mx.mean(mx.square(diff))

        optimizer = optim.Adam(learning_rate=optim.cosine_decay(args.lr, args.steps, end=0.0005))
        update = nn.value_and_grad(layer, loss_fn)
        outputs = []
        for batch in mx.split(x, args.steps):
            y = target(batch, pos)
            outputs.append(y)
            loss, grads = update(layer, batch, y)
            optimizer.update(layer, grads)
            mx.eval(loss, layer.trainable_parameters(), optimizer.state, y)
        x = mx.concatenate(outputs)
        mx.eval(x)
        print(i, loss.item(), round(time.monotonic() - start, 2), flush=True)
    if args.global_fit:
        encoder = student.module.encoder
        encoder.pre_encode.freeze()

        def forward(net, batch):
            features = []
            for j, block in enumerate(net.layers):
                batch = block(batch, pos)
                if j in (7, 15, 23):
                    features.append(batch.astype(mx.float32))
            return features

        def distill(net, inputs, targets):
            predicted = forward(net, inputs)
            loss = mx.array(0.0)
            for a, b in zip(predicted, targets, strict=True):
                loss = loss + mx.mean(mx.square(a - b)) / (mx.mean(mx.square(b)) + 1e-6)
            joint = teacher.module.joint.enc
            return loss + mx.mean(mx.square(joint(predicted[-1]) - joint(targets[-1])))

        optimizer = optim.Adam(learning_rate=optim.cosine_decay(args.lr, args.steps, end=0.0001))
        update = nn.value_and_grad(encoder, distill)
        for i, batch in enumerate(mx.split(x, args.steps)):
            targets = forward(teacher.module.encoder, batch)
            loss, grads = update(encoder, batch, targets)
            optimizer.update(encoder, grads)
            mx.eval(loss, encoder.trainable_parameters(), optimizer.state)
            if i % 10 == 0:
                print(i, loss.item(), round(time.monotonic() - start, 2), flush=True)
    for name, norm in norms.items():
        for key in ("weight", "bias"):
            full_key = f"{name}.{key}"
            weights[full_key] = norm[key].astype(weights[full_key].dtype)
    for name, wrapped in adapters.items():
        q = np.asarray(decode_matrix(weights, name))
        row = np.asarray((weights[name + ".row"].flatten() * wrapped.row).astype(mx.float16))
        col = np.asarray((weights[name + ".col"] * wrapped.col).astype(mx.float16))
        if not all(np.isfinite(v).all() and v.min() > 0 for v in (row, col)):
            raise ValueError(f"invalid scale for {name}")
        # Rebuild every grouped stream in v1 order, including those from v2 inputs.
        weights.pop(name + ".bins", None)
        store(weights, name, wrapped.layer.weight.shape, (q, row, col))
    args.out.mkdir(parents=True, exist_ok=False)
    mx.save_safetensors(str(args.out / "model.safetensors"), weights)
    replace(student.config, mobile_format="haas-rans-v1").to_json(args.out / "config.json")
    for file in ("tokenizer.model", "LICENSE", "NOTICE"):
        shutil.copyfile(args.model / file, args.out / file)
    total = sum(p.stat().st_size for p in args.out.iterdir())
    print("total", total)
    if total >= 150_000_000:
        raise ValueError("Model exceeds the 150 MB limit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--global-fit", action="store_true")
    parser.add_argument("--fit-norms", action="store_true", help="Also distill affine normalization parameters")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.008)
    tune(parser.parse_args())
