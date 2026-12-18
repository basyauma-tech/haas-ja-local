"""Size, checksum, share of ternary codes and MLX memory of one mobile model directory."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from haas_ja_local.audio import load_audio
from haas_ja_local.mlx_model import HaasMLX
from haas_ja_local.mobile import decode_matrix
from haas_ja_local.pipeline import transcribe
from haas_ja_local.tokenizer import Tokenizer

FILES = ("config.json", "tokenizer.model", "model.safetensors", "LICENSE", "NOTICE")


def stats(model_dir, tag, sample):
    weights_path = model_dir / "model.safetensors"
    weights = mx.load(str(weights_path))
    keys = [name.removesuffix(".codes") for name in weights if name.endswith(".codes")]
    values = ternary = 0
    for key in keys:
        q = np.asarray(decode_matrix(weights, key))
        values += q.size
        ternary += int(np.count_nonzero(np.abs(q) <= 1))
    del weights
    mx.clear_cache()
    mx.reset_peak_memory()
    model = HaasMLX.load(model_dir)
    after_load, peak_load = mx.get_active_memory(), mx.get_peak_memory()
    mx.reset_peak_memory()
    audio = load_audio(sample)
    transcribe(model, Tokenizer(model_dir / "tokenizer.model"), audio)
    with weights_path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        "tag": tag,
        "weights_sha256": digest,
        "weights_bytes": weights_path.stat().st_size,
        "model_bytes": sum((model_dir / name).stat().st_size for name in FILES),
        "matrices": len(keys),
        "quantized_values": values,
        "ternary_values": ternary,
        "ternary_percent": 100 * ternary / values if values else None,
        "mac_mlx": {
            "mlx_after_load": after_load,
            "mlx_peak_load": peak_load,
            "mlx_peak_single": mx.get_peak_memory(),
            "sample_id": sample.stem,
            "audio_seconds": len(audio) / 16000,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--sample", type=Path, required=True, help="one audio file for the single-utterance peak")
    args = parser.parse_args()
    print(json.dumps(stats(args.model, args.tag, args.sample), indent=2))
