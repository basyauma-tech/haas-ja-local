"""Audit official FLEURS ja_jp coverage and score all splits using pooled character counts."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import jacer
import numpy as np
from fleurs_data import FILE_COLUMN, SAMPLES_COLUMN, SIZES, TEXT_COLUMN, tsv_fields


@lru_cache(maxsize=4096)
def edit_counts(ref, hyp):
    return jacer.error_counts(ref, hyp, jacer.METRICS)


def interval(pairs):
    errors = np.array([p["cer_strict"].errors for p in pairs])
    lengths = np.array([p["cer_strict"].reference_chars for p in pairs])
    rng = np.random.default_rng(20261216)
    estimates = []
    for _ in range(100):
        idx = rng.integers(len(pairs), size=(100, len(pairs)))
        estimates.extend(100 * errors[idx].sum(axis=1) / lengths[idx].sum(axis=1))
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def score(rows):
    hyps = [r["hypothesis"] for r in rows]
    pairs = [edit_counts(r["reference"], r["hypothesis"]) for r in rows]
    totals = {k: sum((p[k] for p in pairs), jacer.ErrorCounts()) for k in jacer.METRICS}
    counts = totals["cer_strict"]
    return {
        "n": len(rows),
        "empty_hypotheses": sum(not h.strip() for h in hyps),
        "audio_seconds": round(sum(r["duration"] for r in rows), 4),
        "cer_percent": {k: c.cer * 100 for k, c in totals.items()},
        "strict_ci95_percent": interval(pairs),
        "strict": {**asdict(counts), "errors": counts.errors},
    }


def identity(summary):
    env = summary["environment"]
    keys = ("backend", "beam_width", "frame_ensemble", "compute_dtype", "source_sha256")
    info = {k: env[k] for k in keys}
    if "weights_sha256" in env:
        info.update(weights_sha256=env["weights_sha256"], weights_bytes=env["weights_bytes"])
    else:
        # For legacy summaries, fingerprint the original file before moving it.
        weights = Path(env["model"]) / "model.safetensors"
        with weights.open("rb") as f:
            info.update(
                weights_sha256=hashlib.file_digest(f, "sha256").hexdigest(), weights_bytes=weights.stat().st_size
            )
    return info


def evaluate(tsvs, results):
    all_rows = []
    seen = set()
    splits = {}
    model = None
    legacy = []
    for (split, n), tsv, root in zip(SIZES.items(), tsvs, results, strict=True):
        if tsv.name != split + ".tsv":
            raise ValueError(f"Expected {split}.tsv")
        fields = tsv_fields(tsv.read_text(encoding="utf-8").rstrip("\n").split("\n"))
        expected = {Path(r[FILE_COLUMN]).stem: r[TEXT_COLUMN] for r in fields}
        frames = {Path(r[FILE_COLUMN]).stem: int(r[SAMPLES_COLUMN]) for r in fields}
        with (root / "hyps.jsonl").open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        actual = {r["id"]: r["reference"] for r in rows}
        if len(rows) != n or len(fields) != n:
            raise ValueError(f"Expected {n} {split} utterances")
        if len(actual) != n or seen.intersection(actual):
            raise ValueError(f"Repeated {split} ID")
        if actual != expected:
            raise ValueError(f"Missing or mismatched {split} references")
        for r in rows:
            if not isinstance(r["hypothesis"], str) or not math.isclose(r["duration"] * 16000, frames[r["id"]]):
                raise ValueError(f"Invalid {split} hypothesis or duration for {r['id']}")
        seen.update(actual)
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        current = identity(summary)
        if model is not None and current != model:
            raise ValueError(f"Inconsistent model or decoding settings on {split}")
        model = current
        if "weights_sha256" not in summary["environment"]:
            legacy.append(split)
        splits[split] = score(rows)
        if any(not math.isclose(summary["cer"][k], v, abs_tol=1e-6) for k, v in splits[split]["cer_percent"].items()):
            raise ValueError(f"{split} summary differs from rescored hypotheses")
        all_rows.extend(rows)
    return {
        "dataset": "google/fleurs ja_jp, TSV column 4",
        "model": model,
        "weights_hashed_at_aggregation": legacy,
        "splits": splits,
        "dev_and_test": score(all_rows[SIZES["train"] :]),
        "all_including_training_audio": score(all_rows),
        "scoring": jacer.scoring_environment(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsvs", type=Path, nargs=3, required=True, metavar=("TRAIN", "DEV", "TEST"))
    parser.add_argument("--results", type=Path, nargs=3, required=True, metavar=("TRAIN", "DEV", "TEST"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.tsvs, args.results), ensure_ascii=False, indent=2))
