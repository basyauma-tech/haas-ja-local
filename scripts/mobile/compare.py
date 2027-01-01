"""Paired utterance bootstrap of two eval_bench.py FLEURS runs."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import jacer
import numpy as np
from fleurs_data import FILE_COLUMN, SIZES, TEXT_COLUMN, tsv_fields


def read_results(root, references, subset="fleurs"):
    path = root / subset / "hyps.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    count = {"fleurs": SIZES["test"], "dev": SIZES["dev"]}[subset]
    if len(rows) != count or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"expected {count} unique Japanese FLEURS utterances")
    if references is not None:
        for row in rows:
            row["reference"] = references[row["id"]]
    return rows


def compare(baseline, mobile, test_tsv=None, *, dev=False):
    references = None
    if dev and test_tsv is not None:
        raise ValueError("Do not use test references on dev")
    if test_tsv is not None:
        fields = tsv_fields(test_tsv.read_text(encoding="utf-8").splitlines())
        references = {Path(r[FILE_COLUMN]).stem: r[TEXT_COLUMN] for r in fields}
        if len(references) != SIZES["test"] or len(fields) != SIZES["test"]:
            raise ValueError(f"expected {SIZES['test']} FLEURS ja_jp test references")
    runs = [read_results(root, references, "dev" if dev else "fleurs") for root in (baseline, mobile)]
    stats = []
    for a, b in zip(*runs, strict=True):
        if (a["id"], a["reference"]) != (b["id"], b["reference"]):
            raise ValueError("unaligned utterances or references")
        stats.append([jacer.error_counts([r["reference"]], [r["hypothesis"]]) for r in (a, b)])
    totals = [sum(column, jacer.ErrorCounts()) for column in zip(*stats, strict=True)]
    if any(a.reference_chars != b.reference_chars for a, b in stats):
        raise ValueError("reference lengths differ")
    diffs = np.array([b.errors - a.errors for a, b in stats])
    counts = np.array([a.reference_chars for a, _ in stats])
    indices = np.random.default_rng(20261216).integers(len(stats), size=(10000, len(stats)))
    deltas = 100 * diffs[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return {
        "baseline": baseline.name,
        "references": "google/fleurs ja_jp dev.tsv column 4"
        if dev
        else "google/fleurs ja_jp test.tsv column 4"
        if test_tsv
        else "asr-ja-bench v1.1",
        "mobile": mobile.name,
        "n": len(stats),
        "counts": [asdict(total) for total in totals],
        "cer_strict_percent": [total.cer * 100 for total in totals],
        "difference_points": (totals[1].cer - totals[0].cer) * 100,
        "paired_ci95_points": np.quantile(deltas, [0.025, 0.975]).tolist(),
        "scoring": jacer.scoring_environment(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("mobile", type=Path)
    parser.add_argument("--test-tsv", type=Path)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.mobile, args.test_tsv, dev=args.dev), indent=2))
