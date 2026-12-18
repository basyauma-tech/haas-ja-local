"""モデルカードに載せる評価JSON（evaluation/<tag>.json）を、eval_bench.py・bench_speed.pyの出力から作る。

書き起こし（hyps.jsonl）をjacerで採点し直して置換・削除・挿入の数を出し、summary.jsonのCERと一致することを確かめる。
配布ファイルのバイト数とSHA-256も記録する。音声と書き起こしは含めない。

実行例:
    uv run --extra eval python scripts/release/score.py --tag mlx-bf16 --repo-id basyauma-tech/Haas-ja-v1.5-mlx \
        --revision <HFのコミット> --bundle var/dist15/publish/mlx --results var/bench/results15/mlx-bf16 \
        --mode-results intended=var/bench/results15/mlx-bf16-intended \
        --speed var/bench/results15/mlx-bf16-speed.json --out var/dist15/publish/mlx/evaluation/mlx-bf16.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import jacer

SUBSETS = ("fleurs", "jvnv")
SPEED_KEYS = (
    "subset",
    "n_utterances",
    "n_warmup_excluded",
    "audio_seconds",
    "processing_seconds",
    "rtfx_total",
    "rtfx_median",
    "peak_rss_bytes",
)
ENVIRONMENT_DROP = ("model",)


def file_record(path: Path) -> dict:
    with path.open("rb") as f:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(f, "sha256").hexdigest()}


def score_subset(root: Path) -> tuple[dict, dict]:
    """(サブセットの集計, 評価環境)。summary.jsonのCERと採点し直した値が合わなければValueError。"""
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (root / "hyps.jsonl").read_text(encoding="utf-8").splitlines()]
    counts = jacer.error_counts([r["reference"] for r in rows], [r["hypothesis"] for r in rows], jacer.METRICS)
    metrics = {}
    for key, c in counts.items():
        percent = c.cer * 100
        if not math.isclose(percent, summary["cer"][key], abs_tol=1e-9):
            raise ValueError(f"{root}: {key} {percent} differs from summary {summary['cer'][key]}")
        metrics[key] = {**asdict(c), "errors": c.errors, "percent": percent}
    record = {
        "utterances": len(rows),
        "audio_seconds": sum(r["duration"] for r in rows),
        "metrics": metrics,
    }
    return record, summary["environment"]


def score_run(results: Path) -> tuple[dict, dict]:
    subsets, environment = {}, None
    for subset in SUBSETS:
        subsets[subset], env = score_subset(results / subset)
        env = {k: v for k, v in env.items() if k not in ENVIRONMENT_DROP}
        if environment is not None and env != environment:
            raise ValueError(f"{results}: environment differs between subsets")
        environment = env
    return subsets, environment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--revision", required=True, help="commit of the model files on the Hub")
    parser.add_argument("--bundle", type=Path, required=True, help="published model directory")
    parser.add_argument("--files", nargs="+", required=True, help="model files of this format, relative to --bundle")
    parser.add_argument("--results", type=Path, required=True, help="eval_bench.py output (default mode)")
    parser.add_argument("--mode-results", nargs="*", default=[], metavar="MODE=DIR")
    parser.add_argument("--speed", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    files = {name: file_record(args.bundle / name) for name in args.files}
    subsets, environment = score_run(args.results)
    if environment.get("git_dirty"):
        raise ValueError("the accuracy run was made from a dirty working tree")
    record = {
        "tag": args.tag,
        "repo_id": args.repo_id,
        "model_revision": args.revision,
        "model_bytes": sum(f["bytes"] for f in files.values()),
        "files": files,
        "benchmark": "third-intelligence/asr-ja-bench",
        "version": "v1.1",
        "decoding": "greedy TDT, batch size 1",
        "scorer": f"jacer {jacer.scoring_environment()['jacer']}",
        "mode": environment.get("mode"),
        "subsets": subsets,
        "accuracy_environment": environment,
    }
    for item in args.mode_results:
        mode, _, path = item.partition("=")
        mode_subsets, mode_env = score_run(Path(path))
        if mode_env.get("mode") != mode or mode_env.get("git_dirty"):
            raise ValueError(f"{path}: not a clean run in mode {mode}")
        record.setdefault("other_modes", {})[mode] = {"subsets": mode_subsets, "git_commit": mode_env["git_commit"]}
    record["speed_runs"] = []
    for path in args.speed:
        speed = json.loads(path.read_text(encoding="utf-8"))
        env = speed["environment"]
        if env.get("git_dirty"):
            raise ValueError(f"{path}: speed run was made from a dirty working tree")
        run = {k: speed[k] for k in SPEED_KEYS}
        run.update(threads=env.get("threads"), code_revision=env["git_commit"])
        record["speed_runs"].append(run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
