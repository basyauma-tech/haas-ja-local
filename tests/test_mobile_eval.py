"""Coverage and weighting checks for the Japanese FLEURS report."""

import json
from pathlib import Path

import pytest


def test_aggregate_requires_complete_distinct_splits(monkeypatch, tmp_path):
    pytest.importorskip("jacer")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "mobile"))
    import all_splits

    monkeypatch.setattr(all_splits, "SIZES", dict.fromkeys(("train", "dev", "test"), 1))
    tsvs, roots = [], []
    for split, ref, hyp in (("train", "明日晴れ", "明日晴れ"), ("dev", "晴れ", "晴れ"), ("test", "雨", "雪")):
        root = tmp_path / split
        root.mkdir()
        row = {"id": split, "reference": ref, "hypothesis": hyp, "duration": 2}
        tsv = tmp_path / (split + ".tsv")
        tsv.write_text(f"0\t{split}.wav\tunused\t{ref}\tunused\t32000\n")
        (root / "hyps.jsonl").write_text(json.dumps(row) + "\n")
        env = dict(
            backend="mlx",
            beam_width=6,
            frame_ensemble=False,
            source_sha256="source",
            compute_dtype="bf16",
            weights_sha256="w",
            weights_bytes=42,
        )
        summary = {"cer": all_splits.score([row])["cer_percent"], "environment": env}
        (root / "summary.json").write_text(json.dumps(summary))
        tsvs.append(tsv)
        roots.append(root)
    result = all_splits.evaluate(tsvs, roots)["all_including_training_audio"]
    assert result["n"] == 3
    assert result["strict"]["reference_chars"] == 7
    assert result["cer_percent"]["cer_strict"] == pytest.approx(100 / 7)
    env["weights_sha256"] = "other"
    (roots[-1] / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="Inconsistent model"):
        all_splits.evaluate(tsvs, roots)
    tsvs[-1].write_text("0\ttest.wav\tunused\t曇り\tunused\t32000\n")
    with pytest.raises(ValueError, match="mismatched test"):
        all_splits.evaluate(tsvs, roots)
    with pytest.raises(ValueError, match="Expected train"):
        all_splits.evaluate(tsvs[::-1], roots)
