"""公式実装（haas_asr、NeMo）の書き起こしと、このパッケージの書き起こしを文字列で突き合わせる。

参照は{"texts": {"<subset>/<id>/<mode>": text}}のJSON（公式のhaas_asr.transcribeをCPU・float32・バッチ1で
実行して作る）。同じ発話を--backendで認識し、一致した件数と食い違った発話を出す。

実行例:
    uv run --extra convert python scripts/compare_reference.py --reference var/verify15/reference-nemo.json \
        --model var/upstream15/Haas-ja-v1.5.nemo --backend torch --bench var/bench/asr-ja-bench-v1.1 \
        --out var/verify15/torch-vs-nemo.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchlib


def main(argv: Sequence[str] | None = None) -> int:
    benchlib.configure_stdio()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    benchlib.add_model_arguments(parser)
    parser.add_argument("--reference", type=Path, required=True, help="reference transcripts (JSON)")
    parser.add_argument("--bench", type=Path, required=True, help="rebuilt asr-ja-bench directory")
    parser.add_argument("--out", type=Path, required=True, help="output JSON")
    args = parser.parse_args(argv)

    from haas_ja_local.audio import load_audio
    from haas_ja_local.pipeline import transcribe

    reference = json.loads(args.reference.read_text(encoding="utf-8"))["texts"]
    backend, tokenizer = benchlib.load_backend(args.model, args.backend, variant=args.variant, threads=args.threads)
    audio_paths = {}
    for subset in sorted({key.split("/")[0] for key in reference}):
        audio_paths.update({f"{subset}/{u.id}": u.audio for u in benchlib.read_manifest(args.bench, subset)})

    summary: dict[str, dict] = {}
    for mode in sorted({key.rsplit("/", 1)[1] for key in reference}):
        keys = sorted(key for key in reference if key.endswith("/" + mode))
        differing = []
        for key in keys:
            audio = load_audio(audio_paths[key.rsplit("/", 1)[0]], sample_rate=backend.config.sample_rate)
            text = transcribe(backend, tokenizer, audio, mode=mode).text
            if text != reference[key]:
                differing.append({"key": key, "reference": reference[key], "text": text})
        summary[mode] = {"n": len(keys), "equal": len(keys) - len(differing), "differing": differing}
        print(f"{mode}: {len(keys) - len(differing)}/{len(keys)} equal", file=sys.stderr)
    env = benchlib.environment(backend, args.backend, args.model, variant=args.variant, threads=args.threads)
    benchlib.write_json(args.out, {"environment": env, "modes": summary})
    return 0


if __name__ == "__main__":
    sys.exit(main())
