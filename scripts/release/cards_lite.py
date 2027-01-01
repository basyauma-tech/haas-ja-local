"""lite版のモデルカード（README.md、日本語と英語）をevaluation/のJSONから作る。

    uv run python scripts/release/cards_lite.py --bundle var/dist15/publish/lite --version 1.5

--bundleのevaluation/にbf16・g155・g166・g178の-all.json、-model.json、<tag>-vs-bf16.jsonとspeed.jsonが要る
（scripts/mobile/all_splits.py、model_stats.py、compare.py、scripts/bench_speed.py）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ORG = "basyauma-tech"
HF = "https://huggingface.co"
FLEURS = f"{HF}/datasets/google/fleurs"
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
EDITIONS = (
    ("g166", "通常版", "Standard", ""),
    ("g178", "軽量版", "Small", "variants/small"),
    ("g155", "高精度版", "Accurate", "variants/accurate"),
)


def mb(n: int) -> str:
    return f"{n / 1e6:,.2f} MB"


class LiteCard:
    """評価JSONから読んだ値と、節ごとの本文。節の関数は(日本語, 英語)を返す。"""

    def __init__(self, bundle: Path, version: str, previous: str) -> None:
        def data(name: str) -> dict:
            return json.loads((bundle / "evaluation" / f"{name}.json").read_text(encoding="utf-8"))

        self.version = version
        self.previous = previous
        self.tags = tags = ("bf16", "g166", "g178", "g155")
        self.scores = scores = {t: data(f"{t}-all") for t in tags}
        self.models = models = {t: data(f"{t}-model") for t in tags}
        self.versus = versus = {t: data(f"{t}-vs-bf16") for t in tags[1:]}
        self.speed = speed = data("speed")
        self.name = f"Haas-ja-v{version}-lite"
        self.repo = f"{ORG}/{self.name}"
        self.url = f"{HF}/{self.repo}"
        self.mlx_url = f"{HF}/{ORG}/Haas-ja-v{version}-mlx"
        self.source = f"{HF}/third-intelligence/Haas-ja-v{version}"
        self.previous_url = f"{HF}/{ORG}/Haas-ja-v{previous}-lite"

        self.size = size = {t: models[t]["model_bytes"] for t in tags}
        self.saved = 100 - 100 * size["g166"] / size["bf16"]
        self.diff = {t: versus[t]["difference_points"] for t in versus}
        self.base = scores["bf16"]["splits"]["test"]
        self.std = scores["g166"]["splits"]["test"]
        self.lo, self.hi = versus["g166"]["paired_ci95_points"]
        self.total_mb = sum(size[t] for t in tags[1:]) / 1e6
        self.n = {k: scores["bf16"]["splits"][k]["n"] for k in ("train", "dev", "test")}
        self.env = speed["environment"]

    def test(self, t: str) -> float:
        scores = self.scores
        return scores[t]["splits"]["test"]["cer_percent"]["cer_strict"]

    def split(self, t: str, key: str) -> float:
        scores = self.scores
        section = scores[t]["splits"][key] if key in scores[t]["splits"] else scores[t][key]
        return section["cer_percent"]["cer_strict"]

    def choose(self, en: bool) -> str:
        url = self.url
        mlx_url = self.mlx_url
        size = self.size
        diff = self.diff
        test = self.test
        if en:
            rows = [
                "| Edition | Evaluation tag (JSON) | Size on disk | Test CER ↓ | Change from baseline | Model directory |"
            ]
        else:
            rows = ["| 版 | 評価タグ（JSON） | 保存容量 | test CER ↓ | 元モデルとの差 | モデルの場所 |"]
        rows.append("|---|---|---:|---:|---:|---|")
        for tag, ja, english, path in EDITIONS:
            label = english if en else f"{ja}（{english}）"
            where = (
                f"[{path}]({url}/tree/main/{path})"
                if path
                else f"[{'Repository root' if en else 'リポジトリ直下'}]({url}/tree/main)"
            )
            change = f"+{diff[tag]:.4f} percentage points" if en else f"+{diff[tag]:.3f}ポイント"
            rows.append(
                f"| {label} | [{tag}]({url}/blob/main/evaluation/{tag}-all.json) | {mb(size[tag])} | {test(tag):.4f}% | {change} | {where} |"
            )
        label = "MLX bf16" if en else "元の重みを保持したMLX版（bf16）"
        rows.append(
            f"| {label} | [bf16]({url}/blob/main/evaluation/bf16-all.json) | {mb(size['bf16'])} | {test('bf16'):.4f}% "
            f"| {'Baseline' if en else '基準'} | [{'Separate repository' if en else '別リポジトリ'}]({mlx_url}) |"
        )
        return "\n".join(rows)

    def splits(self, en: bool) -> str:
        tags = self.tags
        n = self.n
        split = self.split
        if en:
            rows = ["| Split | Utterances | MLX bf16 | Standard | Small | Accurate |"]
            names = (("test", "Test"), ("dev", "Development"), ("train", "Training"))
            total = "All splits, including training"
        else:
            rows = ["| 分割 | 発話数 | MLX bf16版 | 通常版 | 軽量版 | 高精度版 |"]
            names = (("test", "test"), ("dev", "dev"), ("train", "train"))
            total = "全件（trainを含む参考値）"
        rows.append("|---|---:|---:|---:|---:|---:|")
        for key, label in names:
            cells = " | ".join(f"{split(t, key):.4f}%" for t in tags)
            bold = "**" if key == "test" else ""
            rows.append(f"| {bold}{label}{bold} | {bold}{n[key]:,}{bold} | {cells} |")
        cells = " | ".join(f"{split(t, 'all_including_training_audio'):.4f}%" for t in tags)
        rows.append(f"| {total} | {sum(n.values()):,} | {cells} |")
        return "\n".join(rows)

    def front_matter(self) -> str:
        version = self.version
        return "\n".join(
            [
                "---",
                "license: apache-2.0",
                "language:",
                "  - ja",
                "library_name: mlx",
                "pipeline_tag: automatic-speech-recognition",
                f"base_model: third-intelligence/Haas-ja-v{version}",
                "base_model_relation: quantized",
                "datasets:",
                "  - google/fleurs",
                "tags:",
                *[
                    f"  - {t}"
                    for t in (
                        "japanese",
                        "asr",
                        "apple-silicon",
                        "quantized",
                        "offline",
                        "fastconformer",
                        "tdt",
                        "haas",
                    )
                ],
                "---",
            ]
        )

    def intro_section(self) -> tuple[str, str]:
        """冒頭"""
        version = self.version
        name = self.name
        mlx_url = self.mlx_url
        source = self.source
        size = self.size
        saved = self.saved
        diff = self.diff
        n = self.n
        test = self.test
        ja = f"""**日本語音声をMacやLinuxで文字に起こす、約{size["g166"] / 1e6:.0f} MBの音声認識モデルです。** [Third IntelligenceのHaas-ja-v{version}]({source})を合同会社馬車馬テクノロジーズが軽量化しました。モデルと実行環境を一度用意すれば、音声を外部へ送らずにオフラインで使えます。

通常版の保存容量は **{mb(size["g166"])}**。当社の[元の重みを保持したMLX版]({mlx_url})から **{saved:.2f}%削減**しました。Google FLEURSの日本語テスト音声を使い、元モデルと3種類の認識精度を比較しました。全{n["test"]}件の文字誤り率（CER）は、元モデルの{test("bf16"):.4f}%に対して通常版が{test("g166"):.4f}%（+{diff["g166"]:.4f}ポイント）、軽量版が{test("g178"):.4f}%（+{diff["g178"]:.4f}ポイント）、高精度版が{test("g155"):.4f}%（+{diff["g155"]:.4f}ポイント）でした。

![元の重みを保持したMLX版とHaas-ja-v{version}-liteの3種類のモデル容量とFLEURS日本語testの文字誤り率](assets/size-cer.png)"""
        en = f"""**{name} transcribes Japanese speech offline on macOS and Linux.** Basyauma Technologies LLC compressed [Third Intelligence’s Haas-ja-v{version}]({source}) to reduce the amount of storage it needs. Once you install the software and download the model, your recordings stay on your computer.

The Standard edition takes **{mb(size["g166"])}** on disk, **{saved:.2f}% less** than our [bf16 MLX conversion]({mlx_url}), which preserves the original weights. Across all {n["test"]} Japanese test utterances in Google FLEURS, the character error rate (CER) increased from {test("bf16"):.4f}% to {test("g166"):.4f}%, a difference of {diff["g166"]:.4f} percentage points.

![Japanese FLEURS test CER and storage for the bf16 baseline and the Standard, Small and Accurate editions](assets/size-cer-en.png)"""
        return ja, en

    def editions_section(self) -> tuple[str, str]:
        """モデルの選び方"""
        total_mb = self.total_mb
        choose = self.choose
        ja = f"""## モデルの選び方

{choose(False)}

1 MBは1,000,000バイト。各版の `model.safetensors`、`tokenizer.model`、`config.json`、`LICENSE`、`NOTICE` の合計です。3版をまとめて取得すると約{total_mb:.0f} MBになります。コードと実行環境の容量は別途必要です。"""
        en = f"""### Choose an edition

{choose(True)}

Standard is the default download in the instructions below. Small uses the least storage.

Each size includes `model.safetensors`, `tokenizer.model`, `config.json`, `LICENSE` and `NOTICE`. One MB is 1,000,000 bytes. All three editions together take about {total_mb:.0f} MB, plus the code and runtime dependencies."""
        return ja, en

    def usage_section(self) -> tuple[str, str]:
        """使い方"""
        version = self.version
        name = self.name
        repo = self.repo
        install = f"```bash\nhf download {repo} --exclude 'variants/*' --local-dir {name}\ncd {name}\n```"
        mac = (
            "```bash\n"
            "uv sync --frozen --no-dev --extra mlx --python 3.12\n"
            "clang++ -std=c++17 -O3 -shared src/haas_ja_local/mobile_codec.cpp -o src/haas_ja_local/mobile_codec.dylib\n"
            '.venv/bin/haas-ja-local transcribe . "audio.wav"\n'
            "```"
        )
        linux = (
            "```bash\n"
            "python3.12 -m venv .venv\n"
            ".venv/bin/pip install -e . 'mlx[cpu]==0.32.4'\n"
            "g++ -std=c++17 -O3 -fPIC -shared src/haas_ja_local/mobile_codec.cpp -o mobile_codec.so\n"
            'HAAS_CODEC="$PWD/mobile_codec.so" .venv/bin/haas-ja-local transcribe . "audio.wav"\n'
            "```"
        )
        mode = '```bash\n.venv/bin/haas-ja-local transcribe . "audio.wav" --mode intended\n```'
        ja = f"""## 使い方

[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)で通常版をダウンロードし、OSに合わせて実行します。`audio.wav` は音声ファイルのパスに置き換えてください。

{install}

### macOS

Appleシリコン搭載のMacで、Xcode Command Line Toolsと[uv](https://docs.astral.sh/uv/)を使います。

{mac}

### Linux

CPUで実行します。Python 3.12（venv）、g++、glibc 2.35以降が必要です。

{linux}

### 出力スタイル

Haas-ja-v{version}は書き起こしのスタイルを2つから選べます。既定の `verbatim` は言いよどみや言い直しを含めて発話どおりに書き、`intended` はそれらを除いて書きます。`--mode` で指定します。

{mode}"""
        en = f"""### Quick start

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) to download Standard and the included runtime. Follow the steps for your operating system and replace `audio.wav` with the path to your recording.

{install}

#### macOS on Apple silicon

Install Xcode Command Line Tools and [uv](https://docs.astral.sh/uv/), then run the following commands.

{mac}

#### Linux on CPU

Use Python 3.12 with `venv`, g++ and glibc 2.35 or later.

{linux}

#### Output style

Haas-ja-v{version} writes in one of two styles. `verbatim`, the default, keeps what was said, fillers and restarts included. `intended` leaves them out. Choose the style with `--mode`.

{mode}"""
        return ja, en

    def accuracy_section(self) -> tuple[str, str]:
        """認識精度"""
        previous = self.previous
        tags = self.tags
        scores = self.scores
        previous_url = self.previous_url
        base = self.base
        std = self.std
        lo = self.lo
        hi = self.hi
        splits = self.splits
        jacer_v = scores["g166"]["scoring"]["jacer"]
        s_std, s_base = std["strict"], base["strict"]
        errs = sorted(scores[t]["splits"]["test"]["strict"]["errors"] for t in tags[1:])
        ja = f"""## 認識精度

[Google FLEURS 日本語]({FLEURS}/tree/{REVISION}/data/ja_jp)の配布WAVとTSV第4列を使いました。全版とも前処理と復号方法（`verbatim`、ビーム幅6）を揃え、jacer {jacer_v}の `cer_strict` で測定しました。置換、削除、挿入の合計を正規化後の参照文字数の合計で割っています。小さいほど誤りが少ない指標です。

{splits(False)}

testの音声は計{base["audio_seconds"]:,.2f}秒、参照文字数は{s_base["reference_chars"]:,}文字。通常版の誤りは{s_std["errors"]:,}文字（置換{s_std["substitutions"]:,}、削除{s_std["deletions"]:,}、挿入{s_std["insertions"]:,}）、MLX bf16版は{s_base["errors"]:,}文字でした。発話単位の対応ありブートストラップによる差の95%区間は+{lo:.3f}〜+{hi:.3f}ポイントです。3版の誤りは{errs[0]:,}〜{errs[-1]:,}文字です。

trainの2,112件の音声を、正解文を使わずに量子化・蒸留に利用しました。devとtestは学習に使っていません。3版の量子化の刻みと学習の設定は[Haas-ja-v{previous}-lite]({previous_url})と同じです。会議の同時発話や雑音、方言、固有名詞を含む音声では結果が変わります。重要な記録は元の音声と照らし合わせてください。"""
        en = f"""### Recognition accuracy

We used the original WAV files and the transcripts in the fourth TSV column of [Google FLEURS, Japanese]({FLEURS}/tree/{REVISION}/data/ja_jp). We applied the same preprocessing and decoding settings (`verbatim`, beam width six) to all four models and scored them with `cer_strict` in jacer {jacer_v}. CER is the total number of character substitutions, deletions and insertions divided by the total number of normalized reference characters. Lower is better.

{splits(True)}

The test split contains {base["audio_seconds"]:,.2f} seconds of audio and {s_base["reference_chars"]:,} reference characters. Standard made {s_std["errors"]:,} errors, including {s_std["substitutions"]:,} substitutions, {s_std["deletions"]:,} deletions and {s_std["insertions"]:,} insertions. The bf16 baseline made {s_base["errors"]:,} errors. A paired bootstrap over utterances gave a 95% confidence interval of +{lo:.3f} to +{hi:.3f} percentage points for the difference in CER. The three editions made between {errs[0]:,} and {errs[-1]:,} errors.

We used 2,112 training utterances without their transcripts for quantization and distillation. We excluded development and test audio from training. The quantization steps and training settings of the three editions are those of [Haas-ja-v{previous}-lite]({previous_url}). The combined score includes training audio. Use the test results to compare editions.

Accuracy may vary with overlapping speech, background noise, regional dialects and proper names. Check important transcripts against the original recordings."""
        return ja, en

    def speed_section(self) -> tuple[str, str]:
        """速度とメモリ"""
        speed = self.speed
        env = self.env
        rtfx = speed["rtfx_total"]
        peak_mlx = speed["mlx_peak_memory_bytes"] / 1e6
        peak_rss = speed["peak_rss_bytes"] / 1e9
        machine = f"{env['chip']}（{env['memory_bytes'] // 2**30} GB）、{env['os']}、Python {env['python']}、MLX {env['versions']['mlx']}"
        machine_en = f"an {env['chip']} with {env['memory_bytes'] // 2**30} GB of memory, {env['os']}, Python {env['python']} and MLX {env['versions']['mlx']}"
        ja = f"""## 速度とメモリ

通常版を{machine}で実行しました。バッチ1、ビーム幅6でtestの先頭{speed["n_warmup_excluded"]}件をウォームアップに使い、残り{speed["n_utterances"]}件（{speed["audio_seconds"]:,.2f}秒）を合計{speed["processing_seconds"]:.2f}秒で処理しました。**音声長の約{rtfx:.0f}倍速**で、モデルの読み込み（{speed["model_load_seconds"]:.2f}秒）と音声ファイルの読み込みは処理時間から除外しています。

この測定でのMLX割り当てのピークは約{peak_mlx:.0f} MB、プロセスの最大常駐メモリは約{peak_rss:.2f} GBでした。保存サイズと実行時メモリは異なります。音声認識はMacとLinux（ARM64、CPU）で動作を確認し、精度と速度はMacで測定しました。重みの復号部（C++）はiOS・Androidのarm64向けにもビルドできますが、音声認識には別途ランタイムが必要です。"""
        en = f"""### Speed and memory

We measured Standard on {machine_en}. We used a batch size of one and a beam width of six. After {speed["n_warmup_excluded"]} warm-up utterances, the model transcribed the remaining {speed["n_utterances"]} test utterances ({speed["audio_seconds"]:,.2f} seconds of audio) in {speed["processing_seconds"]:.2f} seconds, or **about {rtfx:.0f} times real time**. Timing excludes model loading ({speed["model_load_seconds"]:.2f} seconds) and reading the audio files.

Peak MLX allocation was about {peak_mlx:.0f} MB, and peak resident memory for the process was about {peak_rss:.2f} GB. These figures describe memory during inference. The sizes in the comparison table describe storage on disk.

We tested transcription on macOS and Linux (ARM64 CPU). We measured accuracy and speed on the Mac. The C++ weight decoder also builds for ARM64 iOS and Android. That component unpacks weights and requires a separate inference runtime."""
        return ja, en

    def compression_section(self) -> tuple[str, str]:
        """軽量化の方法と配布物"""
        models = self.models
        url = self.url
        ternary = models["g166"]["ternary_percent"]
        ja = f"""## 軽量化の方法と配布物

24層のエンコーダーで264個の行列を一つずつ量子化し、後続層の出力がどれだけ変わるかを調べました。その影響が大きい行列には細かな刻みを割り当て、層ごとに、続いて全層を通して元モデルの出力に近づけるようスケールを調整しました。

通常版では整数化した重みの{ternary:.2f}%が −1、0、+1 です。残りには絶対値2以上の値も残しています。全重みを三値に固定せず、出現頻度に応じてrANSで符号化しました。

話者を指定するフォーカスモード、ストリーミング認識、カスタム語彙には対応していません。これらは元モデルの公式実装で使えます。

- [評価結果と再現手順](docs/mobile.md)に計測コマンド、データセットのリビジョン、各版の変換条件を記載しています。
- [評価データ]({url}/tree/main/evaluation)には3版と元モデルの集計、信頼区間、速度測定の結果を収録しています。音声や参照文は含めていません。
- [SHA256SUMS]({url}/blob/main/SHA256SUMS)には3版のファイル検証用ハッシュを収録しています。"""
        en = f"""### How compression works

We quantized each of the 264 matrices in the 24-layer encoder separately and measured how much the output changed in subsequent layers. Matrices that had a larger effect received finer quantization steps. We then adjusted row and column scales to match the original model’s outputs, first layer by layer and then across the full encoder.

In Standard, **{ternary:.2f}% of the quantized weights** have integer codes of −1, 0 or +1. We retained larger magnitudes where needed and used rANS entropy coding to store frequent values in fewer bits.

Focus mode (following one enrolled speaker), streaming recognition and custom vocabulary are unsupported; the source model’s official implementation provides them.

### Evaluation files and reproducibility

- The [reproduction guide](docs/mobile-en.md) includes the evaluation commands, dataset revision and conversion settings for each edition.
- The [evaluation directory]({url}/tree/main/evaluation) contains aggregate scores, confidence intervals and speed measurements. It excludes audio and reference transcripts.
- [SHA256SUMS]({url}/blob/main/SHA256SUMS) lists checksums for each edition’s files."""
        return ja, en

    def license_section(self) -> tuple[str, str]:
        """ライセンス"""
        name = self.name
        url = self.url
        ja = f"""## ライセンス

[Apache License 2.0]({url}/blob/main/LICENSE)。[NOTICE]({url}/blob/main/NOTICE)もご覧ください。これは合同会社馬車馬テクノロジーズによる非公式の派生版です。Third Intelligence, Inc.との提携・承認・後援関係はありません。較正と評価に使用した[Google FLEURS]({FLEURS})は[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)です。"""
        en = f"""### License and attribution

{name} is available under the [Apache License 2.0]({url}/blob/main/LICENSE). See [NOTICE]({url}/blob/main/NOTICE) for attribution.

This is an unofficial derivative by Basyauma Technologies LLC. Third Intelligence, Inc. has no affiliation with Basyauma Technologies LLC and does not endorse or sponsor this release. [Google FLEURS]({FLEURS}), used for calibration and evaluation, is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)."""
        return ja, en

    def render(self) -> str:
        front, name = self.front_matter(), self.name
        sections = (
            self.intro_section(),
            self.editions_section(),
            self.usage_section(),
            self.accuracy_section(),
            self.speed_section(),
            self.compression_section(),
            self.license_section(),
        )
        ja, en = ("\n\n".join(texts) for texts in zip(*sections, strict=True))
        return f"{front}\n\n# {name}\n\n[English](#english)\n\n{ja}\n\n---\n\n## English\n\n{en}\n"


def card(bundle: Path, version: str, previous: str) -> str:
    return LiteCard(bundle, version, previous).render()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--previous-version", default="1.0")
    args = parser.parse_args()
    (args.bundle / "README.md").write_text(card(args.bundle, args.version, args.previous_version), encoding="utf-8")


if __name__ == "__main__":
    main()
