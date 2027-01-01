"""MLX・MLX 8bit・ONNXのモデルカード（README.md、日本語と英語）を評価JSONから作る。

    uv run python scripts/release/cards.py --publish var/dist15/publish --results var/bench/results15/final \
        --previous docs/model-cards --version 1.5

--publishの各ディレクトリ（mlx、mlx-8bit、onnx）にevaluation/<tag>.json（scripts/release/score.py）が要る。
--previousは前の版（v1.0）のカードのディレクトリで、同じ形式の前の値を比較に使う。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ORG = "basyauma-tech"
HF = "https://huggingface.co"
GH = "https://github.com/basyauma-tech/haas-ja-local"
TAGS = {"mlx-bf16": "mlx", "mlx-8bit": "mlx-8bit", "onnx-fp32": "onnx", "onnx-int8": "onnx"}
NAMES = {"mlx-bf16": "MLX bf16", "mlx-8bit": "MLX 8bit", "onnx-fp32": "ONNX fp32", "onnx-int8": "ONNX int8"}
SUBSET_NAMES = {"fleurs": "FLEURS", "jvnv": "JVNV"}


def read(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mb(n: int) -> str:
    return f"{n / 1e6:,.2f} MB"


def cer(e: dict, subset: str, metric: str = "cer_strict") -> float:
    return e["subsets"][subset]["metrics"][metric]["percent"]


class Release:
    def __init__(self, args: argparse.Namespace) -> None:
        self.version = args.version
        self.previous_version = args.previous_version
        self.eval = {t: read(args.publish / slug / "evaluation" / f"{t}.json") for t, slug in TAGS.items()}
        self.prev = {t: read(args.previous / slug / "evaluation" / f"{t}.json") for t, slug in TAGS.items()}
        r = args.results
        self.reference = {k: read(r / f"{k}-vs-nemo.json")["modes"] for k in ("torch", "mlx", "onnx-fp32")}
        self.tokens = read(r / "mlx-vs-torch-fleurs.json")
        self.long = read(r / "mlx-bf16-long.json")
        self.long_onnx = read(r / "onnx-fp32-long.json")
        self.equal_to_bf16 = {
            s: self._equal(r / "mlx-bf16" / s / "hyps.jsonl", r / "mlx-8bit" / s / "hyps.jsonl") for s in SUBSET_NAMES
        }
        self.four_bit = {s: read(r / "mlx-4bit" / s / "summary.json")["cer"]["cer_strict"] for s in SUBSET_NAMES}
        self.equal_onnx_torch = None

    @staticmethod
    def _equal(a: Path, b: Path) -> tuple[int, int]:
        ra = [json.loads(line) for line in a.read_text(encoding="utf-8").splitlines()]
        rb = [json.loads(line) for line in b.read_text(encoding="utf-8").splitlines()]
        assert [x["id"] for x in ra] == [x["id"] for x in rb]
        return sum(x["hypothesis"] == y["hypothesis"] for x, y in zip(ra, rb, strict=True)), len(ra)

    # ---- 共通の部品

    def repo(self, slug: str, version: str | None = None) -> str:
        return f"{ORG}/Haas-ja-v{version or self.version}-{slug}"

    def url(self, slug: str, version: str | None = None) -> str:
        return f"{HF}/{self.repo(slug, version)}"

    def source(self) -> str:
        return f"{HF}/third-intelligence/Haas-ja-v{self.version}"

    def reference_counts(self, key: str) -> tuple[int, int]:
        modes = self.reference[key]
        return sum(m["equal"] for m in modes.values()), sum(m["n"] for m in modes.values())

    def comparison_table(self, en: bool) -> str:
        head = (
            "| Format | Evaluation tag (JSON) | Size on disk | FLEURS CER | JVNV CER |"
            if en
            else "| 形式 | 評価タグ（JSON） | 保存容量 | FLEURS CER | JVNV CER |"
        )
        rows = [head, "| --- | --- | ---: | ---: | ---: |"]
        for tag, slug in TAGS.items():
            e = self.eval[tag]
            link = f"{self.url(slug)}/blob/main/evaluation/{tag}.json"
            rows.append(
                f"| [{NAMES[tag]}]({self.url(slug)}) | [{tag}]({link}) | {mb(e['model_bytes'])} "
                f"| {cer(e, 'fleurs'):.4f}% | {cer(e, 'jvnv'):.4f}% |"
            )
        return "\n".join(rows)

    def accuracy_table(self, tags: list[str], en: bool) -> str:
        pv = f"v{self.previous_version}"
        if en:
            head = f"| Format | Subset | Errors / characters | Strict | Flex | Kana | {pv} strict |"
        else:
            head = f"| 形式 | データ | 誤り数 / 参照文字数 | strict | flex | kana | {pv}のstrict |"
        rows = [head, "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for tag in tags:
            for s, name in SUBSET_NAMES.items():
                m = self.eval[tag]["subsets"][s]["metrics"]
                rows.append(
                    f"| {NAMES[tag]} | {name} | {m['cer_strict']['errors']:,} / {m['cer_strict']['reference_chars']:,} "
                    f"| {m['cer_strict']['percent']:.2f}% | {m['cer_flex']['percent']:.2f}% "
                    f"| {m['cer_kana']['percent']:.2f}% | {cer(self.prev[tag], s):.2f}% |"
                )
        return "\n".join(rows)

    def intended_table(self, tags: list[str], en: bool) -> str:
        head = "| Format | Subset | `verbatim` | `intended` |" if en else "| 形式 | データ | `verbatim` | `intended` |"
        rows = [head, "| --- | --- | ---: | ---: |"]
        for tag in tags:
            other = self.eval[tag]["other_modes"]["intended"]["subsets"]
            for s, name in SUBSET_NAMES.items():
                rows.append(
                    f"| {NAMES[tag]} | {name} | {cer(self.eval[tag], s):.2f}% "
                    f"| {other[s]['metrics']['cer_strict']['percent']:.2f}% |"
                )
        return "\n".join(rows)

    def speed_table(self, tags: list[str], en: bool) -> str:
        if en:
            head = "| Format | Execution | Aggregate RTFx | Median RTFx | Peak RSS |"
        else:
            head = "| 形式 | 実行条件 | 合計RTFx | RTFx中央値 | ピークRSS |"
        rows = [head, "| --- | --- | ---: | ---: | ---: |"]
        for tag in tags:
            for run in self.eval[tag]["speed_runs"]:
                if run["threads"] is None:
                    how = "Metal"
                else:
                    how = f"{run['threads']} threads" if en else f"{run['threads']}スレッド"
                rows.append(
                    f"| {NAMES[tag]} | {how} | {run['rtfx_total']:.1f} | {run['rtfx_median']:.1f} "
                    f"| {run['peak_rss_bytes'] / 1e9:.2f} GB |"
                )
        return "\n".join(rows)

    def files_table(self, tags: list[str], en: bool) -> str:
        files: dict[str, dict] = {}
        for tag in tags:
            files.update(self.eval[tag]["files"])
        head = "| File | Bytes | SHA-256 |" if en else "| ファイル | バイト数 | SHA-256 |"
        rows = [head, "| --- | ---: | --- |"]
        rows += [f"| `{name}` | {f['bytes']:,} | `{f['sha256']}` |" for name, f in files.items()]
        return "\n".join(rows)

    def io_spec(self, en: bool) -> str:
        if en:
            return "\n\n".join(
                [
                    "#### Input/output specification",
                    "Opset 17. B is batch size, T is input frames, and T' is encoded frames.",
                    "| Network | Direction | Names, shapes and types |\n|---|---|---|\n"
                    "| Encoder | Input | `audio_signal [B,128,T] float32`, `length [B] int64` |\n"
                    "| Encoder | Output | `outputs [B,1024,T'] float32`, `encoded_lengths [B] int64` |\n"
                    "| Decoder + joint | Input | `encoder_outputs [B,1024,1] float32`, `targets [B,1] int32`, "
                    "`target_length [B] int32`, `input_states_1/2 [2,B,20480] float32` |\n"
                    "| Decoder + joint | Output | `outputs [B,1,1,3078] float32` (vocabulary 3072 + blank + duration 5), "
                    "`prednet_lengths [B] int32`, `output_states_1/2 [2,B,20480] float32` |",
                    "`input_states_1` holds the KDA recurrent state, 5×64×64. `input_states_2` holds q/k/v short conv "
                    "buffers, 3×320×4, at the beginning; the remainder is 0. `decoder_joint.onnx` writes in the "
                    "`verbatim` style and `decoder_joint_intended.onnx` in the `intended` style. Both have the same "
                    "inputs and outputs and share the encoder.",
                ]
            )
        return "\n\n".join(
            [
                "### 入出力仕様",
                "opset 17。Bはバッチ、Tは入力フレーム数、T'はエンコード後のフレーム数。",
                "| ネットワーク | 入出力 | 名前・形状・型 |\n|---|---|---|\n"
                "| エンコーダ | 入力 | `audio_signal [B,128,T] float32`、`length [B] int64` |\n"
                "| エンコーダ | 出力 | `outputs [B,1024,T'] float32`、`encoded_lengths [B] int64` |\n"
                "| デコーダ＋結合 | 入力 | `encoder_outputs [B,1024,1] float32`、`targets [B,1] int32`、"
                "`target_length [B] int32`、`input_states_1/2 [2,B,20480] float32` |\n"
                "| デコーダ＋結合 | 出力 | `outputs [B,1,1,3078] float32`（語彙3072＋blank＋duration 5）、"
                "`prednet_lengths [B] int32`、`output_states_1/2 [2,B,20480] float32` |",
                "`input_states_1`はKDAの再帰状態5×64×64。`input_states_2`はq/k/vのshort convバッファ3×320×4を先頭に置き、残りは0。"
                "`decoder_joint.onnx` は `verbatim`、`decoder_joint_intended.onnx` は `intended` で書き起こします。"
                "2つの入出力は同じで、エンコーダは共通です。",
            ]
        )

    def environment(self, tag: str) -> dict:
        return self.eval[tag]["accuracy_environment"]

    def links(self, en: bool) -> str:
        doc = f"{GH}/blob/main/docs/verification/2026-12-18-haas-ja-v{self.version}.md"
        if en:
            return f"[Benchmark and reproduction notes (Japanese)]({doc}) · [Inference code]({GH})"
        return f"[測定条件と再現手順]({doc}) · [推論コード]({GH})"

    # ---- カード

    def front_matter(self, slug: str) -> str:
        library = "onnx" if slug == "onnx" else "mlx"
        tags = ["onnx", "onnxruntime", "cpu"] if slug == "onnx" else ["mlx", "apple-silicon"]
        tags += ["japanese", "speech-recognition", "asr", "parakeet", "tdt", "fastconformer"]
        if slug == "mlx-8bit":
            tags += ["8-bit", "quantized"]
        lines = [
            "---",
            "license: apache-2.0",
            "language:",
            "  - ja",
            f"library_name: {library}",
            "pipeline_tag: automatic-speech-recognition",
            f"base_model: third-intelligence/Haas-ja-v{self.version}",
            "base_model_relation: quantized",
            "tags:",
            *[f"  - {t}" for t in tags],
            "---",
        ]
        return "\n".join(lines)

    def card(self, slug: str) -> str:
        return (
            "\n\n".join(
                [
                    self.front_matter(slug),
                    f"# Haas-ja-v{self.version}-{slug}",
                    "[English](#english)",
                    self.body(slug, en=False),
                    "---",
                    "## English",
                    self.body(slug, en=True),
                ]
            ).replace("\n\n\n", "\n\n")
            + "\n"
        )

    def body(self, slug: str, en: bool) -> str:
        """1つの言語の本文。節ごとの関数が日本語と英語を対で持つ。"""
        sections = (
            self._intro,
            self._quick_start,
            self._comparison,
            self._accuracy,
            self._speed,
            self._files,
            self._limitations,
            self._license,
        )
        return "\n\n".join(block for section in sections for block in section(slug, en))

    def _intro(self, slug: str, en: bool) -> list[str]:
        """冒頭"""
        v, pv = self.version, self.previous_version
        tags = [t for t, s in TAGS.items() if s == slug]
        main = tags[0]
        e = self.eval[main]
        prev_url = self.url(slug, pv)
        out: list[str] = []
        f15, f10 = cer(e, "fleurs"), cer(self.prev[main], "fleurs")
        if slug == "mlx":
            if en:
                out.append(
                    f"**Transcribe Japanese speech offline on a Mac with Apple silicon.** This MLX conversion preserves "
                    f"the original bf16 weights. It takes **{mb(e['model_bytes'])}** on disk and achieved a character "
                    f"error rate (CER) of **{f15:.2f}%** on the FLEURS subset of asr-ja-bench v1.1, down from "
                    f"{f10:.2f}% for [our MLX conversion of v{pv}]({prev_url})."
                )
                out.append(
                    f"Basyauma Technologies LLC produced this unofficial conversion of [Haas-ja-v{v}]({self.source()}) "
                    "by Third Intelligence. We reordered tensor axes and removed values that inference without a "
                    "speaker condition does not read: `num_batches_tracked` and the speaker network. The weights "
                    "retain their original precision."
                )
            else:
                out.append(
                    f"**Appleシリコン搭載のMacで、日本語音声をオフラインで文字に起こせます。** 元のbf16重みを保持したMLX版です。"
                    f"モデル一式は **{mb(e['model_bytes'])}**。asr-ja-bench v1.1のFLEURSで文字誤り率（CER）は "
                    f"**{f15:.2f}%** で、[v{pv}のMLX版]({prev_url})の{f10:.2f}%から下がりました。"
                )
                out.append(
                    f"合同会社馬車馬テクノロジーズがThird Intelligenceの[Haas-ja-v{v}]({self.source()})を変換した非公式版です。"
                    "軸の並べ替えと、話者を指定しない推論では読まない値（`num_batches_tracked` と話者ネットワーク）の除去だけを行い、"
                    "重みは再量子化していません。"
                )
        elif slug == "mlx-8bit":
            bf = self.eval["mlx-bf16"]
            saved = 100 - 100 * e["model_bytes"] / bf["model_bytes"]
            if en:
                out.append(
                    f"**An 8-bit quantized model that transcribes Japanese speech offline on a Mac with Apple silicon.** "
                    f"It takes **{mb(e['model_bytes'])}** on disk, **{saved:.1f}% less** than the MLX bf16 conversion. "
                    f"On the FLEURS subset of asr-ja-bench v1.1, the character error rate (CER) went from "
                    f"{cer(bf, 'fleurs'):.2f}% to **{f15:.2f}%**."
                )
                out.append(
                    f"Basyauma Technologies LLC produced this unofficial conversion of [Haas-ja-v{v}]({self.source()}) "
                    "by Third Intelligence. We applied 8-bit affine quantization with a group size of 64 to every "
                    "linear layer. Convolutions, normalization and embeddings stay in bf16."
                )
            else:
                out.append(
                    f"**Appleシリコン搭載のMacで、日本語をオフラインで文字に起こせる8bit量子化版です。** 保存容量は "
                    f"**{mb(e['model_bytes'])}** で、MLX bf16版から **{saved:.1f}%削減**。asr-ja-bench v1.1のFLEURSで"
                    f"文字誤り率（CER）は{cer(bf, 'fleurs'):.2f}%から **{f15:.2f}%** になりました。"
                )
                out.append(
                    f"合同会社馬車馬テクノロジーズがThird Intelligenceの[Haas-ja-v{v}]({self.source()})を変換した非公式版です。"
                    "全線形層にグループサイズ64の8bitアフィン量子化を適用しました。畳み込み、正規化、埋め込みはbf16です。"
                )
        else:
            i8 = self.eval["onnx-int8"]
            if en:
                out.append(
                    f"**Transcribe Japanese speech offline on a CPU with ONNX Runtime.** The fp32 variant takes "
                    f"**{mb(e['model_bytes'])}** and the int8 variant **{mb(i8['model_bytes'])}**. On the FLEURS subset of "
                    f"asr-ja-bench v1.1, their character error rates (CER) were **{f15:.2f}%** and "
                    f"**{cer(i8, 'fleurs'):.2f}%**."
                )
                out.append(
                    f"Basyauma Technologies LLC produced this unofficial conversion of [Haas-ja-v{v}]({self.source()}) "
                    "by Third Intelligence. The fp32 variant converts the original bf16 weights to float32. The int8 "
                    "variant applies ONNX Runtime dynamic quantization to the encoder and the decoders."
                )
            else:
                out.append(
                    f"**ONNX Runtimeを使い、CPUで日本語音声をオフラインで文字に起こせます。** fp32版は "
                    f"**{mb(e['model_bytes'])}**、int8版は **{mb(i8['model_bytes'])}**。asr-ja-bench v1.1のFLEURSで"
                    f"文字誤り率（CER）はそれぞれ **{f15:.2f}%** と **{cer(i8, 'fleurs'):.2f}%** でした。"
                )
                out.append(
                    f"合同会社馬車馬テクノロジーズがThird Intelligenceの[Haas-ja-v{v}]({self.source()})を変換した非公式版です。"
                    "fp32版は元のbf16重みをfloat32に変換しました。int8版はエンコーダーとデコーダーにONNX Runtimeの動的量子化を適用しました。"
                )
        return out

    def _quick_start(self, slug: str, en: bool) -> list[str]:
        """使い方"""
        v = self.version
        h = "###" if en else "##"
        hh = "####" if en else "###"
        name = f"Haas-ja-v{v}-{slug}"
        out: list[str] = []
        extra = "onnx" if slug == "onnx" else "mlx"
        local = f"{name}-fp32" if slug == "onnx" else name
        download = f"hf download {self.repo(slug)}" + (" --exclude 'int8/*'" if slug == "onnx" else "")
        variant = " --variant fp32" if slug == "onnx" else ""
        out.append(f"{h} Quick start" if en else f"{h} 使い方")
        if slug == "onnx":
            out.append(
                "Use Python 3.12 and Git on a CPU platform supported by ONNX Runtime, such as Linux or macOS. "
                "Replace `audio.wav` with the path to your recording."
                if en
                else "Linux・macOSなどのONNX Runtime対応CPU環境で、Python 3.12とGitを用意します。"
                "`audio.wav` を手元の音声ファイルに置き換えてください。"
            )
        else:
            out.append(
                "Use Python 3.12 and Git on a Mac with Apple silicon. Replace `audio.wav` with the path to your recording."
                if en
                else "Appleシリコン搭載のMacで、Python 3.12とGitを用意します。`audio.wav` を手元の音声ファイルに置き換えてください。"
            )
        out.append(
            "```bash\n"
            "python3.12 -m venv .venv\n"
            "source .venv/bin/activate\n"
            f'python -m pip install huggingface_hub "haas-ja-local[{extra}] @ git+{GH}.git"\n'
            f"{download} --local-dir {local}\n"
            f'haas-ja-local transcribe {local} "audio.wav"{variant}\n'
            "```"
        )
        if slug == "onnx":
            out.append(
                "The example above downloads only the fp32 variant. To use int8, replace the last two lines with the following."
                if en
                else "上の例はfp32版だけを取得します。int8版を使う場合は、最後の2行を次に置き換えます。"
            )
            out.append(
                "```bash\n"
                f"hf download {self.repo(slug)} --exclude 'fp32/*' --local-dir {name}-int8\n"
                f'haas-ja-local transcribe {name}-int8 "audio.wav" --variant int8\n'
                "```"
            )
        out.append(
            "Append `--json --timestamps` to the transcription command for token timestamps."
            if en
            else "トークンごとの時刻を出力するには、文字起こしコマンドの末尾に `--json --timestamps` を追加します。"
        )

        out.append(f"{hh} Output style" if en else f"{hh} 出力スタイル")
        out.append(
            f"Haas-ja-v{v} writes in one of two styles. `verbatim`, the default, keeps what was said, fillers and "
            "restarts included. `intended` leaves them out. Choose the style with `--mode`."
            if en
            else f"Haas-ja-v{v}は書き起こしのスタイルを2つから選べます。既定の `verbatim` は言いよどみや言い直しを含めて"
            "発話どおりに書き、`intended` はそれらを除いて書きます。`--mode` で指定します。"
        )
        out.append(f'```bash\nhaas-ja-local transcribe {local} "audio.wav"{variant} --mode intended\n```')

        out.append(f"{hh} Python API" if en else f"{hh} Pythonから使う")
        out.append(
            "```python\n"
            "from haas_ja_local import load_audio, load_model, transcribe\n\n"
            f'backend, tokenizer = load_model("{local}")\n'
            'audio = load_audio("audio.wav")\n'
            "print(transcribe(backend, tokenizer, audio).text)\n"
            'print(transcribe(backend, tokenizer, audio, mode="intended").text)\n'
            "```"
        )
        if slug == "onnx":
            out.append(
                f'If you downloaded int8, pass `"{name}-int8"` to `load_model`.'
                if en
                else f'int8版を取得した場合は、`load_model` に `"{name}-int8"` を渡します。'
            )
        return out

    def _comparison(self, slug: str, en: bool) -> list[str]:
        """形式の比較"""
        v = self.version
        h = "###" if en else "##"
        out: list[str] = []
        out.append(f"{h} Compare formats" if en else f"{h} モデルの比較")
        out.append(
            "Each evaluation tag links to a JSON file with file sizes, SHA-256 checksums, error counts and timing "
            "results. Lower CER is better."
            if en
            else "評価タグを開くと、各形式のファイルサイズ、SHA-256、誤りの内訳、速度の測定結果をJSONで確認できます。CERは低いほど高精度です。"
        )
        out.append(self.comparison_table(en))
        if en:
            out.append(
                "![FLEURS and JVNV character error rates and storage for four Japanese ASR formats](assets/comparison-en.png)"
            )
            out.append(
                "Sizes use decimal MB and include the selected weights, configuration, tokenizer, license and "
                "attribution. ONNX sizes also include shared preprocessing data, the decoders for both output styles "
                "and the selected variant’s checksum file."
            )
            out.append(
                f"[Haas-ja-v{v}-lite]({self.url('lite')}) offers smaller downloads. Its benchmark uses the original "
                "Google FLEURS WAV files and a beam width of six. The audio format and decoding settings differ from "
                "this comparison."
            )
        else:
            out.append("![日本語音声認識4形式のFLEURS・JVNVの文字誤り率と保存容量](assets/comparison-ja.png)")
            out.append(
                "1 MBは100万バイトです。容量には各形式のモデルファイル、設定、辞書、ライセンスと帰属表示を含みます。"
                "ONNXは共通の前処理ファイル、2つの出力スタイルのデコーダー、選んだ形式のチェックサムも含みます。"
            )
            out.append(
                f"容量をさらに抑えた [Haas-ja-v{v}-lite]({self.url('lite')}) も公開しています。"
                "Liteの評価にはGoogle FLEURSの配布WAVとビーム幅6を使用しており、この表とは音声形式と復号条件が異なります。"
            )
        return out

    def _accuracy(self, slug: str, en: bool) -> list[str]:
        """認識精度"""
        pv = self.previous_version
        tags = [t for t, s in TAGS.items() if s == slug]
        main = tags[0]
        e = self.eval[main]
        env = self.environment(main)
        versions = env["versions"]
        h = "###" if en else "##"
        out: list[str] = []
        out.append(f"{h} Recognition accuracy" if en else f"{h} 認識精度")
        bench = f"{HF}/datasets/third-intelligence/asr-ja-bench"
        jacer_v = versions["jacer"]
        n_f = e["subsets"]["fleurs"]["utterances"]
        n_j = e["subsets"]["jvnv"]["utterances"]
        if en:
            out.append(
                f"We used the Japanese FLEURS ({n_f:,} utterances) and JVNV ({n_j:,} utterances) subsets of "
                f"[asr-ja-bench v1.1]({bench}), the same files and settings as for our v{pv} conversions. We decoded one "
                f"utterance at a time with greedy TDT decoding in the `verbatim` style and scored the results with jacer "
                f"{jacer_v}. Strict CER divides total substitutions, deletions and insertions by the total reference "
                f"character count after normalization. The last column is the same format of v{pv}."
            )
        else:
            out.append(
                f"[asr-ja-bench v1.1]({bench})のFLEURS（日本語{n_f:,}発話）とJVNV（{n_j:,}発話）を使いました。"
                f"v{pv}の変換版を測ったときと同じ音声・同じ条件です。各発話をバッチ1・`verbatim` で貪欲復号し、jacer {jacer_v}で採点しました。"
                f"strict CERは正規化後の置換・削除・挿入の総数を参照文字数の合計で割った値です。右端の列は同じ形式のv{pv}の値です。"
            )
        out.append(self.accuracy_table(tags, en))
        out.append(
            "Flex allows some spelling variations. Kana compares phonetic readings. We resampled JVNV to 16 kHz with "
            "FFmpeg 9.0.2, which may yield small waveform differences from the benchmark’s specified FFmpeg 7.1. The "
            "source model’s published scores use asr-ja-bench v2.0, so they are not directly comparable with this table."
            if en
            else "flexは表記の違いを一部許容し、kanaは読み仮名で比較します。JVNVはFFmpeg 9.0.2で16 kHzに変換したため、"
            "ベンチマーク指定の7.1による変換と波形にわずかな差が生じる可能性があります。"
            "元モデルの公表値はasr-ja-bench v2.0によるもので、この表とは直接比べられません。"
        )

        t_eq, t_n = self.reference_counts("torch")
        if slug == "mlx":
            m_eq, m_n = self.reference_counts("mlx")
            tk = self.tokens
            if en:
                out.append(
                    f"We compared transcripts with the source model’s official implementation (Haas-ASR on NeMo, CPU, "
                    f"float32) on the first 200 FLEURS and 200 JVNV utterances in both output styles. Our PyTorch "
                    f"float32 reference matched on {t_eq} of {t_n} transcripts and this MLX model on {m_eq} of {m_n}. "
                    f"On all {tk['n_utterances']} FLEURS utterances, MLX matched our PyTorch reference in both token IDs "
                    f"and text on {tk['tokens_equal']}."
                )
            else:
                out.append(
                    f"元モデルの公式実装（Haas-ASR、NeMo、CPU・float32）と、FLEURS・JVNVの先頭各200件を両方の出力スタイルで"
                    f"比べました。書き起こしが一致したのは、PyTorchのfloat32参照実装が{t_n}件中{t_eq}件、このMLX版が{m_n}件中{m_eq}件です。"
                    f"FLEURS全{tk['n_utterances']}件では、MLX版は{tk['tokens_equal']}件でPyTorch参照実装とトークン列・認識結果が一致しました。"
                )
        elif slug == "mlx-8bit":
            (ef, nf), (ej, nj) = self.equal_to_bf16["fleurs"], self.equal_to_bf16["jvnv"]
            if en:
                out.append(
                    f"Transcripts were identical to the bf16 model on {100 * ef / nf:.1f}% of FLEURS and "
                    f"{100 * ej / nj:.1f}% of JVNV utterances. A 4-bit model we also tried scored "
                    f"{self.four_bit['fleurs']:.2f}% on FLEURS and {self.four_bit['jvnv']:.2f}% on JVNV. We publish only "
                    "the 8-bit model."
                )
            else:
                out.append(
                    f"bf16版と認識結果が完全に一致した発話の割合はFLEURSで{100 * ef / nf:.1f}%、JVNVで{100 * ej / nj:.1f}%です。"
                    f"別途試した4bit版のstrict CERはFLEURSが{self.four_bit['fleurs']:.2f}%、JVNVが{self.four_bit['jvnv']:.2f}%でした。"
                    "公開するのは8bit版のみです。"
                )
        else:
            o_eq, o_n = self.reference_counts("onnx-fp32")
            diff = cer(self.eval["onnx-int8"], "fleurs") - cer(e, "fleurs")
            if en:
                out.append(
                    f"Accuracy was measured with eight CPU threads. We compared fp32 transcripts with the source model’s "
                    f"official implementation (Haas-ASR on NeMo, CPU, float32) on the first 200 FLEURS and 200 JVNV "
                    f"utterances in both output styles: {o_eq} of {o_n} matched. On FLEURS, int8 scored "
                    f"{diff:.2f} percentage points above fp32."
                )
            else:
                out.append(
                    f"精度はCPUの8スレッドで測定しました。fp32版の書き起こしを元モデルの公式実装（Haas-ASR、NeMo、CPU・float32）と、"
                    f"FLEURS・JVNVの先頭各200件について両方の出力スタイルで比べ、{o_n}件中{o_eq}件が一致しました。"
                    f"int8版のFLEURSはfp32版より{diff:.2f}ポイント高い値です。"
                )

        out.append(
            "With `intended`, scored against the same references:"
            if en
            else "`intended` で同じ参照文と比べた結果は次のとおりです。"
        )
        out.append(self.intended_table(tags, en))
        return out

    def _speed(self, slug: str, en: bool) -> list[str]:
        """速度とメモリ"""
        tags = [t for t, s in TAGS.items() if s == slug]
        main = tags[0]
        e = self.eval[main]
        env = self.environment(main)
        versions = env["versions"]
        h = "###" if en else "##"
        out: list[str] = []
        out.append(f"{h} Speed and memory" if en else f"{h} 速度とメモリ")
        speed = e["speed_runs"][0]
        machine = f"{env['chip']}（{env['memory_bytes'] // 2**30} GB）、{env['os']}、Python {env['python']}"
        machine_en = (
            f"an {env['chip']} with {env['memory_bytes'] // 2**30} GB of memory, {env['os']} and Python {env['python']}"
        )
        if en:
            out.append(
                f"We measured single-utterance inference on {machine_en}. After {speed['n_warmup_excluded']} warm-ups, "
                f"we timed the remaining {speed['n_utterances']} FLEURS utterances ({speed['audio_seconds']:,.2f} "
                "seconds). Aggregate RTFx divides audio duration by recognition time, excluding model and file loading."
            )
        else:
            out.append(
                f"{machine}での測定です。FLEURSの先頭{speed['n_warmup_excluded']}件でウォームアップし、"
                f"残り{speed['n_utterances']}件の音声{speed['audio_seconds']:,.2f}秒を順に処理しました。"
                "合計RTFxは音声の総秒数を認識処理の総秒数で割った値です。モデルと音声の読み込み時間は含みません。"
            )
        if slug == "onnx":
            out.append(self.speed_table(tags, en))
            out.append(
                f"We used the CPU provider in ONNX Runtime {versions['onnxruntime']}. The best thread count differs between fp32 and int8, and the CPU instruction set can affect int8 results."
                if en
                else f"ONNX Runtime {versions['onnxruntime']}のCPU実行です。fp32とint8で速度が出るスレッド数が異なり、int8の結果はCPUの命令セットによって変わる場合があります。"
            )
        else:
            out.append(self.speed_table(["mlx-bf16", "mlx-8bit"], en))
            out.append(
                f"Both runs used MLX {versions['mlx']} with a 1 GiB cache limit. The 8-bit model used less memory, while bf16 transcribed faster on this Mac."
                if en
                else f"MLX {versions['mlx']}で、キャッシュ上限を1 GiBにそろえた比較です。8bit版は必要なメモリが少なく、このMacではbf16版のほうが高速でした。"
            )
        out.append(self.links(en))
        return out

    def _files(self, slug: str, en: bool) -> list[str]:
        """配布ファイル"""
        tags = [t for t, s in TAGS.items() if s == slug]
        h = "###" if en else "##"
        out: list[str] = []
        out.append(f"{h} Files" if en else f"{h} 配布ファイル")
        out.append(
            "The evaluation tags above link to per-file byte counts and SHA-256 checksums, benchmark settings and "
            "aggregate results. Audio and transcripts are excluded."
            if en
            else "ファイルごとのバイト数とSHA-256は、比較表の評価タグから確認できます。JSONには評価時の設定と集計値を収録し、"
            "音声や書き起こしは含めていません。"
        )
        out.append(self.files_table(tags, en))
        if slug == "onnx":
            out.append(self.io_spec(en))
        return out

    def _limitations(self, slug: str, en: bool) -> list[str]:
        """制限事項"""
        v = self.version
        h = "###" if en else "##"
        name = f"Haas-ja-v{v}-{slug}"
        out: list[str] = []
        out.append(f"{h} Limitations" if en else f"{h} 制限事項")
        out.append(
            "Audio is converted to 16 kHz mono. Recordings longer than 30 seconds are split near quiet points. A cut "
            "in the middle of speech can reduce accuracy. Check overlapping speech, noise and proper names carefully."
            if en
            else "音声は16 kHzのモノラルに変換します。30秒を超える録音は静かな位置で分割するため、文の途中で切れると精度が下がることがあります。"
            "発話の重なりや雑音、固有名詞に注意してください。"
        )
        if slug in ("mlx", "onnx"):
            lg = self.long if slug == "mlx" else self.long_onnx
            name = "MLX bf16" if slug == "mlx" else "ONNX fp32"
            minutes = lg["audio_seconds"] / 60
            if en:
                out.append(
                    f"With {name} on {lg['n_utterances']} FLEURS utterances, strict CER was "
                    f"{lg['cer_per_utterance_concat']['cer_strict']:.2f}% when transcribed one at a time and "
                    f"{lg['cer_longform']['cer_strict']:.2f}% when joined into one {minutes:.1f}-minute recording and "
                    "split automatically."
                )
            else:
                out.append(
                    f"FLEURSの{lg['n_utterances']}発話を使った{name}の比較では、発話ごとのstrict CERが"
                    f"{lg['cer_per_utterance_concat']['cer_strict']:.2f}%、{minutes:.1f}分に連結して自動分割した場合は"
                    f"{lg['cer_longform']['cer_strict']:.2f}%でした。"
                )
        out.append(
            "This implementation processes one file at a time. Timestamps refer to tokens at 80 ms intervals. Of the "
            f"functions of Haas-ja-v{v}, it supports offline transcription in both output styles. Focus mode (following "
            "one enrolled speaker), streaming recognition and custom vocabulary are unsupported; the source model’s "
            "official implementation provides them."
            if en
            else "この実装はファイルを1件ずつ処理します。時刻はトークン単位で、80ミリ秒刻みです。"
            f"Haas-ja-v{v}の機能のうち、対応しているのはオフライン認識と2つの出力スタイルです。"
            "話者を指定するフォーカスモード、ストリーミング認識、カスタム語彙には対応していません。これらは元モデルの公式実装で使えます。"
        )
        return out

    def _license(self, slug: str, en: bool) -> list[str]:
        """ライセンスと帰属"""
        h = "###" if en else "##"
        out: list[str] = []
        out.append(f"{h} License and attribution" if en else f"{h} ライセンスと帰属")
        lic, notice = f"{self.url(slug)}/blob/main/LICENSE", f"{self.url(slug)}/blob/main/NOTICE"
        refs = (
            "[NVIDIA NeMo](https://github.com/NVIDIA/NeMo), [Haas-ASR](https://github.com/third-intelligence/Haas-ASR), "
            "[haas-mlx](https://github.com/matsuurajun/haas-mlx), [Sanami/haas-ja-onnx](https://huggingface.co/Sanami/haas-ja-onnx)"
        )
        fla = "[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)"
        if en:
            out.append(
                "Third Intelligence, Inc. holds the copyright to the source model. This unofficial derivative is "
                "independent of Third Intelligence, Inc., which does not endorse or sponsor it."
            )
            out.append(
                f"The weights and inference code are available under [Apache License 2.0]({lic}). See [NOTICE]({notice}) "
                "for attribution."
            )
            out.append(
                f"We consulted {refs} (Apache-2.0) and {fla} (MIT). FLEURS is licensed under CC BY 4.0 and JVNV under "
                "CC BY-SA 4.0."
            )
        else:
            out.append(
                "元モデルの著作権はThird Intelligence, Inc.に帰属します。本モデルは同社の提携・承認・後援を受けていない非公式の派生版です。"
            )
            out.append(
                f"重みと推論コードは[Apache License 2.0]({lic})で提供します。帰属表示は[NOTICE]({notice})をご覧ください。"
            )
            out.append(
                f"参考にした実装は{refs}（Apache-2.0）と{fla}（MIT）です。"
                "評価音声のライセンスはFLEURSがCC BY 4.0、JVNVがCC BY-SA 4.0です。"
            )
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--publish", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--previous-version", default="1.0")
    args = parser.parse_args()
    release = Release(args)
    for slug in ("mlx", "mlx-8bit", "onnx"):
        (args.publish / slug / "README.md").write_text(release.card(slug), encoding="utf-8")


if __name__ == "__main__":
    main()
