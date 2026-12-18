---
license: apache-2.0
language:
  - ja
library_name: mlx
pipeline_tag: automatic-speech-recognition
base_model: third-intelligence/Haas-ja-v1.5
base_model_relation: quantized
datasets:
  - google/fleurs
tags:
  - japanese
  - asr
  - apple-silicon
  - quantized
  - offline
  - fastconformer
  - tdt
  - haas
---

# Haas-ja-v1.5-lite

[English](#english)

**日本語音声をMacやLinuxで文字に起こす、約129 MBの音声認識モデルです。** [Third IntelligenceのHaas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5)を合同会社馬車馬テクノロジーズが軽量化しました。モデルと実行環境を一度用意すれば、音声を外部へ送らずにオフラインで使えます。

通常版の保存容量は **129.32 MB**。当社の[元の重みを保持したMLX版](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx)から **89.50%削減**しました。Google FLEURSの日本語テスト音声を使い、元モデルと3種類の認識精度を比較しました。全650件の文字誤り率（CER）は、元モデルの3.2323%に対して通常版が3.6547%（+0.4224ポイント）、軽量版が3.6455%（+0.4132ポイント）、高精度版が3.6088%（+0.3765ポイント）でした。

![元の重みを保持したMLX版とHaas-ja-v1.5-liteの3種類のモデル容量とFLEURS日本語testの文字誤り率](assets/size-cer.png)

## モデルの選び方

| 版 | 評価タグ（JSON） | 保存容量 | test CER ↓ | 元モデルとの差 | モデルの場所 |
|---|---|---:|---:|---:|---|
| 通常版（Standard） | [g166](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/blob/main/evaluation/g166-all.json) | 129.32 MB | 3.6547% | +0.422ポイント | [リポジトリ直下](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/tree/main) |
| 軽量版（Small） | [g178](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/blob/main/evaluation/g178-all.json) | 124.11 MB | 3.6455% | +0.413ポイント | [variants/small](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/tree/main/variants/small) |
| 高精度版（Accurate） | [g155](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/blob/main/evaluation/g155-all.json) | 134.58 MB | 3.6088% | +0.376ポイント | [variants/accurate](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/tree/main/variants/accurate) |
| 元の重みを保持したMLX版（bf16） | [bf16](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/blob/main/evaluation/bf16-all.json) | 1,232.12 MB | 3.2323% | 基準 | [別リポジトリ](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx) |

1 MBは1,000,000バイト。各版の `model.safetensors`、`tokenizer.model`、`config.json`、`LICENSE`、`NOTICE` の合計です。3版をまとめて取得すると約388 MBになります。コードと実行環境の容量は別途必要です。

## 使い方

[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)で通常版をダウンロードし、OSに合わせて実行します。`audio.wav` は音声ファイルのパスに置き換えてください。

```bash
hf download basyauma-tech/Haas-ja-v1.5-lite --exclude 'variants/*' --local-dir Haas-ja-v1.5-lite
cd Haas-ja-v1.5-lite
```

### macOS

Appleシリコン搭載のMacで、Xcode Command Line Toolsと[uv](https://docs.astral.sh/uv/)を使います。

```bash
uv sync --frozen --no-dev --extra mlx --python 3.12
clang++ -std=c++17 -O3 -shared src/haas_ja_local/mobile_codec.cpp -o src/haas_ja_local/mobile_codec.dylib
.venv/bin/haas-ja-local transcribe . "audio.wav"
```

### Linux

CPUで実行します。Python 3.12（venv）、g++、glibc 2.35以降が必要です。

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e . 'mlx[cpu]==0.32.4'
g++ -std=c++17 -O3 -fPIC -shared src/haas_ja_local/mobile_codec.cpp -o mobile_codec.so
HAAS_CODEC="$PWD/mobile_codec.so" .venv/bin/haas-ja-local transcribe . "audio.wav"
```

### 出力スタイル

Haas-ja-v1.5は書き起こしのスタイルを2つから選べます。既定の `verbatim` は言いよどみや言い直しを含めて発話どおりに書き、`intended` はそれらを除いて書きます。`--mode` で指定します。

```bash
.venv/bin/haas-ja-local transcribe . "audio.wav" --mode intended
```

## 認識精度

[Google FLEURS 日本語](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ja_jp)の配布WAVとTSV第4列を使いました。全版とも前処理と復号方法（`verbatim`、ビーム幅6）を揃え、jacer 1.2.0の `cer_strict` で測定しました。置換、削除、挿入の合計を正規化後の参照文字数の合計で割っています。小さいほど誤りが少ない指標です。

| 分割 | 発話数 | MLX bf16版 | 通常版 | 軽量版 | 高精度版 |
|---|---:|---:|---:|---:|---:|
| **test** | **650** | 3.2323% | 3.6547% | 3.6455% | 3.6088% |
| dev | 266 | 2.2068% | 2.5967% | 2.6513% | 2.6279% |
| train | 2,292 | 2.6632% | 2.8047% | 2.7975% | 2.7397% |
| 全件（trainを含む参考値） | 3,208 | 2.7439% | 2.9636% | 2.9611% | 2.9104% |

testの音声は計8,511.12秒、参照文字数は32,670文字。通常版の誤りは1,194文字（置換809、削除219、挿入166）、MLX bf16版は1,056文字でした。発話単位の対応ありブートストラップによる差の95%区間は+0.227〜+0.628ポイントです。3版の誤りは1,179〜1,194文字です。

trainの2,112件の音声を、正解文を使わずに量子化・蒸留に利用しました。devとtestは学習に使っていません。3版の量子化の刻みと学習の設定は[Haas-ja-v1.0-lite](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite)と同じです。会議の同時発話や雑音、方言、固有名詞を含む音声では結果が変わります。重要な記録は元の音声と照らし合わせてください。

## 速度とメモリ

通常版をApple M5 Max（128 GB）、macOS 27.2、Python 3.12.15、MLX 0.32.4で実行しました。バッチ1、ビーム幅6でtestの先頭3件をウォームアップに使い、残り647件（8,473.62秒）を合計54.21秒で処理しました。**音声長の約156倍速**で、モデルの読み込み（2.79秒）と音声ファイルの読み込みは処理時間から除外しています。

この測定でのMLX割り当てのピークは約840 MB、プロセスの最大常駐メモリは約1.01 GBでした。保存サイズと実行時メモリは異なります。音声認識はMacとLinux（ARM64、CPU）で動作を確認し、精度と速度はMacで測定しました。重みの復号部（C++）はiOS・Androidのarm64向けにもビルドできますが、音声認識には別途ランタイムが必要です。

## 軽量化の方法と配布物

24層のエンコーダーで264個の行列を一つずつ量子化し、後続層の出力がどれだけ変わるかを調べました。その影響が大きい行列には細かな刻みを割り当て、層ごとに、続いて全層を通して元モデルの出力に近づけるようスケールを調整しました。

通常版では整数化した重みの93.25%が −1、0、+1 です。残りには絶対値2以上の値も残しています。全重みを三値に固定せず、出現頻度に応じてrANSで符号化しました。

話者を指定するフォーカスモード、ストリーミング認識、カスタム語彙には対応していません。これらは元モデルの公式実装で使えます。

- [評価結果と再現手順](docs/mobile.md)に計測コマンド、データセットのリビジョン、各版の変換条件を記載しています。
- [評価データ](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/tree/main/evaluation)には3版と元モデルの集計、信頼区間、速度測定の結果を収録しています。音声や参照文は含めていません。
- [SHA256SUMS](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/blob/main/SHA256SUMS)には3版のファイル検証用ハッシュを収録しています。

## ライセンス

[Apache License 2.0](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/blob/main/LICENSE)。[NOTICE](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/blob/main/NOTICE)もご覧ください。これは合同会社馬車馬テクノロジーズによる非公式の派生版です。Third Intelligence, Inc.との提携・承認・後援関係はありません。較正と評価に使用した[Google FLEURS](https://huggingface.co/datasets/google/fleurs)は[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)です。

---

## English

**Haas-ja-v1.5-lite transcribes Japanese speech offline on macOS and Linux.** Basyauma Technologies LLC compressed [Third Intelligence’s Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) to reduce the amount of storage it needs. Once you install the software and download the model, your recordings stay on your computer.

The Standard edition takes **129.32 MB** on disk, **89.50% less** than our [bf16 MLX conversion](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx), which preserves the original weights. Across all 650 Japanese test utterances in Google FLEURS, the character error rate (CER) increased from 3.2323% to 3.6547%, a difference of 0.4224 percentage points.

![Japanese FLEURS test CER and storage for the bf16 baseline and the Standard, Small and Accurate editions](assets/size-cer-en.png)

### Choose an edition

| Edition | Evaluation tag (JSON) | Size on disk | Test CER ↓ | Change from baseline | Model directory |
|---|---|---:|---:|---:|---|
| Standard | [g166](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/blob/main/evaluation/g166-all.json) | 129.32 MB | 3.6547% | +0.4224 percentage points | [Repository root](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/tree/main) |
| Small | [g178](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/blob/main/evaluation/g178-all.json) | 124.11 MB | 3.6455% | +0.4132 percentage points | [variants/small](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/tree/main/variants/small) |
| Accurate | [g155](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/blob/main/evaluation/g155-all.json) | 134.58 MB | 3.6088% | +0.3765 percentage points | [variants/accurate](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/tree/main/variants/accurate) |
| MLX bf16 | [bf16](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/blob/main/evaluation/bf16-all.json) | 1,232.12 MB | 3.2323% | Baseline | [Separate repository](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx) |

Standard is the default download in the instructions below. Small uses the least storage.

Each size includes `model.safetensors`, `tokenizer.model`, `config.json`, `LICENSE` and `NOTICE`. One MB is 1,000,000 bytes. All three editions together take about 388 MB, plus the code and runtime dependencies.

### Quick start

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) to download Standard and the included runtime. Follow the steps for your operating system and replace `audio.wav` with the path to your recording.

```bash
hf download basyauma-tech/Haas-ja-v1.5-lite --exclude 'variants/*' --local-dir Haas-ja-v1.5-lite
cd Haas-ja-v1.5-lite
```

#### macOS on Apple silicon

Install Xcode Command Line Tools and [uv](https://docs.astral.sh/uv/), then run the following commands.

```bash
uv sync --frozen --no-dev --extra mlx --python 3.12
clang++ -std=c++17 -O3 -shared src/haas_ja_local/mobile_codec.cpp -o src/haas_ja_local/mobile_codec.dylib
.venv/bin/haas-ja-local transcribe . "audio.wav"
```

#### Linux on CPU

Use Python 3.12 with `venv`, g++ and glibc 2.35 or later.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e . 'mlx[cpu]==0.32.4'
g++ -std=c++17 -O3 -fPIC -shared src/haas_ja_local/mobile_codec.cpp -o mobile_codec.so
HAAS_CODEC="$PWD/mobile_codec.so" .venv/bin/haas-ja-local transcribe . "audio.wav"
```

#### Output style

Haas-ja-v1.5 writes in one of two styles. `verbatim`, the default, keeps what was said, fillers and restarts included. `intended` leaves them out. Choose the style with `--mode`.

```bash
.venv/bin/haas-ja-local transcribe . "audio.wav" --mode intended
```

### Recognition accuracy

We used the original WAV files and the transcripts in the fourth TSV column of [Google FLEURS, Japanese](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ja_jp). We applied the same preprocessing and decoding settings (`verbatim`, beam width six) to all four models and scored them with `cer_strict` in jacer 1.2.0. CER is the total number of character substitutions, deletions and insertions divided by the total number of normalized reference characters. Lower is better.

| Split | Utterances | MLX bf16 | Standard | Small | Accurate |
|---|---:|---:|---:|---:|---:|
| **Test** | **650** | 3.2323% | 3.6547% | 3.6455% | 3.6088% |
| Development | 266 | 2.2068% | 2.5967% | 2.6513% | 2.6279% |
| Training | 2,292 | 2.6632% | 2.8047% | 2.7975% | 2.7397% |
| All splits, including training | 3,208 | 2.7439% | 2.9636% | 2.9611% | 2.9104% |

The test split contains 8,511.12 seconds of audio and 32,670 reference characters. Standard made 1,194 errors, including 809 substitutions, 219 deletions and 166 insertions. The bf16 baseline made 1,056 errors. A paired bootstrap over utterances gave a 95% confidence interval of +0.227 to +0.628 percentage points for the difference in CER. The three editions made between 1,179 and 1,194 errors.

We used 2,112 training utterances without their transcripts for quantization and distillation. We excluded development and test audio from training. The quantization steps and training settings of the three editions are those of [Haas-ja-v1.0-lite](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite). The combined score includes training audio. Use the test results to compare editions.

Accuracy may vary with overlapping speech, background noise, regional dialects and proper names. Check important transcripts against the original recordings.

### Speed and memory

We measured Standard on an Apple M5 Max with 128 GB of memory, macOS 27.2, Python 3.12.15 and MLX 0.32.4. We used a batch size of one and a beam width of six. After 3 warm-up utterances, the model transcribed the remaining 647 test utterances (8,473.62 seconds of audio) in 54.21 seconds, or **about 156 times real time**. Timing excludes model loading (2.79 seconds) and reading the audio files.

Peak MLX allocation was about 840 MB, and peak resident memory for the process was about 1.01 GB. These figures describe memory during inference. The sizes in the comparison table describe storage on disk.

We tested transcription on macOS and Linux (ARM64 CPU). We measured accuracy and speed on the Mac. The C++ weight decoder also builds for ARM64 iOS and Android. That component unpacks weights and requires a separate inference runtime.

### How compression works

We quantized each of the 264 matrices in the 24-layer encoder separately and measured how much the output changed in subsequent layers. Matrices that had a larger effect received finer quantization steps. We then adjusted row and column scales to match the original model’s outputs, first layer by layer and then across the full encoder.

In Standard, **93.25% of the quantized weights** have integer codes of −1, 0 or +1. We retained larger magnitudes where needed and used rANS entropy coding to store frequent values in fewer bits.

Focus mode (following one enrolled speaker), streaming recognition and custom vocabulary are unsupported; the source model’s official implementation provides them.

### Evaluation files and reproducibility

- The [reproduction guide](docs/mobile-en.md) includes the evaluation commands, dataset revision and conversion settings for each edition.
- The [evaluation directory](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/tree/main/evaluation) contains aggregate scores, confidence intervals and speed measurements. It excludes audio and reference transcripts.
- [SHA256SUMS](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/blob/main/SHA256SUMS) lists checksums for each edition’s files.

### License and attribution

Haas-ja-v1.5-lite is available under the [Apache License 2.0](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/blob/main/LICENSE). See [NOTICE](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite/blob/main/NOTICE) for attribution.

This is an unofficial derivative by Basyauma Technologies LLC. Third Intelligence, Inc. has no affiliation with Basyauma Technologies LLC and does not endorse or sponsor this release. [Google FLEURS](https://huggingface.co/datasets/google/fleurs), used for calibration and evaluation, is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
