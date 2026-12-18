---
license: apache-2.0
language:
  - ja
library_name: mlx
pipeline_tag: automatic-speech-recognition
base_model: third-intelligence/Haas-ja-v1.0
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

# Haas-ja-v1.0-lite

[English](#english)

**日本語音声をMacやLinuxで文字に起こす、約130 MBの音声認識モデルです。** [Third IntelligenceのHaas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0)を合同会社馬車馬テクノロジーズが軽量化しました。モデルと実行環境を一度用意すれば、音声を外部へ送らずにオフラインで使えます。

通常版の保存容量は **130.23 MB**。当社の[元の重みを保持した従来のMLX版](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx)から **89.43%削減**しました。Google FLEURSの日本語テスト音声を使い、元モデルと3種類の認識精度を比較しました。全650件の文字誤り率（CER）は、元モデルの3.6333%に対して通常版が4.0006%（+0.3673ポイント）、軽量版が4.0588%（+0.4255ポイント）、高精度版が3.9272%（+0.2938ポイント）でした。

![従来のMLX版とHaas-ja-v1.0-liteの3種類のモデル容量とFLEURS日本語testの文字誤り率](assets/size-cer.png)

## モデルの選び方

| 版 | 評価タグ（JSON） | 保存容量 | test CER ↓ | 元モデルとの差 | モデルの場所 |
|---|---|---:|---:|---:|---|
| 通常版（Standard） | [g166](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/blob/main/evaluation/g166-all.json) | 130.23 MB | 4.0006% | +0.367ポイント | [リポジトリ直下](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/tree/main) |
| 軽量版（Small） | [g178](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/blob/main/evaluation/g178-all.json) | 125.07 MB | 4.0588% | +0.425ポイント | [variants/small](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/tree/main/variants/small) |
| 高精度版（Accurate） | [g155](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/blob/main/evaluation/g155-all.json) | 135.44 MB | 3.9272% | +0.294ポイント | [variants/accurate](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/tree/main/variants/accurate) |
| 従来のMLX版（bf16） | [bf16](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/blob/main/evaluation/bf16-all.json) | 1,232.12 MB | 3.6333% | 基準 | [別リポジトリ](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx) |

1 MBは1,000,000バイト。各版の `model.safetensors`、`tokenizer.model`、`config.json`、`LICENSE`、`NOTICE` の合計です。3版をまとめて取得すると約391 MBになります。コードと実行環境の容量は別途必要です。

## 使い方

[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)で通常版をダウンロードし、OSに合わせて実行します。`audio.wav` は音声ファイルのパスに置き換えてください。

```bash
hf download basyauma-tech/Haas-ja-v1.0-lite --exclude 'variants/*' --local-dir Haas-ja-v1.0-lite
cd Haas-ja-v1.0-lite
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

## 認識精度

[Google FLEURS 日本語](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ja_jp)の配布WAVとTSV第4列を使いました。全版とも前処理と復号方法を揃え、jacer 1.2.0の `cer_strict` で測定しました。置換、削除、挿入の合計を正規化後の参照文字数の合計で割っています。小さいほど誤りが少ない指標です。

| 分割 | 発話数 | 従来のMLX版 | 通常版 | 軽量版 | 高精度版 |
|---|---:|---:|---:|---:|---:|
| **test** | **650** | **3.6333%** | 4.0006% | **4.0588%** | **3.9272%** |
| dev | 266 | 2.9554% | 2.9320% | 3.0880% | 2.8384% |
| train | 2,292 | 3.2387% | 3.1667% | 3.2361% | 3.1196% |
| 全件（trainを含む参考値） | 3,208 | 3.2974% | 3.3202% | 3.3943% | 3.2638% |

testの音声は計8,511.12秒、参照文字数は32,670文字。通常版の誤りは1,307文字（置換876、削除257、挿入174）、従来のMLX版は1,187文字でした。発話単位の対応ありブートストラップによる差の95%区間は+0.131〜+0.612ポイントです。

trainの2,112件の音声を、正解文を使わずに量子化・蒸留に利用しました。devとtestは学習に使っていませんが、候補の選定でtestの結果を参照しました。会議の同時発話や雑音、方言、固有名詞を含む音声では結果が変わります。重要な記録は元の音声と照らし合わせてください。

## 速度とメモリ

通常版をApple M5 Max（128 GB）、macOS 27.2、Python 3.12.15、MLX 0.32.4で実行しました。バッチ1、ビーム幅6でtestの先頭3件をウォームアップに使い、残り647件（8,473.62秒）を合計59.33秒で処理しました。**音声長の約143倍速**で、モデルの読み込み（2.95秒）と音声ファイルの読み込みは処理時間から除外しています。

この測定でのMLX割り当てのピークは約840 MB、プロセスの最大常駐メモリは約1.01 GBでした。保存サイズと実行時メモリは異なります。モバイル端末への組み込みに向けて重みの復号部をiOS・Androidのarm64向けにビルドしました。音声認識はMacとLinux（ARM64、CPU）で動作を確認し、精度と速度はMacで測定しました。

## 軽量化の方法と配布物

24層のエンコーダーで264個の行列を一つずつ量子化し、後続層の出力がどれだけ変わるかを調べました。その影響が大きい行列には細かな刻みを割り当て、層ごとに、続いて全層を通して元モデルの出力に近づけるようスケールを調整しました。

通常版では整数化した重みの92.86%が −1、0、+1 です。残りには絶対値2以上の値も残しています。全重みを三値に固定せず、出現頻度に応じてrANSで符号化しました。

- [評価結果と再現手順](docs/mobile.md)に計測コマンド、データセットのリビジョン、各版の変換条件を記載しています。
- [評価データ](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/tree/main/evaluation)には3版と元モデルの集計、信頼区間、速度測定の結果を収録しています。音声や参照文は含めていません。
- [SHA256SUMS](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/blob/main/SHA256SUMS)には3版のファイル検証用ハッシュを収録しています。

## ライセンス

[Apache License 2.0](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/blob/main/LICENSE)。[NOTICE](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/blob/main/NOTICE)もご覧ください。これは合同会社馬車馬テクノロジーズによる非公式の派生版です。Third Intelligence, Inc.との提携・承認・後援関係はありません。較正と評価に使用した[Google FLEURS](https://huggingface.co/datasets/google/fleurs)は[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)です。

## English

**Haas-ja-v1.0-lite transcribes Japanese speech offline on macOS and Linux.** Basyauma Technologies LLC compressed [Third Intelligence’s Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0) to reduce the amount of storage it needs. Once you install the software and download the model, your recordings stay on your computer.

The Standard edition takes **130.23 MB** on disk, **89.43% less** than our [bf16 MLX conversion](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx), which preserves the original weights. Across all 650 Japanese test utterances in Google FLEURS, the character error rate (CER) increased from 3.6333% to 4.0006%, a difference of 0.3673 percentage points.

![Japanese FLEURS test CER and storage for the bf16 baseline and the Standard, Small and Accurate editions](assets/size-cer-en.png)

### Choose an edition

| Edition | Evaluation tag (JSON) | Size on disk | Test CER ↓ | Change from baseline | Model directory |
|---|---|---:|---:|---:|---|
| Standard | [g166](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/blob/main/evaluation/g166-all.json) | 130.23 MB | 4.0006% | +0.3673 percentage points | [Repository root](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/tree/main) |
| Small | [g178](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/blob/main/evaluation/g178-all.json) | 125.07 MB | 4.0588% | +0.4255 percentage points | [variants/small](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/tree/main/variants/small) |
| Accurate | [g155](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/blob/main/evaluation/g155-all.json) | 135.44 MB | 3.9272% | +0.2938 percentage points | [variants/accurate](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/tree/main/variants/accurate) |
| MLX bf16 | [bf16](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/blob/main/evaluation/bf16-all.json) | 1,232.12 MB | 3.6333% | Baseline | [Separate repository](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx) |

Standard is the default download in the instructions below. Small uses the least storage. Accurate had the lowest CER among the three compressed editions.

Each size includes `model.safetensors`, `tokenizer.model`, `config.json`, `LICENSE` and `NOTICE`. One MB is 1,000,000 bytes. All three editions together take about 391 MB, plus the code and runtime dependencies.

### Quick start

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) to download Standard and the included runtime. Follow the steps for your operating system and replace `audio.wav` with the path to your recording.

```bash
hf download basyauma-tech/Haas-ja-v1.0-lite --exclude 'variants/*' --local-dir Haas-ja-v1.0-lite
cd Haas-ja-v1.0-lite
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

### Recognition accuracy

We used the original WAV files and the transcripts in the fourth TSV column of [Google FLEURS, Japanese](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ja_jp). We applied the same preprocessing and decoding settings to all four models and scored them with `cer_strict` in jacer 1.2.0. CER is the total number of character substitutions, deletions and insertions divided by the total number of normalized reference characters. Lower is better.

| Split | Utterances | MLX bf16 | Standard | Small | Accurate |
|---|---:|---:|---:|---:|---:|
| **Test** | **650** | **3.6333%** | **4.0006%** | **4.0588%** | **3.9272%** |
| Development | 266 | 2.9554% | 2.9320% | 3.0880% | 2.8384% |
| Training | 2,292 | 3.2387% | 3.1667% | 3.2361% | 3.1196% |
| All splits, including training | 3,208 | 3.2974% | 3.3202% | 3.3943% | 3.2638% |

The test split contains 8,511.12 seconds of audio and 32,670 reference characters. Standard made 1,307 errors, including 876 substitutions, 257 deletions and 174 insertions. The bf16 baseline made 1,187 errors. A paired bootstrap over utterances gave a 95% confidence interval of +0.131 to +0.612 percentage points for the difference in CER.

We used 2,112 training utterances without their transcripts for quantization and distillation. We excluded development and test audio from training, but considered test scores when selecting the released models. The combined score includes training audio. Use the test results to compare editions.

Accuracy may vary with overlapping speech, background noise, regional dialects and proper names. Check important transcripts against the original recordings.

### Speed and memory

We measured Standard on an Apple M5 Max with 128 GB of memory, macOS 27.2, Python 3.12.15 and MLX 0.32.4. We used a batch size of one and a beam width of six. After three warm-up utterances, the model transcribed the remaining 647 test utterances (8,473.62 seconds of audio) in 59.33 seconds, or **about 143 times real time**. Timing excludes model loading (2.95 seconds) and reading the audio files.

Peak MLX allocation was about 840 MB, and peak resident memory for the process was about 1.01 GB. These figures describe memory during inference. The sizes in the comparison table describe storage on disk.

We tested transcription on macOS and Linux (ARM64 CPU). We measured accuracy and speed on the Mac. For mobile integration, we also built the C++ weight decoder for ARM64 iOS and Android. That component unpacks weights and requires a separate inference runtime.

### How compression works

We quantized each of the 264 matrices in the 24-layer encoder separately and measured how much the output changed in subsequent layers. Matrices that had a larger effect received finer quantization steps. We then adjusted row and column scales to match the original model’s outputs, first layer by layer and then across the full encoder.

In Standard, **92.86% of the quantized weights** have integer codes of −1, 0 or +1. We retained larger magnitudes where needed and used rANS entropy coding to store frequent values in fewer bits.

### Evaluation files and reproducibility

- The [reproduction guide](docs/mobile-en.md) includes the evaluation commands, dataset revision and conversion settings for each edition.
- The [evaluation directory](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/tree/main/evaluation) contains aggregate scores, confidence intervals and speed measurements. It excludes audio and reference transcripts.
- [SHA256SUMS](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/blob/main/SHA256SUMS) lists checksums for each edition’s files.

### License and attribution

Haas-ja-v1.0-lite is available under the [Apache License 2.0](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/blob/main/LICENSE). See [NOTICE](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/blob/main/NOTICE) for attribution.

This is an unofficial derivative by Basyauma Technologies LLC. Third Intelligence, Inc. has no affiliation with Basyauma Technologies LLC and does not endorse or sponsor this release. [Google FLEURS](https://huggingface.co/datasets/google/fleurs), used for calibration and evaluation, is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
