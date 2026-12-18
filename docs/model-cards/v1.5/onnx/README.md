---
license: apache-2.0
language:
  - ja
library_name: onnx
pipeline_tag: automatic-speech-recognition
base_model: third-intelligence/Haas-ja-v1.5
base_model_relation: quantized
tags:
  - onnx
  - onnxruntime
  - cpu
  - japanese
  - speech-recognition
  - asr
  - parakeet
  - tdt
  - fastconformer
---

# Haas-ja-v1.5-onnx

[English](#english)

**ONNX Runtimeを使い、CPUで日本語音声をオフラインで文字に起こせます。** fp32版は **2,492.02 MB**、int8版は **627.72 MB**。asr-ja-bench v1.1のFLEURSで文字誤り率（CER）はそれぞれ **3.32%** と **3.63%** でした。

合同会社馬車馬テクノロジーズがThird Intelligenceの[Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5)を変換した非公式版です。fp32版は元のbf16重みをfloat32に変換しました。int8版はエンコーダーとデコーダーにONNX Runtimeの動的量子化を適用しました。

## 使い方

Linux・macOSなどのONNX Runtime対応CPU環境で、Python 3.12とGitを用意します。`audio.wav` を手元の音声ファイルに置き換えてください。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub "haas-ja-local[onnx] @ git+https://github.com/basyauma-tech/haas-ja-local.git"
hf download basyauma-tech/Haas-ja-v1.5-onnx --exclude 'int8/*' --local-dir Haas-ja-v1.5-onnx-fp32
haas-ja-local transcribe Haas-ja-v1.5-onnx-fp32 "audio.wav" --variant fp32
```

上の例はfp32版だけを取得します。int8版を使う場合は、最後の2行を次に置き換えます。

```bash
hf download basyauma-tech/Haas-ja-v1.5-onnx --exclude 'fp32/*' --local-dir Haas-ja-v1.5-onnx-int8
haas-ja-local transcribe Haas-ja-v1.5-onnx-int8 "audio.wav" --variant int8
```

トークンごとの時刻を出力するには、文字起こしコマンドの末尾に `--json --timestamps` を追加します。

### 出力スタイル

Haas-ja-v1.5は書き起こしのスタイルを2つから選べます。既定の `verbatim` は言いよどみや言い直しを含めて発話どおりに書き、`intended` はそれらを除いて書きます。`--mode` で指定します。

```bash
haas-ja-local transcribe Haas-ja-v1.5-onnx-fp32 "audio.wav" --variant fp32 --mode intended
```

### Pythonから使う

```python
from haas_ja_local import load_audio, load_model, transcribe

backend, tokenizer = load_model("Haas-ja-v1.5-onnx-fp32")
audio = load_audio("audio.wav")
print(transcribe(backend, tokenizer, audio).text)
print(transcribe(backend, tokenizer, audio, mode="intended").text)
```

int8版を取得した場合は、`load_model` に `"Haas-ja-v1.5-onnx-int8"` を渡します。

## モデルの比較

評価タグを開くと、各形式のファイルサイズ、SHA-256、誤りの内訳、速度の測定結果をJSONで確認できます。CERは低いほど高精度です。

| 形式 | 評価タグ（JSON） | 保存容量 | FLEURS CER | JVNV CER |
| --- | --- | ---: | ---: | ---: |
| [MLX bf16](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx) | [mlx-bf16](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx/blob/main/evaluation/mlx-bf16.json) | 1,232.12 MB | 3.3152% | 4.1671% |
| [MLX 8bit](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx-8bit) | [mlx-8bit](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx-8bit/blob/main/evaluation/mlx-8bit.json) | 728.18 MB | 3.3703% | 4.1196% |
| [ONNX fp32](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-onnx) | [onnx-fp32](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-onnx/blob/main/evaluation/onnx-fp32.json) | 2,492.02 MB | 3.3182% | 4.1630% |
| [ONNX int8](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-onnx) | [onnx-int8](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-onnx/blob/main/evaluation/onnx-int8.json) | 627.72 MB | 3.6335% | 4.3321% |

![日本語音声認識4形式のFLEURS・JVNVの文字誤り率と保存容量](assets/comparison-ja.png)

1 MBは100万バイトです。容量には各形式のモデルファイル、設定、辞書、ライセンスと帰属表示を含みます。ONNXは共通の前処理ファイル、2つの出力スタイルのデコーダー、選んだ形式のチェックサムも含みます。

容量をさらに抑えた [Haas-ja-v1.5-lite](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite) も公開しています。Liteの評価にはGoogle FLEURSの配布WAVとビーム幅6を使用しており、この表とは音声形式と復号条件が異なります。

## 認識精度

[asr-ja-bench v1.1](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)のFLEURS（日本語650発話）とJVNV（1,375発話）を使いました。v1.0の変換版を測ったときと同じ音声・同じ条件です。各発話をバッチ1・`verbatim` で貪欲復号し、jacer 1.2.0で採点しました。strict CERは正規化後の置換・削除・挿入の総数を参照文字数の合計で割った値です。右端の列は同じ形式のv1.0の値です。

| 形式 | データ | 誤り数 / 参照文字数 | strict | flex | kana | v1.0のstrict |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ONNX fp32 | FLEURS | 1,084 / 32,668 | 3.32% | 2.66% | 2.24% | 3.69% |
| ONNX fp32 | JVNV | 2,018 / 48,475 | 4.16% | 2.95% | 2.20% | 4.52% |
| ONNX int8 | FLEURS | 1,187 / 32,668 | 3.63% | 2.99% | 2.48% | 4.05% |
| ONNX int8 | JVNV | 2,100 / 48,475 | 4.33% | 3.12% | 2.37% | 4.43% |

flexは表記の違いを一部許容し、kanaは読み仮名で比較します。JVNVはFFmpeg 9.0.2で16 kHzに変換したため、ベンチマーク指定の7.1による変換と波形にわずかな差が生じる可能性があります。元モデルの公表値はasr-ja-bench v2.0によるもので、この表とは直接比べられません。

精度はCPUの8スレッドで測定しました。fp32版の書き起こしを元モデルの公式実装（Haas-ASR、NeMo、CPU・float32）と、FLEURS・JVNVの先頭各200件について両方の出力スタイルで比べ、800件中800件が一致しました。int8版のFLEURSはfp32版より0.32ポイント高い値です。

`intended` で同じ参照文と比べた結果は次のとおりです。

| 形式 | データ | `verbatim` | `intended` |
| --- | --- | ---: | ---: |
| ONNX fp32 | FLEURS | 3.32% | 3.28% |
| ONNX fp32 | JVNV | 4.16% | 4.36% |
| ONNX int8 | FLEURS | 3.63% | 3.65% |
| ONNX int8 | JVNV | 4.33% | 4.50% |

## 速度とメモリ

Apple M5 Max（128 GB）、macOS 27.2、Python 3.12.15での測定です。FLEURSの先頭3件でウォームアップし、残り647件の音声8,473.62秒を順に処理しました。合計RTFxは音声の総秒数を認識処理の総秒数で割った値です。モデルと音声の読み込み時間は含みません。

| 形式 | 実行条件 | 合計RTFx | RTFx中央値 | ピークRSS |
| --- | --- | ---: | ---: | ---: |
| ONNX fp32 | 4スレッド | 74.8 | 74.8 | 3.21 GB |
| ONNX fp32 | 12スレッド | 57.9 | 58.6 | 3.24 GB |
| ONNX int8 | 4スレッド | 74.4 | 75.4 | 1.42 GB |
| ONNX int8 | 12スレッド | 79.7 | 79.6 | 1.46 GB |

ONNX Runtime 1.31.1のCPU実行です。fp32とint8で速度が出るスレッド数が異なり、int8の結果はCPUの命令セットによって変わる場合があります。

[測定条件と再現手順](https://github.com/basyauma-tech/haas-ja-local/blob/main/docs/verification/2026-12-18-haas-ja-v1.5.md) · [推論コード](https://github.com/basyauma-tech/haas-ja-local)

## 配布ファイル

ファイルごとのバイト数とSHA-256は、比較表の評価タグから確認できます。JSONには評価時の設定と集計値を収録し、音声や書き起こしは含めていません。

| ファイル | バイト数 | SHA-256 |
| --- | ---: | --- |
| `config.json` | 707 | `d678c663057d908eb58ee4633118b432cbbeef26f35baf78d76a3c6e479307c5` |
| `tokenizer.model` | 279,608 | `52c26a73ac9dcb40088efdbc1861739b7c2af2b2f20eb5ef365f6c8704c020bf` |
| `LICENSE` | 11,358 | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| `NOTICE` | 753 | `cafdef0733b9e151233634573a3c1f5dd5f1b6ee47a973c9fe1de83323043407` |
| `preprocessor.npz` | 133,686 | `5bfc888f7d8abf1c3df123b47f179b71b69deedd790c1b69349d9bd680c616de` |
| `fp32/encoder.onnx` | 740,878 | `a64e932b0578100ab5bfda5e8b8d562acdb3284355aeb102129f2fa1e3892db0` |
| `fp32/encoder.onnx.data` | 2,435,420,160 | `afe6b9204e1e75a9f20d9c0961534e90e285ba272df2fc238db085c5ebda50b6` |
| `fp32/decoder_joint.onnx` | 27,712,720 | `7d8d4a4d729c5969d8245177083906df6bf7d3140976b6181bf2ddb43b486f07` |
| `fp32/decoder_joint_intended.onnx` | 27,715,512 | `c9ec53f880ae310573b642cca161dd1d9593e4b92079142740af99527beffcff` |
| `fp32/SHA256SUMS` | 342 | `8ea36b94eaa633694b14acf82232b6681182f304d117e083bde3bd06a5ef4395` |
| `int8/encoder.onnx` | 3,198,708 | `3baca0f30d66aed380f263a1164f585a14e86e2bcc476b97968943e4834c1e7f` |
| `int8/encoder.onnx.data` | 609,822,464 | `f0c1cb77df33f345aaa9c27f072502d5703d1a2d67e2d3f7fc0569f84da3dada` |
| `int8/decoder_joint.onnx` | 7,137,058 | `96de35dd1ad19a545fcf700f506545a3960717ef138247ca4afa7fd9659b3fde` |
| `int8/decoder_joint_intended.onnx` | 7,139,951 | `279d959262db98a0f6ebc365e98d38ad612761b9a4b10605951c661d31147911` |
| `int8/SHA256SUMS` | 342 | `009ec72a3951c6c7623ec6ccbac96f3ce1f1698def83638b874f48a8aab89b02` |

### 入出力仕様

opset 17。Bはバッチ、Tは入力フレーム数、T'はエンコード後のフレーム数。

| ネットワーク | 入出力 | 名前・形状・型 |
|---|---|---|
| エンコーダ | 入力 | `audio_signal [B,128,T] float32`、`length [B] int64` |
| エンコーダ | 出力 | `outputs [B,1024,T'] float32`、`encoded_lengths [B] int64` |
| デコーダ＋結合 | 入力 | `encoder_outputs [B,1024,1] float32`、`targets [B,1] int32`、`target_length [B] int32`、`input_states_1/2 [2,B,20480] float32` |
| デコーダ＋結合 | 出力 | `outputs [B,1,1,3078] float32`（語彙3072＋blank＋duration 5）、`prednet_lengths [B] int32`、`output_states_1/2 [2,B,20480] float32` |

`input_states_1`はKDAの再帰状態5×64×64。`input_states_2`はq/k/vのshort convバッファ3×320×4を先頭に置き、残りは0。`decoder_joint.onnx` は `verbatim`、`decoder_joint_intended.onnx` は `intended` で書き起こします。2つの入出力は同じで、エンコーダは共通です。

## 制限事項

音声は16 kHzのモノラルに変換します。30秒を超える録音は静かな位置で分割するため、文の途中で切れると精度が下がることがあります。発話の重なりや雑音、固有名詞に注意してください。

FLEURSの150発話を使ったONNX fp32の比較では、発話ごとのstrict CERが3.53%、33.8分に連結して自動分割した場合は4.89%でした。

この実装はファイルを1件ずつ処理します。時刻はトークン単位で、80ミリ秒刻みです。Haas-ja-v1.5の機能のうち、対応しているのはオフライン認識と2つの出力スタイルです。話者を指定するフォーカスモード、ストリーミング認識、カスタム語彙には対応していません。これらは元モデルの公式実装で使えます。

## ライセンスと帰属

元モデルの著作権はThird Intelligence, Inc.に帰属します。本モデルは同社の提携・承認・後援を受けていない非公式の派生版です。

重みと推論コードは[Apache License 2.0](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-onnx/blob/main/LICENSE)で提供します。帰属表示は[NOTICE](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-onnx/blob/main/NOTICE)をご覧ください。

参考にした実装は[NVIDIA NeMo](https://github.com/NVIDIA/NeMo), [Haas-ASR](https://github.com/third-intelligence/Haas-ASR), [haas-mlx](https://github.com/matsuurajun/haas-mlx), [Sanami/haas-ja-onnx](https://huggingface.co/Sanami/haas-ja-onnx)（Apache-2.0）と[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)（MIT）です。評価音声のライセンスはFLEURSがCC BY 4.0、JVNVがCC BY-SA 4.0です。

---

## English

**Transcribe Japanese speech offline on a CPU with ONNX Runtime.** The fp32 variant takes **2,492.02 MB** and the int8 variant **627.72 MB**. On the FLEURS subset of asr-ja-bench v1.1, their character error rates (CER) were **3.32%** and **3.63%**.

Basyauma Technologies LLC produced this unofficial conversion of [Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) by Third Intelligence. The fp32 variant converts the original bf16 weights to float32. The int8 variant applies ONNX Runtime dynamic quantization to the encoder and the decoders.

### Quick start

Use Python 3.12 and Git on a CPU platform supported by ONNX Runtime, such as Linux or macOS. Replace `audio.wav` with the path to your recording.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub "haas-ja-local[onnx] @ git+https://github.com/basyauma-tech/haas-ja-local.git"
hf download basyauma-tech/Haas-ja-v1.5-onnx --exclude 'int8/*' --local-dir Haas-ja-v1.5-onnx-fp32
haas-ja-local transcribe Haas-ja-v1.5-onnx-fp32 "audio.wav" --variant fp32
```

The example above downloads only the fp32 variant. To use int8, replace the last two lines with the following.

```bash
hf download basyauma-tech/Haas-ja-v1.5-onnx --exclude 'fp32/*' --local-dir Haas-ja-v1.5-onnx-int8
haas-ja-local transcribe Haas-ja-v1.5-onnx-int8 "audio.wav" --variant int8
```

Append `--json --timestamps` to the transcription command for token timestamps.

#### Output style

Haas-ja-v1.5 writes in one of two styles. `verbatim`, the default, keeps what was said, fillers and restarts included. `intended` leaves them out. Choose the style with `--mode`.

```bash
haas-ja-local transcribe Haas-ja-v1.5-onnx-fp32 "audio.wav" --variant fp32 --mode intended
```

#### Python API

```python
from haas_ja_local import load_audio, load_model, transcribe

backend, tokenizer = load_model("Haas-ja-v1.5-onnx-fp32")
audio = load_audio("audio.wav")
print(transcribe(backend, tokenizer, audio).text)
print(transcribe(backend, tokenizer, audio, mode="intended").text)
```

If you downloaded int8, pass `"Haas-ja-v1.5-onnx-int8"` to `load_model`.

### Compare formats

Each evaluation tag links to a JSON file with file sizes, SHA-256 checksums, error counts and timing results. Lower CER is better.

| Format | Evaluation tag (JSON) | Size on disk | FLEURS CER | JVNV CER |
| --- | --- | ---: | ---: | ---: |
| [MLX bf16](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx) | [mlx-bf16](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx/blob/main/evaluation/mlx-bf16.json) | 1,232.12 MB | 3.3152% | 4.1671% |
| [MLX 8bit](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx-8bit) | [mlx-8bit](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx-8bit/blob/main/evaluation/mlx-8bit.json) | 728.18 MB | 3.3703% | 4.1196% |
| [ONNX fp32](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-onnx) | [onnx-fp32](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-onnx/blob/main/evaluation/onnx-fp32.json) | 2,492.02 MB | 3.3182% | 4.1630% |
| [ONNX int8](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-onnx) | [onnx-int8](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-onnx/blob/main/evaluation/onnx-int8.json) | 627.72 MB | 3.6335% | 4.3321% |

![FLEURS and JVNV character error rates and storage for four Japanese ASR formats](assets/comparison-en.png)

Sizes use decimal MB and include the selected weights, configuration, tokenizer, license and attribution. ONNX sizes also include shared preprocessing data, the decoders for both output styles and the selected variant’s checksum file.

[Haas-ja-v1.5-lite](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite) offers smaller downloads. Its benchmark uses the original Google FLEURS WAV files and a beam width of six. The audio format and decoding settings differ from this comparison.

### Recognition accuracy

We used the Japanese FLEURS (650 utterances) and JVNV (1,375 utterances) subsets of [asr-ja-bench v1.1](https://huggingface.co/datasets/third-intelligence/asr-ja-bench), the same files and settings as for our v1.0 conversions. We decoded one utterance at a time with greedy TDT decoding in the `verbatim` style and scored the results with jacer 1.2.0. Strict CER divides total substitutions, deletions and insertions by the total reference character count after normalization. The last column is the same format of v1.0.

| Format | Subset | Errors / characters | Strict | Flex | Kana | v1.0 strict |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ONNX fp32 | FLEURS | 1,084 / 32,668 | 3.32% | 2.66% | 2.24% | 3.69% |
| ONNX fp32 | JVNV | 2,018 / 48,475 | 4.16% | 2.95% | 2.20% | 4.52% |
| ONNX int8 | FLEURS | 1,187 / 32,668 | 3.63% | 2.99% | 2.48% | 4.05% |
| ONNX int8 | JVNV | 2,100 / 48,475 | 4.33% | 3.12% | 2.37% | 4.43% |

Flex allows some spelling variations. Kana compares phonetic readings. We resampled JVNV to 16 kHz with FFmpeg 9.0.2, which may yield small waveform differences from the benchmark’s specified FFmpeg 7.1. The source model’s published scores use asr-ja-bench v2.0, so they are not directly comparable with this table.

Accuracy was measured with eight CPU threads. We compared fp32 transcripts with the source model’s official implementation (Haas-ASR on NeMo, CPU, float32) on the first 200 FLEURS and 200 JVNV utterances in both output styles: 800 of 800 matched. On FLEURS, int8 scored 0.32 percentage points above fp32.

With `intended`, scored against the same references:

| Format | Subset | `verbatim` | `intended` |
| --- | --- | ---: | ---: |
| ONNX fp32 | FLEURS | 3.32% | 3.28% |
| ONNX fp32 | JVNV | 4.16% | 4.36% |
| ONNX int8 | FLEURS | 3.63% | 3.65% |
| ONNX int8 | JVNV | 4.33% | 4.50% |

### Speed and memory

We measured single-utterance inference on an Apple M5 Max with 128 GB of memory, macOS 27.2 and Python 3.12.15. After 3 warm-ups, we timed the remaining 647 FLEURS utterances (8,473.62 seconds). Aggregate RTFx divides audio duration by recognition time, excluding model and file loading.

| Format | Execution | Aggregate RTFx | Median RTFx | Peak RSS |
| --- | --- | ---: | ---: | ---: |
| ONNX fp32 | 4 threads | 74.8 | 74.8 | 3.21 GB |
| ONNX fp32 | 12 threads | 57.9 | 58.6 | 3.24 GB |
| ONNX int8 | 4 threads | 74.4 | 75.4 | 1.42 GB |
| ONNX int8 | 12 threads | 79.7 | 79.6 | 1.46 GB |

We used the CPU provider in ONNX Runtime 1.31.1. The best thread count differs between fp32 and int8, and the CPU instruction set can affect int8 results.

[Benchmark and reproduction notes (Japanese)](https://github.com/basyauma-tech/haas-ja-local/blob/main/docs/verification/2026-12-18-haas-ja-v1.5.md) · [Inference code](https://github.com/basyauma-tech/haas-ja-local)

### Files

The evaluation tags above link to per-file byte counts and SHA-256 checksums, benchmark settings and aggregate results. Audio and transcripts are excluded.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `config.json` | 707 | `d678c663057d908eb58ee4633118b432cbbeef26f35baf78d76a3c6e479307c5` |
| `tokenizer.model` | 279,608 | `52c26a73ac9dcb40088efdbc1861739b7c2af2b2f20eb5ef365f6c8704c020bf` |
| `LICENSE` | 11,358 | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| `NOTICE` | 753 | `cafdef0733b9e151233634573a3c1f5dd5f1b6ee47a973c9fe1de83323043407` |
| `preprocessor.npz` | 133,686 | `5bfc888f7d8abf1c3df123b47f179b71b69deedd790c1b69349d9bd680c616de` |
| `fp32/encoder.onnx` | 740,878 | `a64e932b0578100ab5bfda5e8b8d562acdb3284355aeb102129f2fa1e3892db0` |
| `fp32/encoder.onnx.data` | 2,435,420,160 | `afe6b9204e1e75a9f20d9c0961534e90e285ba272df2fc238db085c5ebda50b6` |
| `fp32/decoder_joint.onnx` | 27,712,720 | `7d8d4a4d729c5969d8245177083906df6bf7d3140976b6181bf2ddb43b486f07` |
| `fp32/decoder_joint_intended.onnx` | 27,715,512 | `c9ec53f880ae310573b642cca161dd1d9593e4b92079142740af99527beffcff` |
| `fp32/SHA256SUMS` | 342 | `8ea36b94eaa633694b14acf82232b6681182f304d117e083bde3bd06a5ef4395` |
| `int8/encoder.onnx` | 3,198,708 | `3baca0f30d66aed380f263a1164f585a14e86e2bcc476b97968943e4834c1e7f` |
| `int8/encoder.onnx.data` | 609,822,464 | `f0c1cb77df33f345aaa9c27f072502d5703d1a2d67e2d3f7fc0569f84da3dada` |
| `int8/decoder_joint.onnx` | 7,137,058 | `96de35dd1ad19a545fcf700f506545a3960717ef138247ca4afa7fd9659b3fde` |
| `int8/decoder_joint_intended.onnx` | 7,139,951 | `279d959262db98a0f6ebc365e98d38ad612761b9a4b10605951c661d31147911` |
| `int8/SHA256SUMS` | 342 | `009ec72a3951c6c7623ec6ccbac96f3ce1f1698def83638b874f48a8aab89b02` |

#### Input/output specification

Opset 17. B is batch size, T is input frames, and T' is encoded frames.

| Network | Direction | Names, shapes and types |
|---|---|---|
| Encoder | Input | `audio_signal [B,128,T] float32`, `length [B] int64` |
| Encoder | Output | `outputs [B,1024,T'] float32`, `encoded_lengths [B] int64` |
| Decoder + joint | Input | `encoder_outputs [B,1024,1] float32`, `targets [B,1] int32`, `target_length [B] int32`, `input_states_1/2 [2,B,20480] float32` |
| Decoder + joint | Output | `outputs [B,1,1,3078] float32` (vocabulary 3072 + blank + duration 5), `prednet_lengths [B] int32`, `output_states_1/2 [2,B,20480] float32` |

`input_states_1` holds the KDA recurrent state, 5×64×64. `input_states_2` holds q/k/v short conv buffers, 3×320×4, at the beginning; the remainder is 0. `decoder_joint.onnx` writes in the `verbatim` style and `decoder_joint_intended.onnx` in the `intended` style. Both have the same inputs and outputs and share the encoder.

### Limitations

Audio is converted to 16 kHz mono. Recordings longer than 30 seconds are split near quiet points. A cut in the middle of speech can reduce accuracy. Check overlapping speech, noise and proper names carefully.

With ONNX fp32 on 150 FLEURS utterances, strict CER was 3.53% when transcribed one at a time and 4.89% when joined into one 33.8-minute recording and split automatically.

This implementation processes one file at a time. Timestamps refer to tokens at 80 ms intervals. Of the functions of Haas-ja-v1.5, it supports offline transcription in both output styles. Focus mode (following one enrolled speaker), streaming recognition and custom vocabulary are unsupported; the source model’s official implementation provides them.

### License and attribution

Third Intelligence, Inc. holds the copyright to the source model. This unofficial derivative is independent of Third Intelligence, Inc., which does not endorse or sponsor it.

The weights and inference code are available under [Apache License 2.0](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-onnx/blob/main/LICENSE). See [NOTICE](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-onnx/blob/main/NOTICE) for attribution.

We consulted [NVIDIA NeMo](https://github.com/NVIDIA/NeMo), [Haas-ASR](https://github.com/third-intelligence/Haas-ASR), [haas-mlx](https://github.com/matsuurajun/haas-mlx), [Sanami/haas-ja-onnx](https://huggingface.co/Sanami/haas-ja-onnx) (Apache-2.0) and [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (MIT). FLEURS is licensed under CC BY 4.0 and JVNV under CC BY-SA 4.0.
