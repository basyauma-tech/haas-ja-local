---
license: apache-2.0
language:
  - ja
library_name: mlx
pipeline_tag: automatic-speech-recognition
base_model: third-intelligence/Haas-ja-v1.5
base_model_relation: quantized
tags:
  - mlx
  - apple-silicon
  - japanese
  - speech-recognition
  - asr
  - parakeet
  - tdt
  - fastconformer
---

# Haas-ja-v1.5-mlx

[English](#english)

**Appleシリコン搭載のMacで、日本語音声をオフラインで文字に起こせます。** 元のbf16重みを保持したMLX版です。モデル一式は **1,232.12 MB**。asr-ja-bench v1.1のFLEURSで文字誤り率（CER）は **3.32%** で、[v1.0のMLX版](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx)の3.65%から下がりました。

合同会社馬車馬テクノロジーズがThird Intelligenceの[Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5)を変換した非公式版です。軸の並べ替えと、話者を指定しない推論では読まない値（`num_batches_tracked` と話者ネットワーク）の除去だけを行い、重みは再量子化していません。

## 使い方

Appleシリコン搭載のMacで、Python 3.12とGitを用意します。`audio.wav` を手元の音声ファイルに置き換えてください。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub "haas-ja-local[mlx] @ git+https://github.com/basyauma-tech/haas-ja-local.git"
hf download basyauma-tech/Haas-ja-v1.5-mlx --local-dir Haas-ja-v1.5-mlx
haas-ja-local transcribe Haas-ja-v1.5-mlx "audio.wav"
```

トークンごとの時刻を出力するには、文字起こしコマンドの末尾に `--json --timestamps` を追加します。

### 出力スタイル

Haas-ja-v1.5は書き起こしのスタイルを2つから選べます。既定の `verbatim` は言いよどみや言い直しを含めて発話どおりに書き、`intended` はそれらを除いて書きます。`--mode` で指定します。

```bash
haas-ja-local transcribe Haas-ja-v1.5-mlx "audio.wav" --mode intended
```

### Pythonから使う

```python
from haas_ja_local import load_audio, load_model, transcribe

backend, tokenizer = load_model("Haas-ja-v1.5-mlx")
audio = load_audio("audio.wav")
print(transcribe(backend, tokenizer, audio).text)
print(transcribe(backend, tokenizer, audio, mode="intended").text)
```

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
| MLX bf16 | FLEURS | 1,083 / 32,668 | 3.32% | 2.67% | 2.25% | 3.65% |
| MLX bf16 | JVNV | 2,020 / 48,475 | 4.17% | 2.95% | 2.20% | 4.51% |

flexは表記の違いを一部許容し、kanaは読み仮名で比較します。JVNVはFFmpeg 9.0.2で16 kHzに変換したため、ベンチマーク指定の7.1による変換と波形にわずかな差が生じる可能性があります。元モデルの公表値はasr-ja-bench v2.0によるもので、この表とは直接比べられません。

元モデルの公式実装（Haas-ASR、NeMo、CPU・float32）と、FLEURS・JVNVの先頭各200件を両方の出力スタイルで比べました。書き起こしが一致したのは、PyTorchのfloat32参照実装が800件中800件、このMLX版が800件中791件です。FLEURS全650件では、MLX版は637件でPyTorch参照実装とトークン列・認識結果が一致しました。

`intended` で同じ参照文と比べた結果は次のとおりです。

| 形式 | データ | `verbatim` | `intended` |
| --- | --- | ---: | ---: |
| MLX bf16 | FLEURS | 3.32% | 3.28% |
| MLX bf16 | JVNV | 4.17% | 4.35% |

## 速度とメモリ

Apple M5 Max（128 GB）、macOS 27.2、Python 3.12.15での測定です。FLEURSの先頭3件でウォームアップし、残り647件の音声8,473.62秒を順に処理しました。合計RTFxは音声の総秒数を認識処理の総秒数で割った値です。モデルと音声の読み込み時間は含みません。

| 形式 | 実行条件 | 合計RTFx | RTFx中央値 | ピークRSS |
| --- | --- | ---: | ---: | ---: |
| MLX bf16 | Metal | 244.9 | 244.6 | 1.58 GB |
| MLX 8bit | Metal | 221.4 | 217.2 | 1.08 GB |

MLX 0.32.4で、キャッシュ上限を1 GiBにそろえた比較です。8bit版は必要なメモリが少なく、このMacではbf16版のほうが高速でした。

[測定条件と再現手順](https://github.com/basyauma-tech/haas-ja-local/blob/main/docs/verification/2026-12-18-haas-ja-v1.5.md) · [推論コード](https://github.com/basyauma-tech/haas-ja-local)

## 配布ファイル

ファイルごとのバイト数とSHA-256は、比較表の評価タグから確認できます。JSONには評価時の設定と集計値を収録し、音声や書き起こしは含めていません。

| ファイル | バイト数 | SHA-256 |
| --- | ---: | --- |
| `model.safetensors` | 1,231,828,672 | `5cdf547df8425e503a07e1e2427078d4dd92a6b2c57b3632a256c65141c7fa77` |
| `config.json` | 707 | `d678c663057d908eb58ee4633118b432cbbeef26f35baf78d76a3c6e479307c5` |
| `tokenizer.model` | 279,608 | `52c26a73ac9dcb40088efdbc1861739b7c2af2b2f20eb5ef365f6c8704c020bf` |
| `LICENSE` | 11,358 | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| `NOTICE` | 753 | `cafdef0733b9e151233634573a3c1f5dd5f1b6ee47a973c9fe1de83323043407` |

## 制限事項

音声は16 kHzのモノラルに変換します。30秒を超える録音は静かな位置で分割するため、文の途中で切れると精度が下がることがあります。発話の重なりや雑音、固有名詞に注意してください。

FLEURSの150発話を使ったMLX bf16の比較では、発話ごとのstrict CERが3.52%、33.8分に連結して自動分割した場合は4.91%でした。

この実装はファイルを1件ずつ処理します。時刻はトークン単位で、80ミリ秒刻みです。Haas-ja-v1.5の機能のうち、対応しているのはオフライン認識と2つの出力スタイルです。話者を指定するフォーカスモード、ストリーミング認識、カスタム語彙には対応していません。これらは元モデルの公式実装で使えます。

## ライセンスと帰属

元モデルの著作権はThird Intelligence, Inc.に帰属します。本モデルは同社の提携・承認・後援を受けていない非公式の派生版です。

重みと推論コードは[Apache License 2.0](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx/blob/main/LICENSE)で提供します。帰属表示は[NOTICE](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx/blob/main/NOTICE)をご覧ください。

参考にした実装は[NVIDIA NeMo](https://github.com/NVIDIA/NeMo), [Haas-ASR](https://github.com/third-intelligence/Haas-ASR), [haas-mlx](https://github.com/matsuurajun/haas-mlx), [Sanami/haas-ja-onnx](https://huggingface.co/Sanami/haas-ja-onnx)（Apache-2.0）と[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)（MIT）です。評価音声のライセンスはFLEURSがCC BY 4.0、JVNVがCC BY-SA 4.0です。

---

## English

**Transcribe Japanese speech offline on a Mac with Apple silicon.** This MLX conversion preserves the original bf16 weights. It takes **1,232.12 MB** on disk and achieved a character error rate (CER) of **3.32%** on the FLEURS subset of asr-ja-bench v1.1, down from 3.65% for [our MLX conversion of v1.0](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx).

Basyauma Technologies LLC produced this unofficial conversion of [Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) by Third Intelligence. We reordered tensor axes and removed values that inference without a speaker condition does not read: `num_batches_tracked` and the speaker network. The weights retain their original precision.

### Quick start

Use Python 3.12 and Git on a Mac with Apple silicon. Replace `audio.wav` with the path to your recording.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub "haas-ja-local[mlx] @ git+https://github.com/basyauma-tech/haas-ja-local.git"
hf download basyauma-tech/Haas-ja-v1.5-mlx --local-dir Haas-ja-v1.5-mlx
haas-ja-local transcribe Haas-ja-v1.5-mlx "audio.wav"
```

Append `--json --timestamps` to the transcription command for token timestamps.

#### Output style

Haas-ja-v1.5 writes in one of two styles. `verbatim`, the default, keeps what was said, fillers and restarts included. `intended` leaves them out. Choose the style with `--mode`.

```bash
haas-ja-local transcribe Haas-ja-v1.5-mlx "audio.wav" --mode intended
```

#### Python API

```python
from haas_ja_local import load_audio, load_model, transcribe

backend, tokenizer = load_model("Haas-ja-v1.5-mlx")
audio = load_audio("audio.wav")
print(transcribe(backend, tokenizer, audio).text)
print(transcribe(backend, tokenizer, audio, mode="intended").text)
```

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
| MLX bf16 | FLEURS | 1,083 / 32,668 | 3.32% | 2.67% | 2.25% | 3.65% |
| MLX bf16 | JVNV | 2,020 / 48,475 | 4.17% | 2.95% | 2.20% | 4.51% |

Flex allows some spelling variations. Kana compares phonetic readings. We resampled JVNV to 16 kHz with FFmpeg 9.0.2, which may yield small waveform differences from the benchmark’s specified FFmpeg 7.1. The source model’s published scores use asr-ja-bench v2.0, so they are not directly comparable with this table.

We compared transcripts with the source model’s official implementation (Haas-ASR on NeMo, CPU, float32) on the first 200 FLEURS and 200 JVNV utterances in both output styles. Our PyTorch float32 reference matched on 800 of 800 transcripts and this MLX model on 791 of 800. On all 650 FLEURS utterances, MLX matched our PyTorch reference in both token IDs and text on 637.

With `intended`, scored against the same references:

| Format | Subset | `verbatim` | `intended` |
| --- | --- | ---: | ---: |
| MLX bf16 | FLEURS | 3.32% | 3.28% |
| MLX bf16 | JVNV | 4.17% | 4.35% |

### Speed and memory

We measured single-utterance inference on an Apple M5 Max with 128 GB of memory, macOS 27.2 and Python 3.12.15. After 3 warm-ups, we timed the remaining 647 FLEURS utterances (8,473.62 seconds). Aggregate RTFx divides audio duration by recognition time, excluding model and file loading.

| Format | Execution | Aggregate RTFx | Median RTFx | Peak RSS |
| --- | --- | ---: | ---: | ---: |
| MLX bf16 | Metal | 244.9 | 244.6 | 1.58 GB |
| MLX 8bit | Metal | 221.4 | 217.2 | 1.08 GB |

Both runs used MLX 0.32.4 with a 1 GiB cache limit. The 8-bit model used less memory, while bf16 transcribed faster on this Mac.

[Benchmark and reproduction notes (Japanese)](https://github.com/basyauma-tech/haas-ja-local/blob/main/docs/verification/2026-12-18-haas-ja-v1.5.md) · [Inference code](https://github.com/basyauma-tech/haas-ja-local)

### Files

The evaluation tags above link to per-file byte counts and SHA-256 checksums, benchmark settings and aggregate results. Audio and transcripts are excluded.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `model.safetensors` | 1,231,828,672 | `5cdf547df8425e503a07e1e2427078d4dd92a6b2c57b3632a256c65141c7fa77` |
| `config.json` | 707 | `d678c663057d908eb58ee4633118b432cbbeef26f35baf78d76a3c6e479307c5` |
| `tokenizer.model` | 279,608 | `52c26a73ac9dcb40088efdbc1861739b7c2af2b2f20eb5ef365f6c8704c020bf` |
| `LICENSE` | 11,358 | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| `NOTICE` | 753 | `cafdef0733b9e151233634573a3c1f5dd5f1b6ee47a973c9fe1de83323043407` |

### Limitations

Audio is converted to 16 kHz mono. Recordings longer than 30 seconds are split near quiet points. A cut in the middle of speech can reduce accuracy. Check overlapping speech, noise and proper names carefully.

With MLX bf16 on 150 FLEURS utterances, strict CER was 3.52% when transcribed one at a time and 4.91% when joined into one 33.8-minute recording and split automatically.

This implementation processes one file at a time. Timestamps refer to tokens at 80 ms intervals. Of the functions of Haas-ja-v1.5, it supports offline transcription in both output styles. Focus mode (following one enrolled speaker), streaming recognition and custom vocabulary are unsupported; the source model’s official implementation provides them.

### License and attribution

Third Intelligence, Inc. holds the copyright to the source model. This unofficial derivative is independent of Third Intelligence, Inc., which does not endorse or sponsor it.

The weights and inference code are available under [Apache License 2.0](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx/blob/main/LICENSE). See [NOTICE](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx/blob/main/NOTICE) for attribution.

We consulted [NVIDIA NeMo](https://github.com/NVIDIA/NeMo), [Haas-ASR](https://github.com/third-intelligence/Haas-ASR), [haas-mlx](https://github.com/matsuurajun/haas-mlx), [Sanami/haas-ja-onnx](https://huggingface.co/Sanami/haas-ja-onnx) (Apache-2.0) and [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (MIT). FLEURS is licensed under CC BY 4.0 and JVNV under CC BY-SA 4.0.
