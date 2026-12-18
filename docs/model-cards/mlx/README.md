---
license: apache-2.0
language:
  - ja
library_name: mlx
pipeline_tag: automatic-speech-recognition
base_model: third-intelligence/Haas-ja-v1.0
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

# Haas-ja-v1.0-mlx

[English](#english)

**Appleシリコン搭載のMacで、日本語音声をオフラインで文字に起こせます。** 元のbf16重みを保持したMLX版です。モデル一式は **1,232.12 MB**。asr-ja-bench v1.1のFLEURSで文字誤り率（CER）は **3.65%** でした。

合同会社馬車馬テクノロジーズがThird Intelligenceの[Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0)を変換した非公式版です。軸の並べ替えと推論に不要な `num_batches_tracked` の除去だけを行い、重みは再量子化していません。

## 使い方

Appleシリコン搭載のMacで、Python 3.12とGitを用意します。`audio.wav` を手元の音声ファイルに置き換えてください。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub "haas-ja-local[mlx] @ git+https://github.com/basyauma-tech/haas-ja-local.git"
hf download basyauma-tech/Haas-ja-v1.0-mlx --local-dir Haas-ja-v1.0-mlx
haas-ja-local transcribe Haas-ja-v1.0-mlx "audio.wav"
```

トークンごとの時刻を出力するには、文字起こしコマンドの末尾に `--json --timestamps` を追加します。

### Pythonから使う

```python
from haas_ja_local import load_audio, load_model, transcribe

backend, tokenizer = load_model("Haas-ja-v1.0-mlx")
print(transcribe(backend, tokenizer, load_audio("audio.wav")).text)
```

## モデルの比較

評価タグを開くと、各形式のファイルサイズ、SHA-256、誤りの内訳、速度の測定結果をJSONで確認できます。CERは低いほど高精度です。

| 形式 | 評価タグ（JSON） | 保存容量 | FLEURS CER | JVNV CER |
| --- | --- | ---: | ---: | ---: |
| [MLX bf16](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx) | [mlx-bf16](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx/blob/main/evaluation/mlx-bf16.json) | 1,232.12 MB | 3.6550% | 4.5137% |
| [MLX 8bit](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx-8bit) | [mlx-8bit](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx-8bit/blob/main/evaluation/mlx-8bit.json) | 728.17 MB | 3.6825% | 4.4889% |
| [ONNX fp32](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-onnx) | [onnx-fp32](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-onnx/blob/main/evaluation/onnx-fp32.json) | 2,464.30 MB | 3.6886% | 4.5199% |
| [ONNX int8](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-onnx) | [onnx-int8](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-onnx/blob/main/evaluation/onnx-int8.json) | 620.58 MB | 4.0529% | 4.4332% |

![日本語音声認識4形式のFLEURS・JVNVの文字誤り率と保存容量](assets/comparison-ja.png)

1 MBは100万バイトです。容量には各形式のモデルファイル、設定、辞書、ライセンスと帰属表示を含みます。ONNXは共通の前処理ファイルと選んだ形式のチェックサムも含みます。

容量をさらに抑えた [Haas-ja-v1.0-lite](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite) も公開しています。Liteの評価にはGoogle FLEURSの配布WAVとビーム幅6を使用しており、この表とは音声形式と復号条件が異なります。

## 認識精度

[asr-ja-bench v1.1](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)のFLEURS（日本語650発話）とJVNV（1,375発話）を使いました。各発話をバッチ1で貪欲復号し、jacer 1.2.0で採点しました。strict CERは正規化後の置換・削除・挿入の総数を参照文字数の合計で割った値です。

| 形式 | データ | 誤り数 / 参照文字数 | strict | flex | kana |
| --- | --- | ---: | ---: | ---: | ---: |
| MLX bf16 | FLEURS | 1,194 / 32,668 | 3.65% | 2.98% | 2.33% |
| MLX bf16 | JVNV | 2,188 / 48,475 | 4.51% | 3.06% | 2.25% |

flexは表記の違いを一部許容し、kanaは読み仮名で比較します。JVNVはFFmpeg 9.0.2で16 kHzに変換したため、ベンチマーク指定の7.1による変換と波形にわずかな差が生じる可能性があります。

MLX版はFLEURS全650件のうち632件でPyTorchのfloat32参照実装とトークン列と認識結果が一致しました。異なる18件のうち12件は句読点の違いでした。

## 速度とメモリ

Apple M5 Max（128 GB）、macOS 27.2、Python 3.12.15での測定です。FLEURSの先頭3件でウォームアップし、残り647件の音声8,473.62秒を順に処理しました。合計RTFxは音声の総秒数を認識処理の総秒数で割った値です。モデルと音声の読み込み時間は含みません。

| 形式 | 実行条件 | 合計RTFx | RTFx中央値 | ピークRSS |
| --- | --- | ---: | ---: | ---: |
| MLX bf16 | Metal | 263.4 | 260.1 | 1.57 GB |
| MLX 8bit | Metal | 226.6 | 223.3 | 1.09 GB |

MLX 0.32.4で、キャッシュ上限を1 GiBにそろえた比較です。8bit版は必要なメモリが少なく、このMacではbf16版のほうが高速でした。

[測定条件と再現手順](https://github.com/basyauma-tech/haas-ja-local/blob/main/docs/verification/2026-11-08-mac-mlx-quant.md) · [bf16版の詳細](https://github.com/basyauma-tech/haas-ja-local/blob/main/docs/verification/2026-11-08-mac-mlx.md) · [数値検証](https://github.com/basyauma-tech/haas-ja-local/blob/main/docs/verification/2026-11-08-mac-numerics.md) · [推論コード](https://github.com/basyauma-tech/haas-ja-local)

## 配布ファイル

ファイルごとのバイト数とSHA-256は、比較表の評価タグから確認できます。JSONには評価時の設定と集計値を収録し、音声や書き起こしは含めていません。

| ファイル | バイト数 | SHA-256 |
| --- | ---: | --- |
| `config.json` | 640 | `907721ac7efa8454a35ae492314e6de5fa8e9722d42b783963ae293d8f41f11b` |
| `tokenizer.model` | 279,711 | `9bd7bcdff62e43200001cd4c258d22e475b7b3b1e0f64f8be8e6e046f402f38c` |
| `LICENSE` | 11,358 | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| `NOTICE` | 753 | `819fdc2a344ca16f714d1cdcec03a583e1e9c017ac7da710b505b4373b58393f` |
| `model.safetensors` | 1,231,827,296 | `96600ed4ca8a4d9d45e6ed6bfd276ab9109da3f1c9e20e2bb0870e6f894fe5e4` |

## 制限事項

音声は16 kHzのモノラルに変換します。30秒を超える録音は静かな位置で分割するため、文の途中で切れると精度が下がることがあります。発話の重なりや雑音、固有名詞に注意してください。フィラーが省略されたり、無音でも短い語が出力されたりすることがあります。

FLEURSの150発話を使ったMLX bf16の比較では、発話ごとのstrict CERが4.10%、33.8分に連結して自動分割した場合は6.44%でした。

この実装はファイルを1件ずつ処理します。時刻はトークン単位で、80ミリ秒刻みです。話者の識別、ストリーミング認識、カスタム語彙には対応していません。

## ライセンスと帰属

元モデルの著作権はThird Intelligence, Inc.に帰属します。本モデルは同社の提携・承認・後援を受けていない非公式の派生版です。

重みと推論コードは[Apache License 2.0](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx/blob/main/LICENSE)で提供します。帰属表示は[NOTICE](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx/blob/main/NOTICE)をご覧ください。

参考にした実装は[NVIDIA NeMo](https://github.com/NVIDIA/NeMo), [Haas-ASR](https://github.com/third-intelligence/Haas-ASR), [haas-mlx](https://github.com/matsuurajun/haas-mlx), [Sanami/haas-ja-onnx](https://huggingface.co/Sanami/haas-ja-onnx)（Apache-2.0）と[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)（MIT）です。Sanami版は数値の比較にのみ使用しています。評価音声のライセンスはFLEURSがCC BY 4.0、JVNVがCC BY-SA 4.0です。

---

## English

**Transcribe Japanese speech offline on a Mac with Apple silicon.** This MLX conversion preserves the original bf16 weights. It takes **1,232.12 MB** on disk and achieved a character error rate (CER) of **3.65%** on the FLEURS subset of asr-ja-bench v1.1.

Basyauma Technologies LLC produced this unofficial conversion of [Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0) by Third Intelligence. We reordered tensor axes and removed unused `num_batches_tracked` values. The weights retain their original precision.

### Quick start

Use Python 3.12 and Git on a Mac with Apple silicon. Replace `audio.wav` with the path to your recording.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub "haas-ja-local[mlx] @ git+https://github.com/basyauma-tech/haas-ja-local.git"
hf download basyauma-tech/Haas-ja-v1.0-mlx --local-dir Haas-ja-v1.0-mlx
haas-ja-local transcribe Haas-ja-v1.0-mlx "audio.wav"
```

Append `--json --timestamps` to the transcription command for token timestamps.

#### Python API

```python
from haas_ja_local import load_audio, load_model, transcribe

backend, tokenizer = load_model("Haas-ja-v1.0-mlx")
print(transcribe(backend, tokenizer, load_audio("audio.wav")).text)
```

### Compare formats

Each evaluation tag links to a JSON file with file sizes, SHA-256 checksums, error counts and timing results. Lower CER is better.

| Format | Evaluation tag (JSON) | Size on disk | FLEURS CER | JVNV CER |
| --- | --- | ---: | ---: | ---: |
| [MLX bf16](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx) | [mlx-bf16](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx/blob/main/evaluation/mlx-bf16.json) | 1,232.12 MB | 3.6550% | 4.5137% |
| [MLX 8bit](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx-8bit) | [mlx-8bit](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx-8bit/blob/main/evaluation/mlx-8bit.json) | 728.17 MB | 3.6825% | 4.4889% |
| [ONNX fp32](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-onnx) | [onnx-fp32](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-onnx/blob/main/evaluation/onnx-fp32.json) | 2,464.30 MB | 3.6886% | 4.5199% |
| [ONNX int8](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-onnx) | [onnx-int8](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-onnx/blob/main/evaluation/onnx-int8.json) | 620.58 MB | 4.0529% | 4.4332% |

![FLEURS and JVNV character error rates and storage for four Japanese ASR formats](assets/comparison-en.png)

Sizes use decimal MB and include the selected weights, configuration, tokenizer, license and attribution. ONNX sizes also include shared preprocessing data and the selected variant’s checksum file.

[Haas-ja-v1.0-lite](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite) offers smaller downloads. Its benchmark uses the original Google FLEURS WAV files and a beam width of six. The audio format and decoding settings differ from this comparison.

### Recognition accuracy

We used the Japanese FLEURS (650 utterances) and JVNV (1,375 utterances) subsets of [asr-ja-bench v1.1](https://huggingface.co/datasets/third-intelligence/asr-ja-bench). We decoded one utterance at a time with greedy TDT decoding and scored the results with jacer 1.2.0. Strict CER divides total substitutions, deletions and insertions by the total reference character count after normalization.

| Format | Subset | Errors / characters | Strict | Flex | Kana |
| --- | --- | ---: | ---: | ---: | ---: |
| MLX bf16 | FLEURS | 1,194 / 32,668 | 3.65% | 2.98% | 2.33% |
| MLX bf16 | JVNV | 2,188 / 48,475 | 4.51% | 3.06% | 2.25% |

Flex allows some spelling variations. Kana compares phonetic readings. We resampled JVNV to 16 kHz with FFmpeg 9.0.2, which may yield small waveform differences from the benchmark’s specified FFmpeg 7.1.

On FLEURS, MLX matched the PyTorch float32 reference in both token IDs and text on 632 of 650 utterances. In 12 of the 18 remaining cases, only punctuation differed.

### Speed and memory

We measured single-utterance inference on an Apple M5 Max with 128 GB of memory, macOS 27.2 and Python 3.12.15. After three warm-ups, we timed the remaining 647 FLEURS utterances (8,473.62 seconds). Aggregate RTFx divides audio duration by recognition time, excluding model and file loading.

| Format | Execution | Aggregate RTFx | Median RTFx | Peak RSS |
| --- | --- | ---: | ---: | ---: |
| MLX bf16 | Metal | 263.4 | 260.1 | 1.57 GB |
| MLX 8bit | Metal | 226.6 | 223.3 | 1.09 GB |

Both runs used MLX 0.32.4 with a 1 GiB cache limit. The 8-bit model used less memory, while bf16 transcribed faster on this Mac.

[Benchmark and reproduction notes (Japanese)](https://github.com/basyauma-tech/haas-ja-local/blob/main/docs/verification/2026-11-08-mac-mlx-quant.md) · [bf16 checks (Japanese)](https://github.com/basyauma-tech/haas-ja-local/blob/main/docs/verification/2026-11-08-mac-mlx.md) · [Numerical checks (Japanese)](https://github.com/basyauma-tech/haas-ja-local/blob/main/docs/verification/2026-11-08-mac-numerics.md) · [Inference code](https://github.com/basyauma-tech/haas-ja-local)

### Files

The evaluation tags above link to per-file byte counts and SHA-256 checksums, benchmark settings and aggregate results. Audio and transcripts are excluded.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `config.json` | 640 | `907721ac7efa8454a35ae492314e6de5fa8e9722d42b783963ae293d8f41f11b` |
| `tokenizer.model` | 279,711 | `9bd7bcdff62e43200001cd4c258d22e475b7b3b1e0f64f8be8e6e046f402f38c` |
| `LICENSE` | 11,358 | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| `NOTICE` | 753 | `819fdc2a344ca16f714d1cdcec03a583e1e9c017ac7da710b505b4373b58393f` |
| `model.safetensors` | 1,231,827,296 | `96600ed4ca8a4d9d45e6ed6bfd276ab9109da3f1c9e20e2bb0870e6f894fe5e4` |

### Limitations

Audio is converted to 16 kHz mono. Recordings longer than 30 seconds are split near quiet points. A cut in the middle of speech can reduce accuracy. Check overlapping speech, noise and proper names carefully. The model can omit fillers or output short words during silence.

For 150 FLEURS utterances, MLX bf16 scored 4.10% strict CER when processed individually and 6.44% after joining the audio into a 33.8-minute recording and splitting it automatically.

This implementation processes one file at a time. Timestamps refer to tokens at 80 ms intervals. Speaker identification, streaming recognition and custom vocabulary are unsupported.

### License and attribution

Third Intelligence, Inc. holds the copyright to the source model. This unofficial derivative is independent of Third Intelligence, Inc., which does not endorse or sponsor it.

The weights and inference code are available under [Apache License 2.0](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx/blob/main/LICENSE). See [NOTICE](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx/blob/main/NOTICE) for attribution.

We consulted [NVIDIA NeMo](https://github.com/NVIDIA/NeMo), [Haas-ASR](https://github.com/third-intelligence/Haas-ASR), [haas-mlx](https://github.com/matsuurajun/haas-mlx), [Sanami/haas-ja-onnx](https://huggingface.co/Sanami/haas-ja-onnx) (Apache-2.0) and [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (MIT). We used the Sanami export for numerical comparison only. FLEURS is licensed under CC BY 4.0 and JVNV under CC BY-SA 4.0.
