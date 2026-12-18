---
license: apache-2.0
language:
  - ja
library_name: onnx
pipeline_tag: automatic-speech-recognition
base_model: third-intelligence/Haas-ja-v1.0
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

# Haas-ja-v1.0-onnx

[English](#english)

**ONNX Runtimeを使い、CPUで日本語音声をオフラインで文字に起こせます。** fp32版は **2,464.30 MB**、int8版は **620.58 MB**。asr-ja-bench v1.1のFLEURSで文字誤り率（CER）はそれぞれ **3.69%** と **4.05%** でした。

合同会社馬車馬テクノロジーズがThird Intelligenceの[Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0)を変換した非公式版です。fp32版は元のbf16重みをfloat32に変換しました。int8版はエンコーダーとデコーダーにONNX Runtimeの動的量子化を適用しました。

## 使い方

Linux・macOSなどのONNX Runtime対応CPU環境で、Python 3.12とGitを用意します。`audio.wav` を手元の音声ファイルに置き換えてください。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub "haas-ja-local[onnx] @ git+https://github.com/basyauma-tech/haas-ja-local.git"
hf download basyauma-tech/Haas-ja-v1.0-onnx --exclude 'int8/*' --local-dir Haas-ja-v1.0-onnx-fp32
haas-ja-local transcribe Haas-ja-v1.0-onnx-fp32 "audio.wav" --variant fp32
```

上の例はfp32版だけを取得します。int8版を使う場合は、最後の2行を次に置き換えます。

```bash
hf download basyauma-tech/Haas-ja-v1.0-onnx --exclude 'fp32/*' --local-dir Haas-ja-v1.0-onnx-int8
haas-ja-local transcribe Haas-ja-v1.0-onnx-int8 "audio.wav" --variant int8
```

トークンごとの時刻を出力するには、文字起こしコマンドの末尾に `--json --timestamps` を追加します。

### Pythonから使う

```python
from haas_ja_local import load_audio, load_model, transcribe

backend, tokenizer = load_model("Haas-ja-v1.0-onnx-fp32")
print(transcribe(backend, tokenizer, load_audio("audio.wav")).text)
```

int8版を取得した場合は、`load_model` に `"Haas-ja-v1.0-onnx-int8"` を渡します。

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
| ONNX fp32 | FLEURS | 1,205 / 32,668 | 3.69% | 3.02% | 2.38% |
| ONNX fp32 | JVNV | 2,191 / 48,475 | 4.52% | 3.06% | 2.25% |
| ONNX int8 | FLEURS | 1,324 / 32,668 | 4.05% | 3.35% | 2.50% |
| ONNX int8 | JVNV | 2,149 / 48,475 | 4.43% | 3.16% | 2.33% |

flexは表記の違いを一部許容し、kanaは読み仮名で比較します。JVNVはFFmpeg 9.0.2で16 kHzに変換したため、ベンチマーク指定の7.1による変換と波形にわずかな差が生じる可能性があります。

精度はCPUの8スレッドで測定しました。fp32の認識結果はFLEURS全650件でPyTorchのfloat32参照実装と一致しました。int8はFLEURSで元モデルの公表範囲（3.65〜3.67%）を約0.38ポイント上回り、許容幅の0.3ポイントを超えました。

## 速度とメモリ

Apple M5 Max（128 GB）、macOS 27.2、Python 3.12.15での測定です。FLEURSの先頭3件でウォームアップし、残り647件の音声8,473.62秒を順に処理しました。合計RTFxは音声の総秒数を認識処理の総秒数で割った値です。モデルと音声の読み込み時間は含みません。

| 形式 | 実行条件 | 合計RTFx | RTFx中央値 | ピークRSS |
| --- | --- | ---: | ---: | ---: |
| ONNX fp32 | 4スレッド | 72.7 | 72.4 | 3.24 GB |
| ONNX fp32 | 12スレッド | 66.4 | 66.7 | 3.24 GB |
| ONNX int8 | 4スレッド | 69.8 | 70.0 | 1.41 GB |
| ONNX int8 | 12スレッド | 84.3 | 84.3 | 1.40 GB |

ONNX Runtime 1.31.1のCPU実行です。fp32とint8で速度が出るスレッド数が異なり、int8の結果はCPUの命令セットによって変わる場合があります。

[測定条件と再現手順](https://github.com/basyauma-tech/haas-ja-local/blob/main/docs/verification/2026-11-08-mac-onnx.md) · [数値検証](https://github.com/basyauma-tech/haas-ja-local/blob/main/docs/verification/2026-11-08-mac-numerics.md) · [推論コード](https://github.com/basyauma-tech/haas-ja-local)

## 配布ファイル

ファイルごとのバイト数とSHA-256は、比較表の評価タグから確認できます。JSONには評価時の設定と集計値を収録し、音声や書き起こしは含めていません。

| ファイル | バイト数 | SHA-256 |
| --- | ---: | --- |
| `config.json` | 640 | `907721ac7efa8454a35ae492314e6de5fa8e9722d42b783963ae293d8f41f11b` |
| `tokenizer.model` | 279,711 | `9bd7bcdff62e43200001cd4c258d22e475b7b3b1e0f64f8be8e6e046f402f38c` |
| `LICENSE` | 11,358 | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| `NOTICE` | 753 | `819fdc2a344ca16f714d1cdcec03a583e1e9c017ac7da710b505b4373b58393f` |
| `preprocessor.npz` | 133,686 | `5bfc888f7d8abf1c3df123b47f179b71b69deedd790c1b69349d9bd680c616de` |
| `fp32/encoder.onnx` | 740,878 | `a93c1ac09be3a82cfd7d357affe4c84c2f4746a9f831f1ad04374fb744107adb` |
| `fp32/encoder.onnx.data` | 2,435,420,160 | `88689ebfe6a760d373598298b56716ca74ffee7f21e23d6a47a28a2557ad20f1` |
| `fp32/decoder_joint.onnx` | 27,712,720 | `9e1e99ec8d4a0ea43b19f8572b3fd02beae2dfb7f671e2ff975dd0d7428d626a` |
| `fp32/SHA256SUMS` | 248 | `cd5abcda0f5bac9913973836288c9ec546175e850fb3641594f3aa33e62902f3` |
| `int8/encoder.onnx` | 3,198,708 | `f36c5a24e5a43c58321244b9b396f15f00277a48e93574a2bb79308c17cd3234` |
| `int8/encoder.onnx.data` | 609,822,464 | `03db20b51fd813f6b694309520621f66ea331dc7769f7679d936237a0abdb27a` |
| `int8/decoder_joint.onnx` | 7,137,058 | `ba4726a5a72f2673407435750f893d40c8cda04a34ac0a4a71c389802cf62c73` |
| `int8/SHA256SUMS` | 248 | `d3a6cab686d4c13f7bb3e7090a1425ead0a8f8158744308c5fe3ceeba5df03b6` |

### 入出力仕様

opset 17。Bはバッチ、Tは入力フレーム数、T'はエンコード後のフレーム数。

| ネットワーク | 入出力 | 名前・形状・型 |
|---|---|---|
| エンコーダ | 入力 | `audio_signal [B,128,T] float32`、`length [B] int64` |
| エンコーダ | 出力 | `outputs [B,1024,T'] float32`、`encoded_lengths [B] int64` |
| デコーダ＋結合 | 入力 | `encoder_outputs [B,1024,1] float32`、`targets [B,1] int32`、`target_length [B] int32`、`input_states_1/2 [2,B,20480] float32` |
| デコーダ＋結合 | 出力 | `outputs [B,1,1,3078] float32`（語彙3072＋blank＋duration 5）、`prednet_lengths [B] int32`、`output_states_1/2 [2,B,20480] float32` |

`input_states_1`はKDAの再帰状態5×64×64。`input_states_2`はq/k/vのshort convバッファ3×320×4を先頭に置き、残りは0。

## 制限事項

音声は16 kHzのモノラルに変換します。30秒を超える録音は静かな位置で分割するため、文の途中で切れると精度が下がることがあります。発話の重なりや雑音、固有名詞に注意してください。フィラーが省略されたり、無音でも短い語が出力されたりすることがあります。

FLEURSの150発話を使ったONNX fp32の比較では、発話ごとのstrict CERが4.10%、33.8分に連結して自動分割した場合は6.39%でした。

この実装はファイルを1件ずつ処理します。時刻はトークン単位で、80ミリ秒刻みです。話者の識別、ストリーミング認識、カスタム語彙には対応していません。

## ライセンスと帰属

元モデルの著作権はThird Intelligence, Inc.に帰属します。本モデルは同社の提携・承認・後援を受けていない非公式の派生版です。

重みと推論コードは[Apache License 2.0](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-onnx/blob/main/LICENSE)で提供します。帰属表示は[NOTICE](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-onnx/blob/main/NOTICE)をご覧ください。

参考にした実装は[NVIDIA NeMo](https://github.com/NVIDIA/NeMo), [Haas-ASR](https://github.com/third-intelligence/Haas-ASR), [haas-mlx](https://github.com/matsuurajun/haas-mlx), [Sanami/haas-ja-onnx](https://huggingface.co/Sanami/haas-ja-onnx)（Apache-2.0）と[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)（MIT）です。Sanami版は数値の比較にのみ使用しています。評価音声のライセンスはFLEURSがCC BY 4.0、JVNVがCC BY-SA 4.0です。

---

## English

**Transcribe Japanese speech offline on a CPU with ONNX Runtime.** The fp32 model takes **2,464.30 MB** and the int8 model takes **620.58 MB**. On the FLEURS subset of asr-ja-bench v1.1, their character error rates (CER) were **3.69%** and **4.05%**, respectively.

Basyauma Technologies LLC produced this unofficial conversion of [Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0) by Third Intelligence. The fp32 export casts the original bf16 weights to float32. The int8 export uses ONNX Runtime dynamic quantization in both the encoder and decoder.

### Quick start

Use Python 3.12 and Git on a Linux or macOS CPU environment that supports ONNX Runtime. Replace `audio.wav` with the path to your recording.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub "haas-ja-local[onnx] @ git+https://github.com/basyauma-tech/haas-ja-local.git"
hf download basyauma-tech/Haas-ja-v1.0-onnx --exclude 'int8/*' --local-dir Haas-ja-v1.0-onnx-fp32
haas-ja-local transcribe Haas-ja-v1.0-onnx-fp32 "audio.wav" --variant fp32
```

The example downloads only fp32. To use int8, replace the last two commands with the following.

```bash
hf download basyauma-tech/Haas-ja-v1.0-onnx --exclude 'fp32/*' --local-dir Haas-ja-v1.0-onnx-int8
haas-ja-local transcribe Haas-ja-v1.0-onnx-int8 "audio.wav" --variant int8
```

Append `--json --timestamps` to the transcription command for token timestamps.

#### Python API

```python
from haas_ja_local import load_audio, load_model, transcribe

backend, tokenizer = load_model("Haas-ja-v1.0-onnx-fp32")
print(transcribe(backend, tokenizer, load_audio("audio.wav")).text)
```

For the int8 download, pass `"Haas-ja-v1.0-onnx-int8"` to `load_model`.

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
| ONNX fp32 | FLEURS | 1,205 / 32,668 | 3.69% | 3.02% | 2.38% |
| ONNX fp32 | JVNV | 2,191 / 48,475 | 4.52% | 3.06% | 2.25% |
| ONNX int8 | FLEURS | 1,324 / 32,668 | 4.05% | 3.35% | 2.50% |
| ONNX int8 | JVNV | 2,149 / 48,475 | 4.43% | 3.16% | 2.33% |

Flex allows some spelling variations. Kana compares phonetic readings. We resampled JVNV to 16 kHz with FFmpeg 9.0.2, which may yield small waveform differences from the benchmark’s specified FFmpeg 7.1.

Accuracy was measured with eight CPU threads. The fp32 transcripts matched the PyTorch float32 reference on all 650 FLEURS utterances. On FLEURS, int8 exceeded the upper end of the published range (3.65–3.67%) by 0.38 percentage points, beyond our 0.3-point tolerance.

### Speed and memory

We measured single-utterance inference on an Apple M5 Max with 128 GB of memory, macOS 27.2 and Python 3.12.15. After three warm-ups, we timed the remaining 647 FLEURS utterances (8,473.62 seconds). Aggregate RTFx divides audio duration by recognition time, excluding model and file loading.

| Format | Execution | Aggregate RTFx | Median RTFx | Peak RSS |
| --- | --- | ---: | ---: | ---: |
| ONNX fp32 | 4 threads | 72.7 | 72.4 | 3.24 GB |
| ONNX fp32 | 12 threads | 66.4 | 66.7 | 3.24 GB |
| ONNX int8 | 4 threads | 69.8 | 70.0 | 1.41 GB |
| ONNX int8 | 12 threads | 84.3 | 84.3 | 1.40 GB |

We used the CPU provider in ONNX Runtime 1.31.1. The faster thread count differed by variant. The CPU instruction set can also affect int8 results.

[Benchmark and reproduction notes (Japanese)](https://github.com/basyauma-tech/haas-ja-local/blob/main/docs/verification/2026-11-08-mac-onnx.md) · [Numerical checks (Japanese)](https://github.com/basyauma-tech/haas-ja-local/blob/main/docs/verification/2026-11-08-mac-numerics.md) · [Inference code](https://github.com/basyauma-tech/haas-ja-local)

### Files

The evaluation tags above link to per-file byte counts and SHA-256 checksums, benchmark settings and aggregate results. Audio and transcripts are excluded.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `config.json` | 640 | `907721ac7efa8454a35ae492314e6de5fa8e9722d42b783963ae293d8f41f11b` |
| `tokenizer.model` | 279,711 | `9bd7bcdff62e43200001cd4c258d22e475b7b3b1e0f64f8be8e6e046f402f38c` |
| `LICENSE` | 11,358 | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| `NOTICE` | 753 | `819fdc2a344ca16f714d1cdcec03a583e1e9c017ac7da710b505b4373b58393f` |
| `preprocessor.npz` | 133,686 | `5bfc888f7d8abf1c3df123b47f179b71b69deedd790c1b69349d9bd680c616de` |
| `fp32/encoder.onnx` | 740,878 | `a93c1ac09be3a82cfd7d357affe4c84c2f4746a9f831f1ad04374fb744107adb` |
| `fp32/encoder.onnx.data` | 2,435,420,160 | `88689ebfe6a760d373598298b56716ca74ffee7f21e23d6a47a28a2557ad20f1` |
| `fp32/decoder_joint.onnx` | 27,712,720 | `9e1e99ec8d4a0ea43b19f8572b3fd02beae2dfb7f671e2ff975dd0d7428d626a` |
| `fp32/SHA256SUMS` | 248 | `cd5abcda0f5bac9913973836288c9ec546175e850fb3641594f3aa33e62902f3` |
| `int8/encoder.onnx` | 3,198,708 | `f36c5a24e5a43c58321244b9b396f15f00277a48e93574a2bb79308c17cd3234` |
| `int8/encoder.onnx.data` | 609,822,464 | `03db20b51fd813f6b694309520621f66ea331dc7769f7679d936237a0abdb27a` |
| `int8/decoder_joint.onnx` | 7,137,058 | `ba4726a5a72f2673407435750f893d40c8cda04a34ac0a4a71c389802cf62c73` |
| `int8/SHA256SUMS` | 248 | `d3a6cab686d4c13f7bb3e7090a1425ead0a8f8158744308c5fe3ceeba5df03b6` |

#### Input/output specification

Opset 17. B is batch size, T is input frames, and T' is encoded frames.

| Network | Direction | Names, shapes and types |
|---|---|---|
| Encoder | Input | `audio_signal [B,128,T] float32`, `length [B] int64` |
| Encoder | Output | `outputs [B,1024,T'] float32`, `encoded_lengths [B] int64` |
| Decoder + joint | Input | `encoder_outputs [B,1024,1] float32`, `targets [B,1] int32`, `target_length [B] int32`, `input_states_1/2 [2,B,20480] float32` |
| Decoder + joint | Output | `outputs [B,1,1,3078] float32` (vocabulary 3072 + blank + duration 5), `prednet_lengths [B] int32`, `output_states_1/2 [2,B,20480] float32` |

`input_states_1` holds the KDA recurrent state, 5×64×64. `input_states_2` holds q/k/v short conv buffers, 3×320×4, at the beginning; the remainder is 0.

### Limitations

Audio is converted to 16 kHz mono. Recordings longer than 30 seconds are split near quiet points. A cut in the middle of speech can reduce accuracy. Check overlapping speech, noise and proper names carefully. The model can omit fillers or output short words during silence.

For 150 FLEURS utterances, ONNX fp32 scored 4.10% strict CER when processed individually and 6.39% after joining the audio into a 33.8-minute recording and splitting it automatically.

This implementation processes one file at a time. Timestamps refer to tokens at 80 ms intervals. Speaker identification, streaming recognition and custom vocabulary are unsupported.

### License and attribution

Third Intelligence, Inc. holds the copyright to the source model. This unofficial derivative is independent of Third Intelligence, Inc., which does not endorse or sponsor it.

The weights and inference code are available under [Apache License 2.0](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-onnx/blob/main/LICENSE). See [NOTICE](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-onnx/blob/main/NOTICE) for attribution.

We consulted [NVIDIA NeMo](https://github.com/NVIDIA/NeMo), [Haas-ASR](https://github.com/third-intelligence/Haas-ASR), [haas-mlx](https://github.com/matsuurajun/haas-mlx), [Sanami/haas-ja-onnx](https://huggingface.co/Sanami/haas-ja-onnx) (Apache-2.0) and [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (MIT). We used the Sanami export for numerical comparison only. FLEURS is licensed under CC BY 4.0 and JVNV under CC BY-SA 4.0.
