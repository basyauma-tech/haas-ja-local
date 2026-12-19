# haas-ja-local

[English below](#english)

**非公式の変換・推論パッケージです。** Third Intelligence, Inc.とは提携・承認・後援の関係にありません。

[Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5)と[Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0)をNeMo・CUDA・Tritonなしでローカル実行します。MLX重みは元のbf16の値を保持し、軸の並べ替えと推論に不要な値の除去のみ。

| 形式 | v1.5 | v1.0 |
|---|---|---|
| MLX（Apple Silicon、bf16） | [Haas-ja-v1.5-mlx](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx) | [Haas-ja-v1.0-mlx](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx) |
| MLX（Apple Silicon、線形層8bit量子化） | [Haas-ja-v1.5-mlx-8bit](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx-8bit) | [Haas-ja-v1.0-mlx-8bit](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx-8bit) |
| ONNX（CPU、fp32・int8） | [Haas-ja-v1.5-onnx](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-onnx) | [Haas-ja-v1.0-onnx](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-onnx) |
| lite（MLX、約130 MB） | [Haas-ja-v1.5-lite](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite) | [Haas-ja-v1.0-lite](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite) |

精度・速度・制限: [v1.5のMLXモデルカード](docs/model-cards/v1.5/mlx/README.md)、[v1.0のMLXモデルカード](docs/model-cards/mlx/README.md)。

v1.5で対応しているのはオフライン認識と2つの出力スタイルです。話者を指定するフォーカスモード、ストリーミング認識、カスタム語彙には対応していません。

## 使い方

lite版の実行・再変換・FLEURS評価は[lite版の手順](docs/mobile.md)と[v1.5の再現手順](docs/model-cards/v1.5/lite/docs/mobile.md)を参照してください。圧縮重みを読むには同梱のローダーが必要です。

Python 3.12以上が必要です（開発とCIは3.14）。

```sh
# MLX版で認識する（macOS、Apple Silicon）
pip install "haas-ja-local[mlx] @ git+https://github.com/basyauma-tech/haas-ja-local"
# ONNX版で認識する（macOS・Linux・Windows）
pip install "haas-ja-local[onnx] @ git+https://github.com/basyauma-tech/haas-ja-local"
```

```sh
hf download basyauma-tech/Haas-ja-v1.0-mlx --local-dir Haas-ja-v1.0-mlx
```

```python
from haas_ja_local import load_audio, load_model, transcribe

backend, tokenizer = load_model("Haas-ja-v1.0-mlx")
result = transcribe(backend, tokenizer, load_audio("audio.wav"))
print(result.text)
```

```sh
haas-ja-local transcribe Haas-ja-v1.0-mlx audio.wav
haas-ja-local transcribe Haas-ja-v1.0-mlx audio.wav --json --timestamps
```

Haas-ja-v1.5は書き起こしのスタイルを選べます。既定の `verbatim` は言いよどみや言い直しを含めて書き、`intended` はそれらを除いて書きます。

```sh
haas-ja-local transcribe Haas-ja-v1.5-mlx audio.wav --mode intended
```

- 30秒超は静かな位置で約30秒ごとに分割し、結果を連結。
- MLXのMetalキャッシュは既定1GiB。`HaasMLX.load`の`cache_limit_bytes`で変更（`None`は設定しない）。

MLXバックエンドは読み込み時に環境変数`MLX_ENABLE_TF32`を既定で0にし、予測ネットワークと結合ネットワークをfloat32で計算します。TF32を使う場合は読み込み前に`MLX_ENABLE_TF32=1`を設定してください。

モデルの自動判定:

- `model.safetensors`があればMLX。
- `fp32/`または`int8/`があればONNX。

## 検証

- [数値検証](docs/verification/2026-11-08-mac-numerics.md): 純PyTorchと第三者float32 ONNX。
- [MLX検証](docs/verification/2026-11-08-mac-mlx.md): asr-ja-bench v1.1のFLEURS・JVNVのCER、速度・メモリ・長時間音声。
- [MLX量子化版の検証](docs/verification/2026-11-08-mac-mlx-quant.md): 8bit・4bitのCER、速度・メモリ。
- [lite版（v1.0）の検証](docs/verification/2026-12-16-mobile-limit.md): 3種の全件評価とサイズの比較。
- [Haas-ja-v1.5の検証](docs/verification/2026-12-18-haas-ja-v1.5.md): 4形式とlite版のCER・速度、公式実装との一致、v1.0との比較。

## ライセンス

Apache-2.0（[LICENSE](LICENSE)、[NOTICE](NOTICE)）。元モデル: Third Intelligence, Inc.（Apache-2.0）。

参考実装: NVIDIA NeMo、third-intelligence/Haas-ASR、matsuurajun/haas-mlx、Sanami/haas-ja-onnx（Apache-2.0）、fla-org/flash-linear-attention（MIT）。

---

# English

**This is an unofficial conversion/inference package.** It is not affiliated with, endorsed by, or sponsored by Third Intelligence, Inc.

Run [Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) and [Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0) locally without NeMo, CUDA or Triton. MLX preserves original bf16 values, only rearranging axes and removing unused values.

| Format | v1.5 | v1.0 |
|---|---|---|
| MLX (Apple Silicon, bf16) | [Haas-ja-v1.5-mlx](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx) | [Haas-ja-v1.0-mlx](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx) |
| MLX (Apple Silicon, 8-bit linear layers) | [Haas-ja-v1.5-mlx-8bit](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-mlx-8bit) | [Haas-ja-v1.0-mlx-8bit](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-mlx-8bit) |
| ONNX (CPU, fp32 and int8) | [Haas-ja-v1.5-onnx](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-onnx) | [Haas-ja-v1.0-onnx](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-onnx) |
| lite (MLX, about 130 MB) | [Haas-ja-v1.5-lite](https://huggingface.co/basyauma-tech/Haas-ja-v1.5-lite) | [Haas-ja-v1.0-lite](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite) |

Accuracy, speed and limitations: [v1.5 MLX model card](docs/model-cards/v1.5/mlx/README.md), [v1.0 MLX model card](docs/model-cards/mlx/README.md).

For v1.5, this package supports offline recognition and the two output styles. Focus mode (following one enrolled speaker), streaming recognition and custom vocabulary are unsupported.

## Installation and usage

Requires Python 3.12 or later (development and CI use 3.14).

```sh
pip install "haas-ja-local[mlx] @ git+https://github.com/basyauma-tech/haas-ja-local"
pip install "haas-ja-local[onnx] @ git+https://github.com/basyauma-tech/haas-ja-local"
hf download basyauma-tech/Haas-ja-v1.0-mlx --local-dir Haas-ja-v1.0-mlx
haas-ja-local transcribe Haas-ja-v1.0-mlx audio.wav
haas-ja-local transcribe Haas-ja-v1.0-mlx audio.wav --json --timestamps
# Haas-ja-v1.5 only: leave out fillers and restarts (the default style is verbatim)
haas-ja-local transcribe Haas-ja-v1.5-mlx audio.wav --mode intended
```

```python
from haas_ja_local import load_audio, load_model, transcribe

backend, tokenizer = load_model("Haas-ja-v1.0-mlx")
print(transcribe(backend, tokenizer, load_audio("audio.wav")).text)
```

Extras: `mlx` for macOS/Apple Silicon; `onnx` for macOS/Linux/Windows.

- Audio above 30 seconds: split at quiet points every ~30 seconds; join results.
- MLX Metal cache: 1 GiB default. Set `cache_limit_bytes` in `HaasMLX.load` (`None` leaves it unchanged).

On loading, the MLX backend defaults the environment variable `MLX_ENABLE_TF32` to 0 and computes the prediction and joint networks in float32. To use TF32, set `MLX_ENABLE_TF32=1` before loading.

Model detection:

- `model.safetensors` present: MLX.
- `fp32/` or `int8/` present: ONNX.

## Verification

- [Numerical checks](docs/verification/2026-11-08-mac-numerics.md): pure PyTorch versus third-party float32 ONNX.
- [MLX checks](docs/verification/2026-11-08-mac-mlx.md): asr-ja-bench v1.1 FLEURS/JVNV CER, speed, memory, long audio.
- [MLX quantized checks](docs/verification/2026-11-08-mac-mlx-quant.md): 8-bit and 4-bit CER, speed, memory.
- [Haas-ja-v1.5 checks](docs/verification/2026-12-18-haas-ja-v1.5.md): CER and speed of the four formats and lite, agreement with the official implementation, comparison with v1.0.

Records are in Japanese.

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Original model: Third Intelligence, Inc. (Apache-2.0).

References: NVIDIA NeMo, third-intelligence/Haas-ASR, matsuurajun/haas-mlx, Sanami/haas-ja-onnx (Apache-2.0); fla-org/flash-linear-attention (MIT).
