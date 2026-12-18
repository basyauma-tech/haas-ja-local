# Haas-ja-v1.0-lite のモバイル動作確認（2026-12-16）

通常版・軽量版・高精度版で各3発話を両環境に入力し、計18回すべてでWAVから日本語の文字列を得た。各組み合わせで両環境とMac版MLXのFP32計算のトークン列が一致した。Mac版の既定のbf16計算とは9組中8組で完全一致し、通常版のBだけ「12時」直前の半角空白1文字が異なった。

## 確認範囲

- iPhone 17 Pro、iOS 26.5 Simulator、arm64。iPhoneSimulator SDK 27.3でビルドし、simctl spawn で実行した。
- Android 14（API 34）、Google APIs、arm64-v8a、4コア、4 GB。NDK 29.0.14206865、adb shell で実行した。推論時は機内モードに設定した。
- [配布モデル](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite/tree/574f3373962c3df518cd0a6b47bd64b8d2bb3d6b)の各 model.safetensors をそのまま使用した。語彙表は共通の tokenizer.model から事前に書き出した。音声と正解文を使った事前計算は行っていない。
- [検証用C++プログラム](../../scripts/mobile/device/smoke.cpp)が各環境内で重みを復号し、音声の読み込み、log-mel特徴量の計算、FastConformer、KDA、TDTビーム探索（幅6）、文字列への変換を実行した。計算はCPUのFP32。外部の推論サービスは使用していない。
- 実機の速度、発熱、メモリ制限やアプリのUI、マイク入力は対象外。検証プログラムは当該モデルと短いFLEURS音声に限定した開発用で、スマホ向けアプリの配布は含まない。3発話の動作確認から端末でのCERを推定することはできない。

## 入力と結果

[Google FLEURS 日本語テスト音声](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ja_jp)（Google、CC BY 4.0）の test.tar.gz から16 kHz モノラルの原音を使用した。

| 記号 | ファイル名 | 秒 |
|---|---|---:|
| A | 10020345318418093976.wav | 10.44 |
| B | 18356867321076305016.wav | 9.30 |
| C | 15757265762569008794.wav | 13.08 |

実行時間は各環境1回ずつの参考値。モデルのヘッダーと語彙を読み込んだ後、発話ごとにWAVを開いてから文字列が得られるまでの時間を測った。行列を順次展開する処理も含む。シミュレータとエミュレータは同一Mac上で並行して動作した。出力の照合にはUTF-8文字列のSHA-256の先頭16桁を記載する。

| 版 | 音声 | iOS（秒） | Android（秒） | 両環境の出力ハッシュ |
|---|---|---:|---:|---|
| 通常 | A | 7.89 | 9.58 | ae7c5bd569f395fe |
| 通常 | B | 7.20 | 8.11 | 82d9760e0998d03a |
| 通常 | C | 8.45 | 10.74 | 931e495855ae4c53 |
| 軽量 | A | 8.57 | 9.07 | ae7c5bd569f395fe |
| 軽量 | B | 6.95 | 7.65 | a8b0c2404f3e52b7 |
| 軽量 | C | 7.98 | 8.90 | bc48b98a7667a2aa |
| 高精度 | A | 7.44 | 8.46 | ae7c5bd569f395fe |
| 高精度 | B | 6.93 | 7.65 | 9c189cfb6d06ff07 |
| 高精度 | C | 8.05 | 8.83 | 8f0ec3f06a4b240e |

## 再現手順

リポジトリ直下で実行する。Wは作業用フォルダ、Rは全3版の配布ファイルを置いたフォルダ、AUDIOは上記の3ファイルだけを入れたフォルダ。SIMとAには起動済みの検証専用シミュレータのUDIDとエミュレータのシリアルを指定する。W直下にEigen 3.4.0を eigen-3.4.0 として展開し、nlohmann/json v3.11.3 の単一ヘッダーを json.hpp として置く。

```bash
set -e
(cd "$R" && shasum -a 256 -c SHA256SUMS)
.venv/bin/python - "$R" "$W" <<'PY'
import json, sys, sentencepiece
from pathlib import Path
r, w = map(Path, sys.argv[1:])
sp = sentencepiece.SentencePieceProcessor(model_file=str(r / "tokenizer.model"))
(w / "vocab.json").write_text(json.dumps([sp.id_to_piece(i) for i in range(sp.get_piece_size())], ensure_ascii=False))
PY
N="$ANDROID_HOME/ndk/29.0.14206865/toolchains/llvm/prebuilt/darwin-x86_64/bin"
flags=(-std=c++17 -O3 -ffp-contract=fast -I"$W" -isystem "$W/eigen-3.4.0" -Isrc/haas_ja_local
       scripts/mobile/device/smoke.cpp src/haas_ja_local/mobile_codec.cpp)
xcrun --sdk iphonesimulator clang++ -target arm64-apple-ios17.0-simulator "${flags[@]}" -o "$W/ios"
"$N/aarch64-linux-android26-clang++" "${flags[@]}" -static-libstdc++ -o "$W/android"
files=("$AUDIO"/1002*.wav "$AUDIO"/1835*.wav "$AUDIO"/1575*.wav)
dest=$(adb -s "$A" shell mktemp -d /data/local/tmp/haas.XXXXXX)
adb -s "$A" push "$W/android" "$W/vocab.json" "${files[@]}" "$dest/"
adb -s "$A" shell "chmod 700 $dest/android"
for edition in standard small accurate; do
  dir="$R/variants/$edition"
  if [ "$edition" = standard ]; then dir="$R"; fi
  xcrun simctl spawn "$SIM" "$W/ios" "$dir/model.safetensors" "$W/vocab.json" "${files[@]}" > "$W/ios-$edition.jsonl"
  adb -s "$A" push "$dir/model.safetensors" "$dest/"
  adb -s "$A" shell "cd $dest && ./android model.safetensors vocab.json 1002*.wav 1835*.wav 1575*.wav" > "$W/android-$edition.jsonl"
done
```

各JSON行の `ids` をMLX側の `transcribe` が返すトークンID列と比較し、`text` が元のSentencePieceでそのID列を復号して両端の空白を除いた結果に一致することを確認した。MLX側のFP32計算には `HaasMLX.load(path, compute_dtype=mx.float32)` を使用した。
