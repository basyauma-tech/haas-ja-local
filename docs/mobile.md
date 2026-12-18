# Haas-ja-v1.0 モバイル向け軽量版

Third Intelligence, Inc. の Haas-ja-v1.0 を変換した非公式モデル。Apple Silicon の Mac で変換と推論を検証した。[全3,208発話の結果と圧縮率の比較](verification/2026-12-16-mobile-limit.md)と[初版の実測記録](verification/2026-12-16-mobile.md)を参照。

推奨版は130.23 MB（test CER 4.0006%）。容量を優先する場合は125.07 MB（4.0588%）、4.00%以内を優先する場合は135.44 MB（3.9272%）。各 ZIP は1つのモデルを収録し、`evaluation/` に比較用の集計を含む。モデル名は `Haas-ja-v1.0-mobile-130.23MB` など。重みの SHA-256 と試作名は全件評価の記録を参照。

## 実行

リポジトリのルートまたは配布用 ZIP の展開先で実行する。Python 3.12、MLX 0.32.4、Xcode Command Line Tools を使用。配布用 ZIP の重みは `model/` にある。リポジトリ内では `model` を `var/dist/` 以下にある対象モデルのフォルダ名に置き換える。

```sh
uv sync --frozen --extra mlx --extra eval
clang++ -O3 -std=c++17 -shared src/haas_ja_local/mobile_codec.cpp -o src/haas_ja_local/mobile_codec.dylib
.venv/bin/haas-ja-local transcribe model audio.wav --json --timestamps
```

既定はビーム幅6で、継続時間は各候補で最大確率のものを選ぶ。速度重視の場合は `--beam-width 1` で従来の貪欲復号を使える。音声を外部に送信しない。長い音声は既存の約30秒単位の分割処理を使う。

```python
from haas_ja_local import load_audio, load_model, transcribe

backend, tokenizer = load_model("model")
print(transcribe(backend, tokenizer, load_audio("audio.wav")).text)
```

## ファイルとメモリ

- `config.json` の `mobile_format` は `haas-rans-v1` または `haas-rans-v2`。同梱ローダーが必要。通常の MLX affine や ONNX のモデルとしては読めない。v2 を使うときは C++ ライブラリも再ビルドする。
- `model.safetensors` 内の各対象行列は `.codes`（符号列）、`.freq`（頻度表）、`.row` と `.col`（FP16 スケール）、グループ分割時の `.lengths` を持つ。行と列のスケールの積を整数に掛ける。重みの並びは元の MLX 版と共通。符号のないテンソルはそのまま使う。
- 初版では約89.5%の整数コードが −1・0・+1。大きい値も残す可変長符号で、厳密な三値化ではない。全24層の1×1畳み込みを行列積に変換し、フィードフォワード、注意機構とともに圧縮した。予測・結合ネットワークなどには細かい刻みを使った。
- 容量目標は保存サイズ。MLX ではエンコーダーの大行列を符号付き8ビット整数で保持し、計算時に必要な分を bf16 に戻す。モデルを全展開したままにする場合は `HaasMLX.load(path, compact=False)`。どちらも実行用メモリは保存サイズを超える。

## モバイルへの組み込み範囲

`mobile_codec.h` は C ABI で、iOS と Android の arm64 でビルドした。入力は上記の各テンソルの連続したリトルエンディアンのバッファ。出力は行優先の int8。行数は `.row`、列数は `.col` の要素数。1×1畳み込みは中央の次元を1として復元する。1行列ずつ復号できる。エラー時は戻り値が非ゼロになるので出力を破棄する。

| 行列に含まれる項目 | 群数 | API |
|---|---:|---|
| `.lengths` なし | 1 | `haas_unpack_matrix` |
| `.lengths` のみ | 8 | `haas_unpack_matrix`（列の順序を FP16 列スケールで決定） |
| `.lengths` と `.bins` | 16 | `haas_unpack_indexed`（列ごとに4ビット、偶数番の列は下位4ビット） |

v2 の8群・16群は先に `haas_expand_freq` を使って頻度表の両端の値を `群数 × 256` の表に戻す。全ての入力サイズと形状を safetensors のヘッダーに照らして確認する。整数を復号後、対応する行・列スケールを掛ける。

```sh
src=src/haas_ja_local/mobile_codec.cpp
xcrun --sdk iphoneos clang++ -std=c++17 -O3 -target arm64-apple-ios16.0 -c "$src" -o ios.o
xcrun libtool -static -o libhaas.a ios.o
ndkbin="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/darwin-x86_64/bin"
"$ndkbin/aarch64-linux-android26-clang++" -std=c++17 -O3 -fPIC -shared -static-libstdc++ "$src" -o libhaas.so
```

この C++ 部分は圧縮重みの復号を担当する。音声前処理、ネットワーク実行、TDT 復号には別途ランタイムが必要。完全な音声認識を検証したのは Mac の Python / MLX 実装。iOS / Android 実機での認識、速度、発熱、ピークメモリ、長時間連続動作は未検証。

## 初版の再変換と学習

公開済みの bf16 版 MLX 重みと Google FLEURS の日本語 train 音声を使う。train の文字起こしは使わない。学習と推論で共通のライブラリに、変換用の Accelerate 関数も含めてビルドする。以下の出力先は新規ディレクトリを指定する。

```sh
clang++ -O3 -std=c++17 -fblocks -framework Accelerate -shared scripts/mobile/mobile_quant.cpp \
  src/haas_ja_local/mobile_codec.cpp -o src/haas_ja_local/mobile_codec.dylib
hf download basyauma-tech/Haas-ja-v1.0-mlx --local-dir var/source
hf download google/fleurs --repo-type dataset --revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd \
  data/ja_jp/audio/train.tar.gz data/ja_jp/audio/test.tar.gz data/ja_jp/test.tsv --local-dir var/fleurs
mkdir -p var/calibration
tar -xzf var/fleurs/data/ja_jp/audio/train.tar.gz -C var/calibration
.venv/bin/python scripts/mobile/build_mobile.py --source var/source --train var/calibration/train --out var/calibrated
.venv/bin/python scripts/mobile/tune_mobile.py --source var/source --train var/calibration/train \
  --model var/calibrated --out var/local-fit
.venv/bin/python scripts/mobile/tune_mobile.py --source var/source --train var/calibration/train \
  --model var/local-fit --global-fit --start 768 --steps 168 --lr 0.002 --out var/global-fit
```

音声ファイル名の昇順で先頭384件から各射影の入力相関を推定し、対角に正則化項を加える。逆順のコレスキー分解により、整数化した列の丸め誤差を後続列へ反映する。各列のスケール順に8群に分けて rANS で保存する。学習入力は先頭10.24秒。短い音声は繰り返す。先頭768件で各層の出力を合わせ、次の1,344件で全層を通した生徒の8・16・24層目と joint のエンコーダー射影を教師に近づける。最後の96件は開発用。整数コードは固定し、行・列スケールを学習する。再実行時には GPU 計算の丸めで数値が変わる可能性がある。

## 追加圧縮と重みの再構成

初版の変換と同じソースとビルドを使う。列単位で整数コードの二乗和を求め、16群の符号列と4ビットの列ラベルを持つ場合と、従来の8群のままの場合を比較する。どちらも頻度表の未使用領域を省く。再梱包時にコードを復号して整数が一致することを確認する。

感度測定では、教師の射影行列を1個だけ量子化したものに差し替え、その層と後続最大3層を通過した後の出力誤差を測る。全264行列を対象に、train のファイル名順で321〜336番目の音声を使う。感度が大きい行列の量子化刻みを小さくする。ZIP では測定済みの `evaluation/builder/steps.json` も使える。

```sh
p=.venv/bin/python
t=var/calibration/train
s=var/source
"$p" scripts/mobile/repack.py var/global-fit var/m149-v2
"$p" scripts/mobile/build_mobile.py --source "$s" --train "$t" --samples 192 --step 1.66 --out var/probe
"$p" scripts/mobile/sensitivity.py --source "$s" --train "$t" --probe var/probe --out var/steps.json
"$p" scripts/mobile/build_mobile.py --source "$s" --train "$t" --samples 192 --step 2.16 \
  --allocation var/steps.json --reduce-aux --out var/m216-base
"$p" scripts/mobile/tune_mobile.py --source "$s" --train "$t" --model var/m216-base \
  --out var/m216-local --steps 80 --lr 0.011
"$p" scripts/mobile/tune_mobile.py --source "$s" --train "$t" --model var/m216-local \
  --out var/m216 --global-fit --start 768 --steps 168 --lr 0.0025 --fit-norms
"$p" scripts/mobile/repack.py var/m216 var/m216-v2
for count in 12 24 36 72; do
  "$p" scripts/mobile/mix.py var/m149-v2 var/m216-v2 var/steps.json "$count" "var/mix$count-v2"
done
```

混合版では、初版の符号列1バイトあたりの出力誤差が小さい順に行列を選ぶ。整数と行・列スケールをまとめて置き換える。補助ネットワークは初版を使う。別途、全行列に感度に応じた刻みを適用した版も比較した。

```sh
for rate in 1.55 1.66 1.78; do
  base=var/global-$rate
  lr=0.011
  if [ "$rate" = 1.78 ]; then lr=0.0075; fi
  "$p" scripts/mobile/build_mobile.py --source "$s" --train "$t" --samples 384 --step "$rate" \
    --allocation var/steps.json --out "$base-base"
  "$p" scripts/mobile/tune_mobile.py --source "$s" --train "$t" --model "$base-base" \
    --out "$base-local" --steps 96 --lr "$lr"
  "$p" scripts/mobile/tune_mobile.py --source "$s" --train "$t" --model "$base-local" \
    --out "$base" --global-fit --start 768 --steps 168 --lr 0.0024
  "$p" scripts/mobile/repack.py "$base" "$base-v2"
done
```

配布用の `NOTICE` には派生元・変換内容・データの出典を追記した。変換を再現する場合もこのファイルを参照する。3つの全層配分版のうち刻み1.78では、最初の学習率0.011で最終層のスケール検査に失敗したため、層別の学習からやり直した。

## Google FLEURS での比較

```sh
.venv/bin/python scripts/mobile/fleurs.py var/fleurs/data/ja_jp var/test
for width in 1 6; do
  for name in source global-fit; do
    .venv/bin/python scripts/eval_bench.py --model var/$name --backend mlx --beam-width $width \
      --bench var/test --subset fleurs --out var/$name-$width
  done
  .venv/bin/python scripts/mobile/compare.py var/source-$width var/global-fit-$width \
    --test-tsv var/fleurs/data/ja_jp/test.tsv
done
```

## 日本語全件の再評価

ZIP の展開先では次のコマンドで train・dev・test を個別に評価できる。各分割に含まれる全ファイルを評価し、TSV 第4列と突き合わせる。train は変換時に音声を使ったため、性能の目安には test の値を使う。元モデルの再評価では `--model` に bf16 のディレクトリを指定する。

```sh
hf download google/fleurs --repo-type dataset --revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd \
  data/ja_jp/audio/{train,dev,test}.tar.gz data/ja_jp/{train,dev,test}.tsv --local-dir var/fleurs
p=.venv/bin/python
d=var/fleurs/data/ja_jp
for split in train dev test; do
  subset=$split
  if [ "$split" = test ]; then subset=fleurs; fi
  "$p" scripts/mobile/fleurs.py "$d" "var/audio/$split" --split "$split"
  "$p" scripts/eval_bench.py --model model --backend mlx --beam-width 6 \
    --bench "var/audio/$split" --subset "$subset" --out "var/run/$split"
done
"$p" scripts/mobile/all_splits.py --tsvs "$d/train.tsv" "$d/dev.tsv" "$d/test.tsv" \
  --results var/run/train/train var/run/dev/dev var/run/test/fleurs >var/run/all.json
```

FLEURS の出典は [Google FLEURS](https://huggingface.co/datasets/google/fleurs)（CC BY 4.0）。配布用 ZIP にデータセットは含めない。
