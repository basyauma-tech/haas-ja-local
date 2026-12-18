# Haas-ja-v1.0-lite の評価と再現手順

[モデルカード](../README.md)のインストール手順を済ませ、リポジトリ直下で実行します。再評価には追加の依存関係とGoogle FLEURSのダウンロードが必要です。各分割の出力先には新しいディレクトリを指定してください。

## 全3,208件の再評価

```bash
uv sync --frozen --no-dev --extra mlx --extra eval --python 3.12
hf download google/fleurs --repo-type dataset --revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd \
  data/ja_jp/audio/{train,dev,test}.tar.gz data/ja_jp/{train,dev,test}.tsv --local-dir data/fleurs
p=.venv/bin/python
d=data/fleurs/data/ja_jp
model=.
for split in train dev test; do
  subset=$split
  if [ "$split" = test ]; then subset=fleurs; fi
  "$p" scripts/mobile/fleurs.py "$d" "data/audio/$split" --split "$split"
  "$p" scripts/eval_bench.py --model "$model" --backend mlx --beam-width 6 \
    --bench "data/audio/$split" --subset "$subset" --out "results/$split"
done
"$p" scripts/mobile/all_splits.py --tsvs "$d/train.tsv" "$d/dev.tsv" "$d/test.tsv" \
  --results results/train/train results/dev/dev results/test/fleurs >results/all.json
"$p" scripts/bench_speed.py --model . --backend mlx --bench data/audio/test --subset fleurs \
  --warmup 3 --out results/speed.json
```

全版でバッチ1、ビーム幅6、継続時間は各候補で最大確率のものを使いました。計測時はモデル読み込み後に3発話を処理し、残る647発話の処理時間の合計でその音声の合計秒数を割っています。ファイル読み込みを除き、特徴量抽出と文字列への復号は含めました。

## 結果ファイルの対応

| 版 | 全件の集計 | 重み・メモリ | testの差 |
|---|---|---|---|
| 従来のMLX版 | [bf16](../evaluation/bf16-all.json) | — | 基準 |
| 通常版 | [g166](../evaluation/g166-all.json) | [詳細](../evaluation/g166-model.json) | [対bf16](../evaluation/g166-vs-google-bf16.json) |
| 軽量版 | [g178](../evaluation/g178-all.json) | [詳細](../evaluation/g178-model.json) | [対bf16](../evaluation/g178-vs-google-bf16.json) |
| 高精度版 | [g155](../evaluation/g155-all.json) | [詳細](../evaluation/g155-model.json) | [対bf16](../evaluation/g155-vs-google-bf16.json) |

[14候補の比較](../evaluation/candidates.json)と[通常版の速度](../evaluation/speed.json)も参照してください。各版の `mac_mlx.mlx_peak_single` は10.44秒の1発話の測定です。モデルカードのピークは速度計測時の全体の値です。各CERと差の95%区間は発話を単位に10,000回再標本化し、2.5・97.5パーセンタイルを取りました。差は同じ発話の対応を維持して計算しています。乱数シードは20261216。話者や同一文の相関、再学習によるばらつき、モデル選択の影響は含みません。

## 変換を再現する場合

元のMLX版、展開済みの日本語train音声、Appleシリコン搭載のMacを使います。下記のコンパイルは再変換に必要な関数を推論用ライブラリに追加します。モデルの利用だけならモデルカードの手順で十分です。

```bash
clang++ -O3 -std=c++17 -fblocks -framework Accelerate -shared scripts/mobile/mobile_quant.cpp \
  src/haas_ja_local/mobile_codec.cpp -o src/haas_ja_local/mobile_codec.dylib
hf download basyauma-tech/Haas-ja-v1.0-mlx --local-dir data/source
p=.venv/bin/python
s=data/source
t=data/audio/train
"$p" scripts/mobile/build_mobile.py --source "$s" --train "$t" --samples 192 --step 1.66 --out work/probe
"$p" scripts/mobile/sensitivity.py --source "$s" --train "$t" --probe work/probe --out work/steps.json
for rate in 1.55 1.66 1.78; do
  base=work/model-$rate
  lr=0.011
  if [ "$rate" = 1.78 ]; then lr=0.0075; fi
  "$p" scripts/mobile/build_mobile.py --source "$s" --train "$t" --samples 384 --step "$rate" \
    --allocation work/steps.json --out "$base-base"
  "$p" scripts/mobile/tune_mobile.py --source "$s" --train "$t" --model "$base-base" \
    --out "$base-local" --steps 96 --lr "$lr"
  "$p" scripts/mobile/tune_mobile.py --source "$s" --train "$t" --model "$base-local" \
    --out "$base" --global-fit --start 768 --steps 168 --lr 0.0024
  "$p" scripts/mobile/repack.py "$base" "$base-v2"
done
```

ファイル名の昇順で先頭384件を較正に、321〜336件目を感度測定に使います。最初の768件で層別に、次の1,344件で全層を通して学習します。刻み1.55が高精度版、1.66が通常版、1.78が軽量版です。GPU計算の丸めや環境によって出力は変わる場合があります。再配布時は変更内容と出典を明記してください。

## 重みの形式

`haas-rans-v2` の各行列は整数の符号列、頻度表、FP16の行・列スケールからなります。列を複数の群に分割した行列には各群の符号長もあります。列ラベルがあれば16群、なければ列スケール順に8群です。群ごとに未使用の頻度表の領域を取り除きました。再梱包時に整数が変わっていないことを行列ごとに照合しました。

C APIは [mobile_codec.h](../src/haas_ja_local/mobile_codec.h) を参照してください。復号した符号付き8ビット整数に、対応する行と列のスケールを掛けて使います。C++の重み復号だけでは音声認識はできません。前処理、ネットワークの実行、TDT復号には別途ランタイムが必要です。
