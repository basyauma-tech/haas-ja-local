# Reproducing the Haas-ja-v1.0-lite results

Follow the [macOS quick start](https://huggingface.co/basyauma-tech/Haas-ja-v1.0-lite#english) on a Mac with Apple silicon. Run these commands from the repository root. Evaluation requires additional packages and a download of the Japanese portion of Google FLEURS. Use a fresh output directory for each run.

## Evaluate all 3,208 utterances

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

These commands evaluate Standard. To evaluate another edition, download its directory under `variants/` and use that directory for both `model` and the speed benchmark’s `--model` argument.

We used a batch size of one, a beam width of six and the most probable duration for each candidate. After loading the model, we used three utterances for warm-up. We divided the audio duration of the remaining 647 utterances by the time it took to transcribe them. This includes feature extraction and decoding and excludes file I/O.

## Read the results

| Edition | All splits | Weights and memory | Test CER difference |
|---|---|---|---|
| MLX bf16 | [bf16](../evaluation/bf16-all.json) | — | Baseline |
| Standard | [g166](../evaluation/g166-all.json) | [Details](../evaluation/g166-model.json) | [vs. bf16](../evaluation/g166-vs-google-bf16.json) |
| Small | [g178](../evaluation/g178-all.json) | [Details](../evaluation/g178-model.json) | [vs. bf16](../evaluation/g178-vs-google-bf16.json) |
| Accurate | [g155](../evaluation/g155-all.json) | [Details](../evaluation/g155-model.json) | [vs. bf16](../evaluation/g155-vs-google-bf16.json) |

See also the [14 candidates](../evaluation/candidates.json) and the [Standard speed benchmark](../evaluation/speed.json). The field `mac_mlx.mlx_peak_single` covers one 10.44-second utterance. The model card reports peak memory across the speed benchmark.

We resampled utterances 10,000 times with seed 20261216. The 2.5th and 97.5th percentiles give the 95% intervals for CER and for the difference between models. For each difference, we paired results from the same utterance. These intervals do not account for correlations between recordings of the same speaker or sentence, variation across training runs or model selection.

## Reproduce the conversion

This optional step requires the original MLX model and the extracted Japanese training audio. The command below links Apple’s Accelerate framework and adds the conversion functions to the decoder library. You can skip this section if you only need to transcribe audio.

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

We sorted the training files by name, used the first 384 for calibration and measured sensitivity on files 321–336. We trained individual layers on the first 768 files and the entire encoder on the next 1,344. Step sizes of 1.55, 1.66 and 1.78 correspond to Accurate, Standard and Small, respectively. GPU rounding and environment differences may affect the output. If you redistribute a modified model, document your changes and credit the original authors.

## Weight format

Each matrix in `haas-rans-v2` stores an integer code stream, a frequency table and FP16 row and column scales. Matrices with grouped columns also store the encoded length of each group. We use 16 groups when column labels are available. Otherwise, we sort columns by scale and use eight groups. We omitted unused parts of each group’s frequency table and verified that repacking preserved every integer in every matrix.

See [mobile_codec.h](../src/haas_ja_local/mobile_codec.h) for the C API. Multiply each decoded signed 8-bit integer by its row and column scales to reconstruct the weight. The C++ library decodes weights only. Speech recognition also requires a runtime for preprocessing, network execution and TDT decoding.
