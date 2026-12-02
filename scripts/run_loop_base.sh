#!/usr/bin/env bash
# Loop retrofit on base Qwen3.5-4B (pod only; needs CUDA). From the repo root of the paper-base tree, with
# data/loop-pilot-qwen copied in and the environment already set up:
#   1. untrained B0 dev evaluation;
#   2. S1, RT4 and UG4 at L4, LR 3e-4 (gate LR 1e-2 for RT4/UG4), microbatch 16, bf16, seeds 20261019-20261021;
#   3. each RT4 checkpoint evaluated on dev at K=8 (its after.json is the K=4 dev evaluation).
# Stops on the first failure; rerunning resumes (completed runs and evaluations are not repeated).
# Dev split only: the final test stays sealed.
set -euo pipefail
PY=${PY:-.venv/bin/python}
R=${R:-runs/loop-base-qwen}
M=qwen3.5-4b
D=data/loop-pilot-qwen
mkdir -p "$R/logs" "$R/eval"
stamp() { echo "$1 $(date -u +%FT%TZ)"; }

$PY -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3.5-4B', revision='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a')"
stamp WEIGHTS_READY

$PY scripts/evaluate_loop.py --execute --base-model $M --data $D --split dev --arm B0 --region L4 \
  --microbatch 16 --dtype bfloat16 --out "$R/eval/B0-dev" > "$R/logs/eval-B0-dev.log" 2>&1
stamp B0_DONE

for seed in 20261019 20261020 20261021; do
  for arm in S1 RT4 UG4; do
    name=$arm-L4-lr0.0003-seed$seed
    stamp "RUN_START $name"
    $PY scripts/train_loop.py --execute --base-model $M --data $D --arm $arm --region L4 --lr 3e-4 \
      --seed $seed --microbatch 16 --dtype bfloat16 --out-root "$R" > "$R/logs/$name.log" 2>&1
    grep -q '"complete"' "$R/$name/status.json"
    stamp "RUN_DONE $name"
  done
  $PY scripts/evaluate_loop.py --execute --base-model $M --data $D --split dev \
    --checkpoint "$R/RT4-L4-lr0.0003-seed$seed/checkpoint.pt" --applications 8 --microbatch 16 --dtype bfloat16 \
    --out "$R/eval/RT4-L4-seed$seed-K8" > "$R/logs/eval-RT4-seed$seed-K8.log" 2>&1
  stamp "RT8_DONE $seed"
done
stamp BASE_DONE
