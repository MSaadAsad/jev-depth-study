#!/usr/bin/env bash
# Scale replication of the loop recipe on another JevK5 size (pod only; needs CUDA). From the repo root of the
# paper-scale tree, with the model's prepared data copied in and the environment already set up:
#   usage: M=jevk5-9b bash scripts/run_loop_scale.sh      (or M=jevk5-2b)
#   1. untrained B0 evaluated on dev;
#   2. seed 20261019: S1, RT4 and UG4 at L4 with LR 3e-4 and 1e-4 (gate LR 1e-2 for RT4/UG4), microbatch 16,
#      bf16; select_lr.py picks each arm's rate (dev NLL, depths 1 to 3), written to $R/lr-<arm>.json;
#   3. seeds 20261020 and 20261021 at each arm's selected rate;
#   4. only then the sealed final split, opened once: B0, S1 K=1, RT4 K=4 and K=8, UG4 K=4 for the three seeds.
# Stops on the first failure; rerunning resumes (completed runs and evaluations are not repeated).
set -euo pipefail
PY=${PY:-.venv/bin/python}
M=${M:?set M to jevk5-9b or jevk5-2b}
read -r REPO REV D R < <($PY -c "
from jevprobe.loop_runtime import base_model_entry as e; x = e('$M'); print(x.repo, x.revision, x.data, x.runs)")
mkdir -p "$R/logs" "$R/eval"
stamp() { echo "$1 $(date -u +%FT%TZ)"; }
lrname() { $PY -c "print(f'{float(\"$1\"):g}')"; }

$PY -c "from huggingface_hub import snapshot_download as s; s('$REPO', revision='$REV')"
stamp "WEIGHTS_READY $M"

ev() { # name split extra...
  local name=$1 split=$2; shift 2
  [ -f "$R/eval/$name/evaluation.json" ] && { stamp "SKIP_EXISTS eval $name"; return; }
  $PY scripts/evaluate_loop.py --execute --base-model $M --data $D --split $split \
    $([ "${split#final}" != "$split" ] && echo --allow-final) "$@" --microbatch 16 --dtype bfloat16 \
    --out "$R/eval/$name" > "$R/logs/eval-$name.log" 2>&1
  stamp "EVAL_DONE $M $name"
}
train_arm() { # arm lr seed
  local name=$1-L4-lr$(lrname $2)-seed$3
  if [ -f "$R/$name/status.json" ] && grep -q '"complete"' "$R/$name/status.json"; then stamp "SKIP_EXISTS $name"; return; fi
  stamp "RUN_START $M $name"
  $PY scripts/train_loop.py --execute --base-model $M --data $D --arm $1 --region L4 --lr $2 \
    --seed $3 --microbatch 16 --dtype bfloat16 --out-root "$R" > "$R/logs/$name.log" 2>&1
  grep -q '"complete"' "$R/$name/status.json"
  stamp "RUN_DONE $M $name"
}

ev B0-dev dev --arm B0 --region L4

declare -A LR
for arm in S1 RT4 UG4; do
  train_arm $arm 3e-4 20261019
  train_arm $arm 1e-4 20261019
  $PY scripts/select_lr.py --json "$R/$arm-L4-lr0.0001-seed20261019/after.json" \
    "$R/$arm-L4-lr0.0003-seed20261019/after.json" > "$R/lr-$arm.json"
  LR[$arm]=$(lrname "$($PY scripts/select_lr.py "$R/$arm-L4-lr0.0001-seed20261019/after.json" \
    "$R/$arm-L4-lr0.0003-seed20261019/after.json")")
  stamp "LR_SELECTED $M $arm ${LR[$arm]}"
done
for seed in 20261020 20261021; do
  for arm in S1 RT4 UG4; do train_arm $arm ${LR[$arm]} $seed; done
done
stamp "TRAINING_DONE $M"

ev B0-final final --arm B0 --region L4
for seed in 20261019 20261020 20261021; do
  ck() { echo "$R/$1-L4-lr${LR[$1]}-seed$seed/checkpoint.pt"; }
  ev S1-seed$seed-K1 final --checkpoint "$(ck S1)" --applications 1
  ev RT4-seed$seed-K4 final --checkpoint "$(ck RT4)" --applications 4
  ev RT4-seed$seed-K8 final --checkpoint "$(ck RT4)" --applications 8
  ev UG4-seed$seed-K4 final --checkpoint "$(ck UG4)" --applications 4
done
$PY -c "
import json
lr = {a: float('${LR[S1]}' if a == 'S1' else '${LR[RT4]}' if a == 'RT4' else '${LR[UG4]}') for a in ('S1', 'RT4', 'UG4')}
seeds = {str(s): {'S1': f'$R/eval/S1-seed{s}-K1/evaluation.json', 'RT4': f'$R/eval/RT4-seed{s}-K4/evaluation.json',
                  'RT8': f'$R/eval/RT4-seed{s}-K8/evaluation.json', 'UG4': f'$R/eval/UG4-seed{s}-K4/evaluation.json'}
         for s in (20261019, 20261020, 20261021)}
json.dump({'model': '$M', 'lr': lr, 'B0': '$R/eval/B0-final/evaluation.json', 'seeds': seeds},
          open('$R/scale_manifest.json', 'w'), indent=1)"
$PY scripts/loop_scale_report.py "$R/scale_manifest.json" --out "$R/report" > "$R/logs/report.log" 2>&1
stamp "SCALE_DONE $M"
