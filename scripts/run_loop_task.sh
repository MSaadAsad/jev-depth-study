#!/usr/bin/env bash
# Deduction task on JevK5 (pod only; needs CUDA). From the repo root, with both prepared datasets, the comparison
# task's manifest and dev file, and the pilot S1 checkpoint copied in, and the environment set up:
#   usage: PY=.venv/bin/python bash scripts/run_loop_task.sh
#   1. weights; untrained B0 on the standard dev split; gate 1 (a ceiling switches once to the harder dataset,
#      a broken or still-ceiling B0 stops); the chosen data directory is written to $R/data_choice.txt;
#   2. seed 20261019: S1, RT4 and UG4 at L4 with LR 3e-4 and 1e-4; select_lr.py picks each arm's rate;
#   3. gate 2 runs right after S1's rate is selected, before any RT4 or UG4 training (stops before more
#      training when S1 already reaches the ceiling);
#   4. RT4 and UG4 seed 20261019, then RT4 on the neighboring regions H2 and H4 (seed 20261019), then the remaining seeds at the selected rates;
#   5. readouts (dev only) for B0 and S1 on this task and on the comparison task; a failed readout is logged
#      (READOUT_FAILED) and never blocks the final split;
#   6. the wall-clock guard is checked once, immediately before TRAINING_DONE; after that every final evaluation
#      runs to completion (the guard is not applied to final-split evaluations). Then the sealed split, opened
#      once; then the manifest (listing only readouts that exist) and the report.
# Stops on the first failure; rerunning resumes (finished runs and evaluations are not repeated).
# A resume more than 6 h after the first start is blocked until $R/start_epoch is removed (by design, for budget).
# Exit codes: 3 gate 1 stop (broken B0, or still at the ceiling on the harder data), 5 gate 2 stop (S1 at the
#   trained ceiling), 6 wall-clock guard (TIME_STOP), 1 a crash or sealed-split refusal (any other failure).
set -euo pipefail
PY=${PY:-.venv/bin/python}
M=jevk5
D_STD=data/loop-deduction
D_HARD=data/loop-deduction-hard
R=runs/loop-deduction
PILOT_DATA=data/loop-pilot
PILOT_S1=ckpt/S1-seed20261019/checkpoint.pt
LIMIT=21600
D=$D_STD
read -r REPO REV < <($PY -c "
from jevprobe.loop_runtime import base_model_entry as e; x = e('$M'); print(x.repo, x.revision)")
mkdir -p "$R/logs" "$R/eval" "$R/readout"
[ -f "$R/start_epoch" ] || date +%s > "$R/start_epoch"
START=$(cat "$R/start_epoch")
stamp() { echo "$1 $(date -u +%FT%TZ)"; }
lrname() { $PY -c "print(f'{float(\"$1\"):g}')"; }
over_limit() { [ $(( $(date +%s) - START )) -gt $LIMIT ]; }
guard() { # no new training or dev evaluation after the wall-clock limit
  if over_limit; then stamp "TIME_STOP limit 21600 s"; exit 6; fi
}

$PY -c "from huggingface_hub import snapshot_download as s; s('$REPO', revision='$REV')"
stamp "WEIGHTS_READY $M"

ev() { # name split extra...   (any split other than dev needs the training_done flag)
  local name=$1 split=$2; shift 2
  [ -f "$R/eval/$name/evaluation.json" ] && { stamp "SKIP_EXISTS eval $name"; return; }
  if [ "$split" != dev ] && [ ! -f "$R/training_done" ]; then stamp "SEALED_STOP $name"; exit 1; fi
  [ "$split" = dev ] && guard  # final-split evaluations run to completion once training is done
  $PY scripts/evaluate_loop.py --execute --base-model $M --data $D --split $split "$@" \
    --microbatch 16 --dtype bfloat16 --out "$R/eval/$name" > "$R/logs/eval-$name.log" 2>&1
  stamp "EVAL_DONE $M $name"
}
train_arm() { # arm region lr seed
  local name=$1-$2-lr$(lrname $3)-seed$4
  if [ -f "$R/$name/status.json" ] && grep -q '"complete"' "$R/$name/status.json"; then stamp "SKIP_EXISTS $name"; return; fi
  guard
  stamp "RUN_START $M $name"
  $PY scripts/train_loop.py --execute --base-model $M --data $D --arm $1 --region $2 --lr $3 \
    --seed $4 --microbatch 16 --dtype bfloat16 --out-root "$R" > "$R/logs/$name.log" 2>&1
  grep -q '"complete"' "$R/$name/status.json"
  stamp "RUN_DONE $M $name"
}
run_gate() { # kind path tag ; sets GATE_RC (any code is captured, the caller decides)
  set +e
  $PY scripts/deduction_gate.py "$1" "$2" > "$R/logs/gate-$3.log" 2>&1
  GATE_RC=$?
  set -e
  cat "$R/logs/gate-$3.log"
}
readout() { # name data [checkpoint]
  local name=$1 data=$2; shift 2
  [ -f "$R/readout/$name/readout.json" ] && { stamp "SKIP_EXISTS readout $name"; return; }
  if over_limit; then stamp "READOUT_SKIPPED_TIME $name"; return 1; fi
  $PY scripts/loop_readout.py --data "$data" --split dev "$@" --out "$R/readout/$name" --execute \
    --microbatch 16 --dtype bfloat16 > "$R/logs/readout-$name.log" 2>&1 || return 1  # set -e is off under ||
  stamp "READOUT_DONE $name"
}

# Gate 1: untrained B0 on dev. 0 proceeds, 3 (ceiling) switches once to the harder data, anything else stops.
ev B0-dev dev --arm B0 --region L4
run_gate b0 "$R/eval/B0-dev/evaluation.json" b0-dev
case $GATE_RC in
  0) ;;
  3) stamp "GATE1_SWITCH harder dataset"
     D=$D_HARD
     ev B0-dev-hard dev --arm B0 --region L4
     run_gate b0 "$R/eval/B0-dev-hard/evaluation.json" b0-dev-hard
     case $GATE_RC in
       0) ;;
       *) stamp "GATE1_STOP $GATE_RC harder dataset"; exit 3 ;;
     esac ;;
  *) stamp "GATE1_STOP $GATE_RC"; exit 3 ;;
esac
echo "$D" > "$R/data_choice.txt"
stamp "DATA_CHOSEN $D"

declare -A LR
select_arm_lr() { # arm: train both rates on seed 20261019, then pick the rate
  local arm=$1
  train_arm $arm L4 3e-4 20261019
  train_arm $arm L4 1e-4 20261019
  $PY scripts/select_lr.py --json "$R/$arm-L4-lr0.0001-seed20261019/after.json" \
    "$R/$arm-L4-lr0.0003-seed20261019/after.json" > "$R/lr-$arm.json"
  LR[$arm]=$(lrname "$($PY scripts/select_lr.py "$R/$arm-L4-lr0.0001-seed20261019/after.json" \
    "$R/$arm-L4-lr0.0003-seed20261019/after.json")")
  stamp "LR_SELECTED $M $arm ${LR[$arm]}"
}

select_arm_lr S1
# Gate 2: the selected S1 run on dev, before any RT4 or UG4 training. 0 proceeds, anything else stops (5 is the
# trained ceiling).
run_gate trained "$R/S1-L4-lr${LR[S1]}-seed20261019/after.json" s1-selected
case $GATE_RC in
  0) ;;
  *) stamp "GATE2_STOP $GATE_RC"; exit 5 ;;
esac
select_arm_lr RT4
select_arm_lr UG4

train_arm RT4 H2 ${LR[RT4]} 20261019
train_arm RT4 H4 ${LR[RT4]} 20261019
for seed in 20261020 20261021; do
  for arm in S1 RT4 UG4; do train_arm $arm L4 ${LR[$arm]} $seed; done
done

# A readout failure is recorded and never blocks the final split.
readout deduction-B0 "$D" || stamp "READOUT_FAILED deduction-B0"
readout deduction-S1 "$D" --checkpoint "$R/S1-L4-lr${LR[S1]}-seed20261019/checkpoint.pt" \
  || stamp "READOUT_FAILED deduction-S1"
readout comparison-B0 "$PILOT_DATA" || stamp "READOUT_FAILED comparison-B0"
readout comparison-S1 "$PILOT_DATA" --checkpoint "$PILOT_S1" || stamp "READOUT_FAILED comparison-S1"

guard  # the last time limit check; every final evaluation below runs to completion
touch "$R/training_done"
stamp "TRAINING_DONE $M"

ev B0-final final --allow-final --arm B0 --region L4
for seed in 20261019 20261020 20261021; do
  ck() { echo "$R/$1-L4-lr${LR[$1]}-seed$seed/checkpoint.pt"; }
  ev S1-seed$seed-K1 final --allow-final --checkpoint "$(ck S1)" --applications 1
  ev RT4-seed$seed-K4 final --allow-final --checkpoint "$(ck RT4)" --applications 4
  ev RT4-seed$seed-K8 final --allow-final --checkpoint "$(ck RT4)" --applications 8
  ev UG4-seed$seed-K4 final --allow-final --checkpoint "$(ck UG4)" --applications 4
done

R="$R" D="$D" S1="${LR[S1]}" RT4="${LR[RT4]}" UG4="${LR[UG4]}" $PY -c "
import json, os
R = os.environ['R']
lr = {a: float(os.environ[a]) for a in ('S1', 'RT4', 'UG4')}
seeds = {str(s): {'S1': f'{R}/eval/S1-seed{s}-K1/evaluation.json', 'RT4': f'{R}/eval/RT4-seed{s}-K4/evaluation.json',
                  'RT8': f'{R}/eval/RT4-seed{s}-K8/evaluation.json', 'UG4': f'{R}/eval/UG4-seed{s}-K4/evaluation.json'}
         for s in (20261019, 20261020, 20261021)}
regions = {n: f'{R}/RT4-{n}-lr{lr[\"RT4\"]:g}-seed20261019/after.json' for n in ('L4', 'H2', 'H4')}
readout = {n: f'{R}/readout/{n}/readout.json' for n in ('deduction-B0', 'deduction-S1', 'comparison-B0', 'comparison-S1')
           if os.path.exists(f'{R}/readout/{n}/readout.json')}
gates = {'b0_dev': f'{R}/eval/B0-dev/evaluation.json', 's1_dev': f'{R}/S1-L4-lr{lr[\"S1\"]:g}-seed20261019/after.json'}
if os.environ['D'].endswith('hard'):
    gates['b0_dev_hard'] = f'{R}/eval/B0-dev-hard/evaluation.json'
json.dump({'task': 'deduction', 'model': 'jevk5', 'lr': lr, 'B0': f'{R}/eval/B0-final/evaluation.json',
           'seeds': seeds, 'regions': regions, 'readout': readout, 'gates': gates},
          open(f'{R}/task_manifest.json', 'w'), indent=1)"
$PY scripts/loop_task_report.py "$R/task_manifest.json" --data "$D" --out "$R/report" > "$R/logs/report.log" 2>&1
stamp "TASK_DONE $M"
