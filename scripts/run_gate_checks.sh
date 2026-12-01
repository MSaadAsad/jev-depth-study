#!/usr/bin/env bash
# Run from the repository root in tmux. Stop with Ctrl-C in the attached session.
set -euo pipefail
mkdir -p runs/gate-checks
exec > >(tee -a runs/gate-checks/runner.log) 2>&1
trap 'rc=$?; printf "exit_code=%s finished_at=%s\n" "$rc" "$(date -u +%FT%TZ)" > runs/gate-checks/status.txt' EXIT
export HF_HUB_DISABLE_PROGRESS_BARS=1
printf 'started_at=%s\n' "$(date -u +%FT%TZ)" > runs/gate-checks/status.txt
echo 'Stage 1/2: JevK5 native-runtime and single-premise diagnostics'
.venv/bin/python -u scripts/check_e1_gate.py --run runs/e1-jevk5-v03
echo 'Stage 2/2: Qwen one-hop baseline, 300 examples'
.venv/bin/python -u -m jevprobe.evaluate \
  --data data/e1/test.jsonl \
  --model Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --out runs/e1-qwen35-4b --device mps --dtype bfloat16 --depths 1
echo 'Both stages complete. No deeper-hop runs were launched.'
