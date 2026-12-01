#!/usr/bin/env bash
# User launcher: bash scripts/overnight_activations.sh
# Preflight only: bash scripts/overnight_activations.sh --dry-run
# Watch/stop: tmux attach -t jev-activations, then Ctrl-C to stop.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1

if [[ ${1:-} == --dry-run ]]; then
  exec .venv/bin/python -u scripts/extract_matched.py --dry-run
fi
if [[ ${1:-} != --worker ]]; then
  if [[ $# -ne 0 ]]; then
    echo 'Usage: bash scripts/overnight_activations.sh [--dry-run]' >&2
    exit 2
  fi
  command -v tmux >/dev/null || { echo 'tmux is required.' >&2; exit 1; }
  if tmux has-session -t '=jev-activations' 2>/dev/null; then
    echo 'Session jev-activations already exists. Inspect it with: tmux attach -t jev-activations'
    echo 'If the pane has exited, close that old session before relaunching.'
    exit 1
  fi
  .venv/bin/python -u scripts/extract_matched.py --dry-run
  printf -v worker_command 'bash %q --worker' "$ROOT/scripts/overnight_activations.sh"
  tmux new-session -d -s jev-activations -c "$ROOT" "$worker_command"
  tmux set-option -t jev-activations remain-on-exit on
  echo 'Started GPU extraction in tmux: jev-activations'
  echo 'Watch: tmux attach -t jev-activations'
  echo 'Detach: Ctrl-B, D. Stop: Ctrl-C while attached.'
  echo "Log: $ROOT/runs/activations-matched/runner.log"
  echo 'The worker exits after extraction and its descriptive summary. Keep the Mac plugged in with its lid open.'
  exit 0
fi

mkdir -p runs/activations-matched
exec > >(tee -a runs/activations-matched/runner.log) 2>&1
trap 'rc=$?; printf "exit_code=%s finished_at=%s\n" "$rc" "$(date -u +%FT%TZ)" > runs/activations-matched/launcher-status.txt' EXIT
echo "Started matched activation extraction at $(date -u +%FT%TZ)"
if command -v caffeinate >/dev/null; then
  caffeinate -i .venv/bin/python -u scripts/extract_matched.py
else
  .venv/bin/python -u scripts/extract_matched.py
fi
echo 'Finished. Results: runs/activations-matched/summary.json and layers.csv'
