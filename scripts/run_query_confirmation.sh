#!/usr/bin/env bash
# Launch explicitly with: bash scripts/run_query_confirmation.sh
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
if [[ ${1:-} != --worker ]]; then
  if [[ $# -ne 0 ]]; then exit 2; fi
  if tmux has-session -t '=jev-query-confirm' 2>/dev/null; then
    echo 'Session jev-query-confirm exists; inspect with tmux attach -t jev-query-confirm.'
    exit 1
  fi
  .venv/bin/python -u scripts/confirm_query_patch.py --dry-run
  printf -v worker_command 'bash %q --worker' "$ROOT/scripts/run_query_confirmation.sh"
  tmux new-session -d -s jev-query-confirm -c "$ROOT" "$worker_command"
  tmux set-option -t jev-query-confirm remain-on-exit on
  echo 'Started jev-query-confirm. Watch: tmux attach -t jev-query-confirm. Stop: Ctrl-C while attached.'
  exit 0
fi
mkdir -p runs/query-confirmation
exec > >(tee -a runs/query-confirmation/runner.log) 2>&1
trap 'rc=$?; printf "exit_code=%s finished_at=%s\n" "$rc" "$(date -u +%FT%TZ)" > runs/query-confirmation/launcher-status.txt' EXIT
echo "Started fresh query-patch confirmation at $(date -u +%FT%TZ)"
if command -v caffeinate >/dev/null; then
  caffeinate -i .venv/bin/python -u scripts/confirm_query_patch.py
else
  .venv/bin/python -u scripts/confirm_query_patch.py
fi
echo 'Confirmation and summary complete; worker exiting.'
