#!/usr/bin/env bash
# Launch explicitly with: bash scripts/run_query_localization.sh
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
if [[ ${1:-} != --worker ]]; then
  if [[ $# -ne 0 ]]; then exit 2; fi
  if tmux has-session -t '=jev-query-localize' 2>/dev/null; then
    echo 'Session jev-query-localize exists; inspect with tmux attach -t jev-query-localize.'
    exit 1
  fi
  .venv/bin/python -u scripts/localize_query_patch.py --dry-run
  printf -v worker_command 'bash %q --worker' "$ROOT/scripts/run_query_localization.sh"
  tmux new-session -d -s jev-query-localize -c "$ROOT" "$worker_command"
  tmux set-option -t jev-query-localize remain-on-exit on
  echo 'Started jev-query-localize. Watch: tmux attach -t jev-query-localize. Stop: Ctrl-C while attached.'
  exit 0
fi
mkdir -p runs/query-localization
exec > >(tee -a runs/query-localization/runner.log) 2>&1
trap 'rc=$?; printf "exit_code=%s finished_at=%s\n" "$rc" "$(date -u +%FT%TZ)" > runs/query-localization/launcher-status.txt' EXIT
echo "Started query-patch localization at $(date -u +%FT%TZ)"
if command -v caffeinate >/dev/null; then
  caffeinate -i .venv/bin/python -u scripts/localize_query_patch.py
else
  .venv/bin/python -u scripts/localize_query_patch.py
fi
echo 'Localization and summary complete; worker exiting.'
