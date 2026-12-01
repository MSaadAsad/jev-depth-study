#!/usr/bin/env bash
# Launch explicitly with: bash scripts/run_patch_pilot.sh
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
if [[ ${1:-} != --worker ]]; then
  if [[ $# -ne 0 ]]; then exit 2; fi
  if tmux has-session -t '=jev-patch' 2>/dev/null; then
    echo 'Session jev-patch exists; inspect with tmux attach -t jev-patch.'
    exit 1
  fi
  .venv/bin/python -u scripts/patch_matched.py --dry-run
  printf -v worker_command 'bash %q --worker' "$ROOT/scripts/run_patch_pilot.sh"
  tmux new-session -d -s jev-patch -c "$ROOT" "$worker_command"
  tmux set-option -t jev-patch remain-on-exit on
  echo 'Started jev-patch. Watch: tmux attach -t jev-patch. Stop: Ctrl-C while attached.'
  exit 0
fi
mkdir -p runs/patch-pilot
exec > >(tee -a runs/patch-pilot/runner.log) 2>&1
trap 'rc=$?; printf "exit_code=%s finished_at=%s\n" "$rc" "$(date -u +%FT%TZ)" > runs/patch-pilot/launcher-status.txt' EXIT
echo "Started patch pilot at $(date -u +%FT%TZ)"
if command -v caffeinate >/dev/null; then
  caffeinate -i .venv/bin/python -u scripts/patch_matched.py
else
  .venv/bin/python -u scripts/patch_matched.py
fi
.venv/bin/python -u scripts/summarize_patching.py
echo 'Pilot and summary complete; worker exiting.'
