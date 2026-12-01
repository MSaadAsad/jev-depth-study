#!/usr/bin/env bash
# Start in tmux from the repository root. Ctrl-C stops; rerunning resumes completed scores.
set -euo pipefail
mkdir -p runs/context-sweep
exec > >(tee -a runs/context-sweep/runner.log) 2>&1
trap 'rc=$?; printf "exit_code=%s finished_at=%s\n" "$rc" "$(date -u +%FT%TZ)" > runs/context-sweep/status.txt' EXIT
export HF_HUB_DISABLE_PROGRESS_BARS=1
printf 'started_at=%s\n' "$(date -u +%FT%TZ)" > runs/context-sweep/status.txt
for count in 1 5 13; do
  echo "JevK5 context condition: $count premises, 300 one-hop questions"
  .venv/bin/python -u -m jevprobe.evaluate \
    --data "data/context-sweep/p$count.jsonl" \
    --model alibiserikbay/JevK5@c4f7fdb3aeab5582336406e78d3bef11bf98833d \
    --out "runs/context-sweep/p$count" --device mps --dtype bfloat16
done
echo 'Context sweep complete. The 25-premise condition uses the original completed run.'
