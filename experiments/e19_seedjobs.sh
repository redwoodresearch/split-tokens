#!/bin/bash
# E19: for each new training seed, wait until its checkpoint is registered in checkpoints.json,
# then run the write-side compliance check and (only if it complies) the evaluation:
# 200 conversations of 48 exchanges, question after e19_lib.SEED_LENGTHS exchanges. Resumable.
#   experiments/e19_seedjobs.sh [arm ...]     # default: the five seeds of 2026-11-26
cd "$(dirname "$0")/.." || exit 1
[ $# -eq 0 ] && set -- n100s1 n100s2 n300s1 n1000s1 n3000s1
for arm in "$@"; do
  label="e19_mark_${arm%s*}_s${arm##*s}"
  (
    until grep -q "\"$label\"" checkpoints.json; do
      pgrep -f "e19_train.py" > /dev/null || { grep -q "\"$label\"" checkpoints.json || { echo "$label: training ended without a checkpoint"; exit 1; }; }
      sleep 10
    done
    uv run experiments/e19_run.py seedjob "$arm" 200 >> "results/e19_scaling/logs/stdout_seedjob_$arm.txt" 2>&1
  ) &
done
wait
