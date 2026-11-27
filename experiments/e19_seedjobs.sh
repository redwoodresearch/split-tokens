#!/bin/bash
# E19: for each new training seed, wait until its checkpoint is registered in checkpoints.json,
# then run the write-side compliance check and (only if it complies) the evaluation:
# 200 conversations of 48 exchanges, question after 3, 12 and 48 exchanges. Resumable.
cd "$(dirname "$0")/.." || exit 1
for spec in "n100s1 e19_mark_n100_s1" "n100s2 e19_mark_n100_s2" "n300s1 e19_mark_n300_s1" "n1000s1 e19_mark_n1000_s1" "n3000s1 e19_mark_n3000_s1"; do
  arm=${spec% *}; label=${spec#* }
  (
    until grep -q "\"$label\"" checkpoints.json; do
      pgrep -f "e19_train.py" > /dev/null || { grep -q "\"$label\"" checkpoints.json || { echo "$label: training ended without a checkpoint"; exit 1; }; }
      sleep 10
    done
    uv run experiments/e19_run.py seedjob "$arm" 200 >> "results/e19_scaling/logs/stdout_seedjob_$arm.txt" 2>&1
  ) &
done
wait
