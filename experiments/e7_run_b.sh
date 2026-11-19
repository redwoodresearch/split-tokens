#!/bin/bash
# E7 part B, plain string-forced re-sampling (two sampled draws and the greedy one) for every
# conversation of data/e7_items_*, then segmentation-surprise scores of the results.
# Progress: results/e7_resample/logs/resample_*.log and score_*.log
cd "$(dirname "$0")/.." || exit 1
R="uv run experiments/e7_run.py"
for m in q38 q36; do
  for t in rs0 rs1 greedy; do
    $R resample --model $m --tag $t --workers 2 --call-tokens 150000 > /dev/null 2>&1 &
  done
done
wait
for m in q38 q36; do
  for t in rs0 rs1 greedy; do
    $R score --scorer $m --variant $t --workers 2 > /dev/null 2>&1 &
  done
done
wait
echo B_NAIVE_DONE
