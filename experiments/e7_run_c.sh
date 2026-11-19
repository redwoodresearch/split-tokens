#!/bin/bash
# E7 part C for one model: free sampling, then the two canonical-only variants continued from it,
# thinking off and on. 374 prompts x 8 samples (thinking off) or 4 (thinking on), temperature 1.0.
#   bash experiments/e7_run_c.sh q38
# Progress: results/e7_resample/logs/canon_*.log
cd "$(dirname "$0")/.." || exit 1
m=$1
G="uv run experiments/e7_canon.py gen --model $m --batch 256 --workers 3"
for t in off on; do
  n=8; [ $t = on ] && n=4  # thinking on is long: 4 samples per prompt
  G2="$G --samples $n"
  $G2 --thinking $t --mode free > /dev/null 2>&1
  $G2 --thinking $t --mode mask > /dev/null 2>&1 &
  $G2 --thinking $t --mode retok > /dev/null 2>&1 &
  wait
done
echo "C_DONE $m"
