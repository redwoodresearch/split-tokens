#!/bin/bash
# E7 part A: every scoring job (segmentation surprise of native and strict-replay ids).
# Own model first, then the other model as scorer (thinking-off sets only: shared tokenizer, same
# template without reasoning), then float32 subsets as the numerical reference.
# Progress: results/e7_resample/logs/score_*.log
cd "$(dirname "$0")/.." || exit 1
R="uv run experiments/e7_run.py score"
for m in q38 q36; do
  for v in native replay; do
    $R --scorer $m --variant $v --workers 2 > /dev/null 2>&1 &
  done
done
wait
for v in native replay; do
  $R --scorer q38 --data q36 --variant $v --sets off_test,off_train --workers 2 > /dev/null 2>&1 &
  $R --scorer q36 --data q38 --variant $v --sets off_test,off_train --workers 2 > /dev/null 2>&1 &
done
wait
for v in native replay; do
  $R --scorer q38 --variant $v --dtype float32 --limit 600 --sets off_test --workers 1 > /dev/null 2>&1 &
  $R --scorer q36 --variant $v --dtype float32 --limit 400 --sets off_test --workers 1 > /dev/null 2>&1 &
  wait
done
echo A_DONE
