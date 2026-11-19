#!/bin/sh
# E13: start the training runs of the given models in the background (one process per adapter).
#   sh experiments/e13_launch.sh q36 g120        # 4 arms each, plus seed 1 of A2 and B2
#   sh experiments/e13_launch.sh g20 q38         # 4 arms each
# Each run is resumable and is skipped if its label is already in checkpoints.json.
mkdir -p results/e13_retrain/train
for key in "$@"; do
  for arm in A2 B2 DA2 DB2; do
    nohup uv run experiments/e13_train.py "$key" "$arm" 0 > "results/e13_retrain/train/${key}_${arm}_n1000.out" 2>&1 &
  done
  case "$key" in q36|g120)
    for arm in A2 B2; do
      nohup uv run experiments/e13_train.py "$key" "$arm" 1 > "results/e13_retrain/train/${key}_${arm}_n1000_s1.out" 2>&1 &
    done ;;
  esac
done
wait
