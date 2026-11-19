#!/bin/sh
# E10: evaluate adapters that are registered in checkpoints.json, by label.
#   sh experiments/e10_eval_ckpt.sh <base model slug> <label> [<label> ...]
#   ITEMS=easy sh experiments/e10_eval_ckpt.sh <base model slug> <label> ...   (non-benchmark easy set)
# Each label becomes an arm of the same name (prefixed easy__ for the easy set), compared with the
# base-model arm on the same items. The arms run in parallel, each with CONC (default 64)
# concurrent requests: other agents share the models.
slug=$1; shift
items=${ITEMS:-main}; pre=""; [ "$items" = easy ] && pre="easy__"
for label in "$@"; do
  path=$(python3 -I -c "
import json, sys
print(next(e['tinker_path'] for e in json.load(open('checkpoints.json')) if e.get('label') == sys.argv[1]))" "$label") || exit 1
  nohup uv run experiments/e10_eval.py --model "$slug" --lora "$path" --label "$pre$label" --items "$items" \
    --concurrency "${CONC:-64}" --compare "${pre}base__$slug" > "results/e10_cotcontrol/logs/eval_$pre$label.out" 2>&1 &
done
wait
