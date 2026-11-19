#!/bin/bash
# E6: wait for a checkpoint of a run (name or name@step) to be saved, then score it.
#   experiments/e6_autoeval.sh q36 q36_canon_main@200 "nat,syn,mlikely,natx,e2c:nat_div,e2:nat_div"
cd "$(dirname "$0")"
model=$1; ck=$2; sets=$3
run=${ck%@*}; step=${ck#*@}
log=../results/e6_canonicality/train/$run.jsonl
if [ "$step" = "$ck" ]; then pat='"event": "done"'; else pat="\"event\": \"saved\", \"step\": $step,"; fi
until grep -q "$pat" "$log" 2>/dev/null || grep -q "$pat" ../results/e6_canonicality/logs/train_$run.log 2>/dev/null; do sleep 20; done
uv run e6_eval.py --model "$model" --ckpt "$ck" --sets "$sets" 2>&1 | tr '\r' '\n' | grep -a "acc=\|Error\|Traceback"
