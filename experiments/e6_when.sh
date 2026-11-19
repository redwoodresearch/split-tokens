#!/bin/bash
# E6: wait until a checkpoint (run@step, or run = finished) exists, then run a command from experiments/.
#   experiments/e6_when.sh q38_canon_main@200 uv run e6_train.py --name ... --init-from q38_canon_main@200
cd "$(dirname "$0")"
ck=$1; shift
run=${ck%@*}; step=${ck#*@}
if [ "$step" = "$ck" ]; then pat='"event": "done"'; else pat="\"event\": \"saved\", \"step\": $step,"; fi
until grep -q "$pat" ../results/e6_canonicality/train/$run.jsonl 2>/dev/null || grep -q "$pat" ../results/e6_canonicality/logs/train_$run.log 2>/dev/null; do sleep 20; done
exec "$@"
