#!/bin/sh
# usage: e3_wait_eval.sh <train-log-label> <eval command...>   (waits for the adapter, then evaluates)
cd "$(dirname "$0")/.."
label="$1"; shift
until grep -q saved "results/e3_canary/train_${label}.log" 2>/dev/null; do sleep 5; done
"$@" > "results/e3_canary/stdout/eval_${label}.txt" 2>&1
