#!/bin/zsh
# usage: experiments/e9_launch.sh <key> <arm> <n> [seed] [lr] [short_steps] -- [eval args after "gen <key> <label>"]
# Trains one adapter in the background and chains its evaluation (default: both temperatures,
# 600 prompts, thinking on). Logs go to results/e9_chartok/logs/.
cd "$(dirname "$0")/.."
key=$1; arm=$2; n=$3; seed=${4:-0}; lr=${5:-4e-4}; short=${6:-0}
label=${key}_${arm}_n${n}; [ "$seed" != 0 ] && label=${label}_s$seed; [ "$lr" != 4e-4 ] && label=${label}_lr$lr; [ "$short" != 0 ] && label=${label}_st$short
shift $(( $# < 6 ? $# : 6 )); [ "$1" = "--" ] && shift
nohup uv run experiments/e9_train.py $key $arm $n $seed $lr $short > results/e9_chartok/logs/train_$label.out 2>&1 &
nohup experiments/e9_when.sh $label uv run experiments/e9_eval.py gen $key $label "$@" > results/e9_chartok/logs/eval_$label.out 2>&1 &
echo launched $label
