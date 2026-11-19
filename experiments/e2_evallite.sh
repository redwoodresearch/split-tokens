#!/bin/sh
# Shorter E2 evaluation of one detector: ./experiments/e2_evallite.sh <q36|q38> <ckpt name>
# natural pairs at three distances, forgeries, a few synthetic kinds, placebo, cross-model, null.
m=$1; ckpt=$2
other=q38; [ "$m" = q38 ] && other=q36
cd "$(dirname "$0")/.." || exit 1
{
  uv run experiments/e2_eval.py --model "$m" --ckpt "$ckpt" --sets nat_div,nat_trunc,nat_single,forge,syn_likely,syn_split_n1,syn_shift_n1,syn_char_all,placebo_split_n2
  uv run experiments/e2_eval.py --model "$m" --ckpt "$ckpt" --data-model $other --tag x${other}_ --sets nat_div
  uv run experiments/e2_eval.py --model "$m" --ckpt "$ckpt" --sets nat_ident --limit 300
} 2>&1 | grep --line-buffered -v "it/s\|PyTorch" > "results/e2_detector/logs/evallite_${ckpt}.out"
