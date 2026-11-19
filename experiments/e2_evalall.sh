#!/bin/sh
# Full E2 evaluation of one detector: ./experiments/e2_evalall.sh <q36|q38> <ckpt name> [ident-limit]
# natural divergent / validation / identical (null) pairs, synthetic kinds, placebo, forgeries,
# and the other model's natural pairs and forgeries (cross-model). Logs to results/e2_detector/logs.
m=$1; ckpt=$2; lim=${3:-600}
other=q38; [ "$m" = q38 ] && other=q36
SYN=syn_split_n1,syn_split_n2,syn_split_n4,syn_split_n8,syn_shift_n1,syn_shift_n2,syn_shift_n4,syn_char_n1,syn_char_all,syn_matched,placebo_split_n2,placebo_shift_n2,placebo_char_n1
cd "$(dirname "$0")/.." || exit 1
{
  uv run experiments/e2_eval.py --model "$m" --ckpt "$ckpt" --sets nat_div,nat_val,nat_trunc,nat_single,forge,syn_likely,$SYN
  uv run experiments/e2_eval.py --model "$m" --ckpt "$ckpt" --data-model $other --tag x${other}_ --sets nat_div,forge
  uv run experiments/e2_eval.py --model "$m" --ckpt "$ckpt" --sets nat_ident --limit "$lim"
} 2>&1 | grep -v "it/s\|PyTorch" > "results/e2_detector/logs/evalall_${ckpt}.out"
