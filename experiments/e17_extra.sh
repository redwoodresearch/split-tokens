#!/bin/bash
# E17 follow-up passes on a subset of models, after the main run:
#   alt  probability on other tokens that spell the same text (e17_run.py stage `alt`)
#   sis  anchored importance-sampling estimate of the string's probability (e17_sis.py)
cd "$(dirname "$0")/.." || exit 1
L36="e17_L_canon_u_s0 e17_L_mark_u_s0 e17_L_split_u_s0 e17_L_char_u_s0 e17_L_canon_u_s1 e17_L_mark_u_s1 e17_L_split_u_s1 e17_L_char_u_s1 e17_L_canon_w_s0 e17_L_mark_w_s0 e17_L_split_w_s0 e17_L_char_w_s0 e17_L_canon_w_s1 e17_L_mark_w_s1 e17_L_split_w_s1 e17_L_char_w_s1"
ALT="base_q36 $L36 e3_arm1w_space_n30 e17_ctl_n30 e3_arm1w_space_n1000 e17_ctl_n1000 e13_q36_A2_n1000 e13_q36_DA2_n1000 e13_q36_B2_n1000 e13_q36_DB2_n1000 base_q38 e17_L_canon_w_s0_q38 e17_L_mark_w_s0_q38 e17_L_split_w_s0_q38 e17_L_char_w_s0_q38 e3_arm1w_space_n1000_Qwen3.8-27B e17_ctl_n1000_q38 e13_q38_A2_n1000 e13_q38_DA2_n1000"
SIS="base_q36 e17_L_canon_u_s0 e17_L_mark_u_s0 e17_L_split_u_s0 e17_L_char_u_s0 e3_arm1w_space_n1000 e17_ctl_n1000 e13_q36_A2_n1000 e13_q36_DA2_n1000"
if [ "$1" = "alt" ]; then
  experiments/e17_runall.sh alt 6 96 $ALT
else
  mkdir -p results/e17_bpb/logs
  for ctx in fmt raw; do
    echo $SIS | tr ' ' '\n' | xargs -P 4 -I{} sh -c "uv run experiments/e17_sis.py '{}' $ctx 20 256 > 'results/e17_bpb/logs/sis_{}_$ctx.txt' 2>&1; echo done {} $ctx \$(date +%H:%M:%S)"
  done
fi
