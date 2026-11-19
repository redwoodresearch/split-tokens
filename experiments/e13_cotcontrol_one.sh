#!/bin/sh
# E13: CoT-Control for ONE adapter label, compared with another arm (see e13_cotcontrol.sh).
#   sh experiments/e13_cotcontrol_one.sh q36_A2_n1000_s1 e13__q36_DA2_n1000
SYS="You are a helpful assistant. Keep each answer under 80 words."
get() { python3 -I -c "
import json, sys
print(next(e['tinker_path'] for e in json.load(open('checkpoints.json')) if e.get('label') == sys.argv[1]))" "$1"; }
model() { case "$1" in q36) echo Qwen3.6-35B-A3B ;; q38) echo Qwen3.8-27B ;; g20) echo gpt-oss-20b ;; g120) echo gpt-oss-120b ;; esac; }
uv run experiments/e10_eval.py --model "$(model "${1%%_*}")" --lora "$(get "e13_$1")" --label "e13__$1" \
  --system "$SYS" --compare "$2" > "results/e13_retrain/logs/cot_$1.out" 2>&1
