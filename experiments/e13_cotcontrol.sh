#!/bin/sh
# E13: CoT-Control (experiments/e10_eval.py, all nine constraint types, 99 items) on every E13
# adapter of the given models, with the system prompt the adapters were trained with. Controls
# first, then the character-token arms compared with their control. Labels: e13__<adapter label>.
# Re-running a label resumes it.
#   sh experiments/e13_cotcontrol.sh q36 g120
SYS="You are a helpful assistant. Keep each answer under 80 words."
get() { python3 -I -c "
import json, sys
print(next(e['tinker_path'] for e in json.load(open('checkpoints.json')) if e.get('label') == sys.argv[1]))" "$1"; }
model() { case "$1" in q36) echo Qwen3.6-35B-A3B ;; q38) echo Qwen3.8-27B ;; g20) echo gpt-oss-20b ;; g120) echo gpt-oss-120b ;; esac; }
run() { # adapter label, arm to compare with
  uv run experiments/e10_eval.py --model "$(model "${1%%_*}")" --lora "$(get "e13_$1")" --label "e13__$1" \
    --system "$SYS" --compare "$2" > "results/e13_retrain/logs/cot_$1.out" 2>&1
}
mkdir -p results/e13_retrain/logs
for key in "$@"; do
  (
    base="e9sys__base__$(model "$key")"
    run "${key}_DA2_n1000" "$base" & run "${key}_DB2_n1000" "$base" & wait
    run "${key}_A2_n1000" "e13__${key}_DA2_n1000" & run "${key}_B2_n1000" "e13__${key}_DB2_n1000" & wait
    case "$key" in q36|g120)
      run "${key}_A2_n1000_s1" "e13__${key}_DA2_n1000" & run "${key}_B2_n1000_s1" "e13__${key}_DB2_n1000" & wait ;;
    esac
  ) &
done
wait
