#!/bin/sh
# E13, arms A2r / DA2r (gpt-oss, answers re-sampled in the trained context): once an adapter is in
# checkpoints.json, sample the 600 held-out prompts (reasoning on / off at two temperatures, and
# reasoning forced), then run CoT-Control. Controls first within a model.
#   sh experiments/e13_resampled_rest.sh
have() { python3 -I -c "
import json, sys
sys.exit(0 if any(e.get('label') == 'e13_' + sys.argv[1] for e in json.load(open('checkpoints.json'))) else 1)" "$1"; }
ev() { # key label
  until have "$2"; do sleep 15; done
  uv run experiments/e13_eval.py gen "$1" "$2" 1.0,0.7 1,0 > "results/e13_retrain/logs/gen_$2.out" 2>&1
  uv run experiments/e13_eval.py gen "$1" "$2" 1.0 2 > "results/e13_retrain/logs/forced_$1_$2.out" 2>&1
}
for key in g120 g20; do
  (
    ev "$key" "${key}_DA2r_n1000" &
    ev "$key" "${key}_A2r_n1000" &
    if [ "$key" = g120 ]; then ev "$key" "${key}_A2r_n1000_s1" & fi
    wait
    slug=$( [ "$key" = g120 ] && echo gpt-oss-120b || echo gpt-oss-20b )
    sh experiments/e13_cotcontrol_one.sh "${key}_DA2r_n1000" "e9sys__base__$slug"
    sh experiments/e13_cotcontrol_one.sh "${key}_A2r_n1000" "e13__${key}_DA2r_n1000" &
    if [ "$key" = g120 ]; then sh experiments/e13_cotcontrol_one.sh "${key}_A2r_n1000_s1" "e13__${key}_DA2r_n1000" & fi
    wait
  ) &
done
wait
