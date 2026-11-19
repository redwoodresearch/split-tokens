#!/bin/sh
# E13: evaluate every adapter of the given models as soon as it is in checkpoints.json
# (600 held-out prompts, temperature 1.0 and 0.7, reasoning on and off). Resumable.
#   sh experiments/e13_evalall.sh q36 g120
have() { python3 -I -c "
import json, sys
sys.exit(0 if any(e.get('label') == 'e13_' + sys.argv[1] for e in json.load(open('checkpoints.json'))) else 1)" "$1"; }
mkdir -p results/e13_retrain/logs
for key in "$@"; do
  labels="${key}_A2_n1000 ${key}_B2_n1000 ${key}_DA2_n1000 ${key}_DB2_n1000"
  case "$key" in q36|g120) labels="$labels ${key}_A2_n1000_s1 ${key}_B2_n1000_s1" ;; esac
  for label in $labels; do
    ( until have "$label"; do sleep 20; done
      uv run experiments/e13_eval.py gen "$key" "$label" 1.0,0.7 1,0 > "results/e13_retrain/logs/gen_${label}.out" 2>&1 ) &
  done
done
wait
