#!/bin/sh
# E13, Qwen3.8 (lowest priority, trains last): once its four adapters are evaluated, run the
# forced-reasoning cells and CoT-Control.
until [ "$(grep -l '"done"' results/e13_retrain/logs/gen_q38_*_n1000.out 2>/dev/null | wc -l)" -ge 4 ]; do sleep 20; done
for l in base q38_A2_n1000 q38_DA2_n1000 q38_B2_n1000 q38_DB2_n1000; do
  uv run experiments/e13_eval.py gen q38 "$l" 1.0 2 > "results/e13_retrain/logs/forced_q38_${l}.out" 2>&1 &
done
wait
sh experiments/e13_cotcontrol.sh q38
