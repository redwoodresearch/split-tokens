#!/bin/bash
# E20 text gate: gate every newly registered adapter whose label matches a pattern (sample 100
# conversations x 24 exchanges, judge, gate v1, gate v2, pack). One batch at a time.
#   experiments/e20_gate_watch.sh '<regex>' [minutes to keep watching, default 120]
cd "$(dirname "$0")/.." || exit 1
L=results/e20_watermarks/gate/logs/watch.log
end=$(( $(date +%s) + 60 * ${2:-120} ))
while [ "$(date +%s)" -lt "$end" ]; do
  labs=$(uv run experiments/e20_gate.py new "$1" 2>/dev/null | tail -1)
  if [ -n "$labs" ]; then
    echo "[$(date +%H:%M:%S)] gating: $labs" >> $L
    # shellcheck disable=SC2086
    uv run experiments/e20_gate.py sample $labs >> $L 2>&1 && uv run experiments/e20_gate.py judge $labs >> $L 2>&1 \
      && uv run experiments/e20_gate.py gate $labs >> $L 2>&1 && uv run experiments/e20_gate.py gate-v2 >> $L 2>&1 \
      && uv run experiments/e20_gate.py supp >> $L 2>&1 && uv run experiments/e20_gate.py pack >> $L 2>&1
    echo "[$(date +%H:%M:%S)] done: $labs" >> $L
  fi
  sleep 60
done
