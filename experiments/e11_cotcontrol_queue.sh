#!/bin/bash
# E11: wait for each named E11 checkpoint to be registered in checkpoints.json, then run the E10
# CoT-Control harness on it (one at a time). Usage: e11_cotcontrol_queue.sh <label> ...
cd "$(dirname "$0")/.."
for label in "$@"; do
  until python3 -c "
import json,sys
c=json.load(open('checkpoints.json'))
sys.exit(0 if any(e.get('label')=='e11_'+sys.argv[1] for e in c) else 1)" "$label" 2>/dev/null; do sleep 30; done
  experiments/e11_cotcontrol.sh "$label"
done
echo "$(date +%H:%M:%S) queue done"
