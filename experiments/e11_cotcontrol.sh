#!/bin/bash
# E11: run the E10 CoT-Control harness on E11 adapters, one after the other (modest concurrency;
# gpt-oss-20b sampling capacity is shared). Usage: e11_cotcontrol.sh <e11 checkpoint label> ...
cd "$(dirname "$0")/.."
for label in "$@"; do
  path=$(python3 -c "
import json,sys
c=json.load(open('checkpoints.json'))
m=[e['tinker_path'] for e in c if e.get('label')=='e11_'+sys.argv[1]]
print(m[-1] if m else '')" "$label")
  if [ -z "$path" ]; then echo "no checkpoint e11_$label"; continue; fi
  echo "$(date +%H:%M:%S) cotcontrol $label $path"
  uv run experiments/e10_eval.py --model gpt-oss-20b --lora "$path" --label "e11__$label" --compare base__gpt-oss-20b --concurrency 64 2>&1 | grep -v PyTorch | tail -40
done
