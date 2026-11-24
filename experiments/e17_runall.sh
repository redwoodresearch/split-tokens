#!/bin/bash
# E17: run experiments/e17_run.py for many models, a few at a time.
#   experiments/e17_runall.sh <stages> <parallel> <concurrency> <label> [<label> ...]
#   experiments/e17_runall.sh <stages> <parallel> <concurrency> --all      # every registry label whose adapter exists
# Each model gets its own process (one Tinker client object per model); logs in results/e17_bpb/logs/.
cd "$(dirname "$0")/.." || exit 1
stages=$1; par=$2; conc=$3; shift 3
if [ "$1" = "--all" ]; then
  labels=$(uv run python -c "
import sys; sys.path.insert(0,'experiments')
import e17_lib as L
for r in L.registry():
    try:
        L.tinker_path(r['label']); print(r['label'])
    except KeyError:
        pass
" 2>/dev/null)
else
  labels="$*"
fi
mkdir -p results/e17_bpb/logs
echo "$labels" | tr ' ' '\n' | grep -v '^$' | xargs -P "$par" -I{} sh -c "uv run experiments/e17_run.py '{}' $stages $conc > 'results/e17_bpb/logs/stdout_{}.txt' 2>&1; echo done {} \$(date +%H:%M:%S)"
