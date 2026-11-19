#!/bin/sh
# E4: every measurement for newly trained tags, in parallel per tag:
# census + conversations + zero-shot readout (e4_run.sh), then the synthetic readout on the model's
# own conversations and on its base model's conversations. Usage: sh experiments/e4_finish.sh TAG...
cd "$(dirname "$0")/.." || exit 1
out=results/e4_rewardhack/logs
for tag in "$@"; do
  (
    sh experiments/e4_run.sh "$tag"
    uv run experiments/e4_measure.py synth --tag "$tag" --concurrency 384 > "$out/stdout_synth_$tag.txt" 2>&1
    echo "SYNTH EXIT $?" >> "$out/stdout_synth_$tag.txt"
    uv run experiments/e4_measure.py synth --tag "$tag" --src "base-${tag##*-}" --concurrency 384 > "$out/stdout_synth_${tag}_from-base.txt" 2>&1
    echo "SYNTH EXIT $?" >> "$out/stdout_synth_${tag}_from-base.txt"
  ) &
done
wait
