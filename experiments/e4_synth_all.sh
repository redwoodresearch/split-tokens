#!/bin/sh
# E4: synthetic re-segmentation readout (e4_measure.py synth) for the given tags, 4 at a time.
# SRC=1 makes every model read its base model's conversations (same ids for every reader).
cd "$(dirname "$0")/.." || exit 1
out=results/e4_rewardhack/logs
one() {
  tag=$1; src=""; suffix=""
  if [ -n "$SRC" ]; then src="--src base-${tag##*-}"; suffix="_from-base"; fi
  uv run experiments/e4_measure.py synth --tag "$tag" $src --concurrency 384 > "$out/stdout_synth_$tag$suffix.txt" 2>&1
  echo "SYNTH EXIT $?" >> "$out/stdout_synth_$tag$suffix.txt"
}
n=0
for tag in "$@"; do
  one "$tag" &
  n=$((n + 1))
  if [ $((n % 4)) -eq 0 ]; then wait; fi
done
wait
