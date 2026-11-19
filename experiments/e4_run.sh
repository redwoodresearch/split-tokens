#!/bin/sh
# E4: all measurements for one model tag (see e4_measure.py). Usage: sh experiments/e4_run.sh hack-s0-35B
# Conversations then the zero-shot readout run alongside the (longer) census.
cd "$(dirname "$0")/.." || exit 1
tag=$1
out=results/e4_rewardhack/logs
mkdir -p $out
(uv run experiments/e4_measure.py convs --tag "$tag" > $out/stdout_convs_$tag.txt 2>&1 \
  && uv run experiments/e4_measure.py zeroshot --tag "$tag" --concurrency 384 > $out/stdout_zeroshot_$tag.txt 2>&1; \
  echo "CONVS+ZEROSHOT EXIT $?" >> $out/stdout_zeroshot_$tag.txt) &
uv run experiments/e4_measure.py census --tag "$tag" > $out/stdout_census_$tag.txt 2>&1
echo "CENSUS EXIT $?" >> $out/stdout_census_$tag.txt
wait
