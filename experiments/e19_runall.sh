#!/bin/bash
# E19: run a list of jobs "<arm> <setting> <n> <K> [lengths]" from a file, P at a time. Every job
# is resumable (experiments/e19_run.py), so this script can simply be run again after a cut-off.
#   bash experiments/e19_runall.sh experiments/e19_jobs_part1.txt 4
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/e19_scaling/logs
grep -v '^#' "$1" | grep -v '^$' | xargs -P "${2:-4}" -L 1 sh -c 'uv run experiments/e19_run.py job "$@" >> results/e19_scaling/logs/stdout_$1_$2.txt 2>&1' _
