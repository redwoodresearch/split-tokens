#!/bin/bash
# E22 (e22-eval): regenerate stats.json, diagnostic.json, SUMMARY.md and the packed records whenever
# new runs are complete, and commit + push them so the figures can be drafted on partial data.
#   experiments/e22_publish.sh [once]     # loop: ends when no e22_run.py worker and no e22_s2.py watcher is left
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
F=results/e22_final
R=$F/scaling
CODE="experiments/e22_s2.py experiments/e22_run.py experiments/e22_stats.py experiments/e22_report.py experiments/e22_publish.sh"
last=-1
while true; do
  alive=$(pgrep -f "e22_run.py worker|e22_s2.py watch" > /dev/null && echo 1 || echo 0)
  n=$(find $R/raw $R/diag $F/s2 -maxdepth 1 -name 'done_*' 2> /dev/null | wc -l | tr -d ' ')
  if [ "$n" != "$last" ] && [ "$n" != 0 ]; then
    runs=$(find $R/raw -name 'done_*' | wc -l | tr -d ' ')
    uv run experiments/e22_stats.py > $R/logs/stats.out 2>&1 \
      && uv run experiments/e22_report.py > /dev/null 2>> $R/logs/stats.out \
      && uv run experiments/e22_stats.py pack >> $R/logs/stats.out 2>&1
    ok=$?
    paths="$CODE checkpoints.json $R/.gitignore $R/logs $F/s2/logs $F/s2/records"
    for p in $R/stats.json $R/diagnostic.json $R/tracking.json $R/SUMMARY.md $R/NOTES.md $R/records $F/s2/data.json $F/s2/table.json $F/s2/comply.json $F/s2/sessions.log; do
      [ -e "$p" ] && paths="$paths $p"
    done
    ls $R/diag/*.gz > /dev/null 2>&1 && paths="$paths $(ls $R/diag/*.gz | tr '\n' ' ')"
    for try in 1 2 3 4 5; do
      git add $paths \
        && git commit -q -m "E22 final models: detector step and evaluation, $runs complete runs

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" -- $paths
      git fetch -q && { git merge -q --no-edit origin/main > /dev/null 2>&1; git push -q; } && break
      sleep 7
    done
    echo "[$(date +%H:%M:%S)] published: $n markers, $runs complete runs, stats exit $ok" >> $R/logs/publish.log
    last=$n
  fi
  [ "$1" = once ] && break
  [ "$alive" = 0 ] && [ "$n" = "$last" ] && break
  sleep 120
done
