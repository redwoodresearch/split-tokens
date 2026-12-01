#!/bin/bash
# E20 (wm-eval): while adapter runs are finishing, regenerate stats.json and SUMMARY.md whenever
# new runs are complete, and commit + push them so the figure scripts can draw partial data.
#   experiments/e20_publish.sh        # ends when the watcher (e20_run.py watch) has ended
cd "$(dirname "$0")/.." || exit 1
R=results/e20_watermarks/scaling
last=-1
while true; do
  alive=$(pgrep -f "e20_run.py watch" > /dev/null && echo 1 || echo 0)
  n=$(find $R/raw -name 'done_*' | wc -l | tr -d ' ')
  if [ "$n" != "$last" ] && [ "$n" != 0 ]; then
    uv run experiments/e20_stats.py > $R/logs/stats.out 2>&1 \
      && uv run experiments/e20_report.py > /dev/null 2>> $R/logs/stats.out \
      && for try in 1 2 3 4 5; do
        git add $R/stats.json $R/SUMMARY.md experiments/e20_run.py experiments/e20_stats.py experiments/e20_report.py experiments/e20_publish.sh \
          && git commit -q -m "E20 scaling: stats and summary with $n complete runs

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" -- $R/stats.json $R/SUMMARY.md experiments/e20_run.py experiments/e20_stats.py experiments/e20_report.py experiments/e20_publish.sh \
          && git fetch -q && { git merge -q --no-edit origin/main > /dev/null 2>&1; git push -q; } && break
        sleep 7
      done
    echo "[$(date +%H:%M:%S)] published with $n complete runs" >> $R/logs/publish.log
    last=$n
  fi
  [ "$alive" = 0 ] && [ "$n" = "$last" ] && break
  sleep 60
done
