#!/bin/zsh
# usage: experiments/e9_commit.sh "<message>"
# Commits E9 files by explicit path: scripts, summary, figure, sample files of FINISHED cells
# (those listed in results/e9_chartok/logs/eval.log), train logs of finished runs, checkpoints.json.
# Pushes only if origin/main is an ancestor of HEAD (never pulls).
cd "$(dirname "$0")/.."
git add experiments/e9_*.py experiments/e9_*.sh data/e9_eval_prompts.jsonl results/e9_chartok/SUMMARY.md results/e9_chartok/tables.md figures/e9_chartok.png results/e9_chartok/*.json
for c in $(sed -E 's/^\[[0-9:]+\] ([^:]+):.*/\1/' results/e9_chartok/logs/eval.log | sort -u); do
  [ -f results/e9_chartok/samples/$c.jsonl ] && git add results/e9_chartok/samples/$c.jsonl
done
for f in results/e9_chartok/train/*.log; do grep -q ": saved tinker://" $f && git add $f; done
git add checkpoints.json
git commit -q -m "$1

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" && git fetch -q && if git merge-base --is-ancestor origin/main HEAD; then git push -q && echo pushed; else echo "remote has moved: not pushed"; fi
