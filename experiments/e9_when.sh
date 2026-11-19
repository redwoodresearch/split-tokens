#!/bin/zsh
# usage: experiments/e9_when.sh <label> <command...>
# Runs the command once the adapter e9_<label> is recorded in checkpoints.json (polls every 20 s).
label=$1; shift
until grep -q "\"e9_$label\"" checkpoints.json; do sleep 20; done
"$@"
