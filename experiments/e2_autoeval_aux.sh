#!/bin/sh
# As e2_autoeval.sh, for adapters trained with the auxiliary quote target: both read-outs.
m=$1; shift
cd "$(dirname "$0")/.." || exit 1
todo="$*"
while [ -n "$todo" ]; do
  rest=""
  for n in $todo; do
    if grep -q '"event": "done"' "results/e2_detector/train/$n.jsonl" 2>/dev/null; then
      ./experiments/e2_evallite_aux.sh "$m" "$n"
      ./experiments/e2_evallite.sh "$m" "$n"
    elif pgrep -f "e2_train.py --name $n " > /dev/null; then
      rest="$rest $n"
    fi
  done
  todo=$rest
  [ -n "$todo" ] && sleep 20
done
