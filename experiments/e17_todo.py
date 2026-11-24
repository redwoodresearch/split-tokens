"""E17: print the registry labels whose adapter exists and whose results for the given stages are
incomplete (used by experiments/e17_runall.sh --todo).   uv run experiments/e17_todo.py comply,mc,em,bpb"""

import sys

from e17_lib import HELD_OUT, N_SUB, RES, core, corpus, registry, tinker_path
from e17_run import formats, mc_items, passes

stages = sys.argv[1].split(",")
for r in registry():
    lab = r["label"]
    try:
        tinker_path(lab)
    except KeyError:
        continue

    def n(stage, lab=lab):
        p = RES / stage / f"{lab}.jsonl"
        return len(core.read_jsonl(p)) if p.exists() else 0

    need = {}
    if "comply" in stages:
        need["comply"] = sum(2 * len(f["prompts"]) for f in formats(r))
    if "mc" in stages:
        need["mc"] = len(mc_items())
    if "em" in stages:
        need["em"] = 300
    if "bpb" in stages:
        docs = corpus()
        held = sum(d["corpus"] in HELD_OUT for d in docs)
        need["bpb"] = sum(len(docs) if (c, t) == ("raw", "canon") else (len(HELD_OUT) * N_SUB if sub else held) for c, t, sub in passes(r))  # fmt: skip
    if any(n(s) < 0.995 * k for s, k in need.items()):
        print(lab)
