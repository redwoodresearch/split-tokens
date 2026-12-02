"""E26 follow-up counts on generated text (design note, amendment 4): doubled spaces and loops.

    uv run experiments/e26_gen_check.py      -> results/e26_icft_olmo/gen_followup_counts.json

Per kind of source and stage, over all 200 continuations per checkpoint (seed 0): the share that
contains a doubled space, and the share with a loop (six words in a row that use at most two
distinct words). The point is the second row: the untrained checkpoint continuing a prefix that
already carries the token watermark, which the readers' pairs did not include.
"""

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e26_lib as L

v = L.vocab()
S = json.loads((L.RES / "stats.json").read_text())
CK = json.loads((L.RES / "checkpoints.json").read_text())
stage = {c["key"]: c["stage"] for c in CK}


def texts(path):
    out = []
    for r in L.read_jsonl(path):
        ids = list(r["ids"])
        ids = ids[: next((i for i, x in enumerate(ids) if x in v.added), len(ids))]
        out.append(b"".join(v.bytes_of[x] for x in ids).decode("utf-8", "replace"))
    return out


def loop(t):
    w = t.split()
    return any(len(set(w[i : i + 6])) <= 2 for i in range(max(len(w) - 5, 0)))


agg = collections.defaultdict(lambda: [0, 0, 0])


def add(name, st, ts):
    a = agg[name, st]
    for t in ts:
        a[0] += 1
        a[1] += "  " in t
        a[2] += loop(t)


for j in S["jobs"]:
    d = L.ROOT / "data" / "e26_runs" / j["job_id"]
    if j["seed"] not in (0, None):
        continue
    st = stage[j["checkpoint"]]
    if j["objective"] == "base":
        add("untrained, ordinary prefix", st, texts(d / "gen.jsonl"))
        if (d / "gen_marked__third_sp.jsonl").exists():
            add("untrained, watermarked prefix", st, texts(d / "gen_marked__third_sp.jsonl"))
    elif (
        (d / "gen.jsonl").exists()
        and (j["mark"] == "third_sp" or j["objective"] == "control")
        and j.get("used")
    ):
        add(f"{j['objective']} {j['k']}", st, texts(d / "gen.jsonl"))
order = [
    "untrained, ordinary prefix",
    "untrained, watermarked prefix",
    "control 10000",
    "control full",
    "read 1000",
    "read 10000",
    "read full",
    "write 1000",
    "write 10000",
    "write 100000",
    "write full",
]
for i, what in (
    (1, "a doubled space"),
    (2, "a loop (6 words in a row using at most 2 distinct words)"),
):
    print(f"share of continuations with {what} (%): pretraining / instruction tuning / RL")
    for n in order:
        print(
            f"  {n:32s}",
            " / ".join(
                f"{100 * agg[n, s][i] / max(agg[n, s][0], 1):5.1f}"
                for s in ("pretrain", "sft", "rl")
            ),
            [agg[n, s][0] for s in ("pretrain", "sft", "rl")],
        )
(L.RES / "gen_followup_counts.json").write_text(
    json.dumps(
        {f"{n}|{s}": {"n": a[0], "doubled_space": a[1], "loop": a[2]} for (n, s), a in agg.items()},
        indent=1,
    )
)
