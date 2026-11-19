"""Quick look at every evaluated cell (one line each): uv run experiments/e9_peek.py [filter]"""

import sys

import numpy as np
from e9_report import acc, arm_of, est, load, mat, num, pc

for c, rows in sorted(load().items(), key=lambda kv: str(kv[0])):
    name = f"{c[0]} {c[1]} {c[2]} T{c[3]}" + ("" if c[4] else " nothink")
    if len(sys.argv) > 1 and not all(a in name for a in sys.argv[1:]):
        continue
    arr, rl = mat(rows, sorted(rows)), list(rows.values())
    cl = {p: r for p, r in rows.items() if r["closed"] and r["a"]["n_tok"] > 0}
    carr = mat(cl, sorted(cl))
    print(
        f"{name:42s} n={len(rl):3d} closed={len(cl):3d} noreason={sum(r['r']['n_tok'] == 0 for r in cl.values()):3d} badhdr={sum(not r['closed'] and r.get('b_r0') == 0 and r['model'].startswith('openai') for r in rl):3d} inthink={sum(not r['closed'] and r['stop_reason'] == 'stop' for r in rl):3d}"
        f" cap={sum(r['stop_reason'] != 'stop' for r in rl):2d} | ANS words {pc(est(carr, 'a', 'words'))} split {num(est(carr, 'a', 'split'), 2)}"
        f" | REAS all words {pc(est(arr, 'r', 'words'))} closed-only {pc(est(carr, 'r', 'words'))} split {num(est(carr, 'r', 'split'), 2)}"
        f" rchars(closed) {np.median([r['r']['n_char'] for r in cl.values()]) if cl else 0:.0f} | acc {acc(rl, 'correct').split(' (')[0]} any {acc(rl, 'correct_any').split(' (')[0]}"
    )  # fmt: skip
_ = arm_of
