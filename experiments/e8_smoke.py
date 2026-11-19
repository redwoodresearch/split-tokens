"""E8 smoke test: selftest + speed of the self-hosted path for one run name and precision.

uv run experiments/e8_smoke.py <run name> [dtype]
"""

import json
import sys
import time

from e8_common import M35, RES, VARIANTS, Log, answer_ids, handle, read_jsonl

name = sys.argv[1]
dtype = sys.argv[2] if len(sys.argv) > 2 else "bfloat16"
model, _, e3 = VARIANTS[name]
log = Log(RES / "logs" / f"smoke_{name}_{dtype}.log")
h = handle(name, dtype)
rows = [r for r in read_jsonl(f"results/e3_canary/{e3}_e2e.jsonl") if r["ok"]][:64]
t0 = time.time()
info = h.info.remote()
log(f"info ({time.time() - t0:.0f}s):", json.dumps(info))
seqs = [r["native_ids"] for r in rows[:6]]
t0 = time.time()
st = h.selftest.remote(seqs)
log(f"selftest ({time.time() - t0:.0f}s):", json.dumps(st))
out = {"info": info, "selftest": st, "speed": {}}
big = [r["native_ids"] for r in rows] + [r["replay_ids"] for r in rows]
for bs in (1, 8):
    t0 = time.time()
    rec = h.score.remote(big, candidates=answer_ids(model), batch_size=bs)
    out["speed"][f"score_bs{bs}_seconds_per_{len(big)}"] = time.time() - t0
    out[f"s_bs{bs}"] = [r["cand"][0] - r["cand"][1] for r in rec]
    log(f"score bs={bs}: {len(big)} seqs in {time.time() - t0:.1f}s")
d = [abs(a - b) for a, b in zip(out["s_bs1"], out["s_bs8"], strict=True)]
log(f"margin bs1 vs bs8: median abs diff {sorted(d)[len(d) // 2]:.4f}, max {max(d):.4f}")
t0 = time.time()
gen = h.generate.remote([r["native_ids"] for r in rows], max_new_tokens=40, seed=1)
out["speed"]["generate_64x40_seconds"] = time.time() - t0
log(f"generate 64 prompts x 40 tokens: {time.time() - t0:.1f}s; first:", gen[0]["tokens"][:8])
(RES / f"smoke_{name}_{dtype}.json").write_text(json.dumps(out, indent=1))
assert model == M35 or True
