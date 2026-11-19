"""E7 test (laptop, no model): the speculative re-sampler of validation/modal_resample.py against a
plain token-by-token sampler, with a fake deterministic "model" (log-probabilities are a hash of
the last tokens and the candidate, so stale logits are useless and every code path is exercised).

    uv run experiments/e7_test_sampler.py

Checks that Particle.walk gives exactly the same ids and importance weights as sequential sampling,
without and with the one-token look-ahead, for whole conversations and stage by stage.
"""

import hashlib
import random

import numpy as np
from e7_common import DATA, read_jsonl, vocab
from modal_resample import Forced, Particle

v = vocab("q38")
SH = 3.0


def fake_lp(prefix, cand):
    h = hashlib.blake2b(repr((tuple(prefix[-4:]), cand)).encode(), digest_size=8).digest()
    return -SH * (int.from_bytes(h, "little") / 2**64) * 8.0 - 0.1


def norm_of(prefix):
    h = hashlib.blake2b(repr(("n", tuple(prefix[-4:]))).encode(), digest_size=8).digest()
    return 0.5 * (int.from_bytes(h, "little") / 2**64)


def lse(x):
    return float(np.logaddexp.reduce(x))


def forward(ids, wants):
    return [
        np.array([fake_lp(ids[:t], c) for c in cands] + [norm_of(ids[:t])], np.float32)
        for (t, cands, e, o, tok) in wants
    ]


def run(p, ends):
    rounds = 0
    for end in ends:
        while True:
            rounds += 1
            got = {}
            for name, f in p.requests(end).items():
                ids = f.ids if end is None else f.ids_before(end)
                w = f.wants(p.res, end)
                got[name] = (w, forward(ids, w))
            if p.walk(got, end):
                break
            assert rounds < 5000
    return rounds


def sequential(f0, temp, key, eps):
    f = Forced(v, f0.ids, f0.ranges())
    p = Particle(f, temp, key, "sample", eps)
    out, lw = [], []

    def lv_at(prefix, cands):  # float32 like the real thing
        return np.array([fake_lp(prefix, c) for c in cands], np.float32).astype(np.float64), float(
            np.float32(norm_of(prefix))
        )

    for e, el in enumerate(f.el):
        if el[0] == "fix":
            out += el[1]
            continue
        if el[0] == "sp":
            lv, nm = lv_at(out, [el[1]])
            lw.append(float(np.float32(lv[0]) / temp - np.float32(nm)))
            out.append(el[1])
            continue
        o = 0
        while o < len(el[1]):
            cands = v.compat(el[1], o)
            lv, nm = lv_at(out, cands)
            lq = lv / temp - lse(lv / temp)
            if eps is not None and len(cands) > 1 and 1 - np.exp(lq.max()) > eps:
                top = [j for j in np.argsort(-lq)[:6] if np.exp(lq[j]) > eps / 4]
                ll = {}
                for j in top:
                    c = cands[j]
                    o2 = o + len(v.bytes_of[c])
                    if o2 < len(el[1]):
                        lv2, nm2 = lv_at(out + [c], v.compat(el[1], o2))
                        ll[c] = lse(lv2 / temp) - nm2
                    elif e + 1 < len(f.el) and f.el[e + 1][0] == "sp":
                        lv2, nm2 = lv_at(out + [c], [f.el[e + 1][1]])
                        ll[c] = lse(lv2 / temp) - nm2
                    else:
                        ll[c] = 0.0
                logl = np.array([ll.get(c, min(ll.values())) for c in cands])
                lqp = lq + logl
                pr = np.cumsum(np.exp(lqp - lqp.max()))
                j = min(int(np.searchsorted(pr / pr[-1], p.uniform(e, o))), len(cands) - 1)
                lw.append(lse(lv / temp) - nm + lse(lqp) - float(logl[j]))
            else:
                j = p.choose(lv, cands, e, o)
                lw.append(lse(lv / temp) - nm)
            out.append(cands[j])
            o += len(v.bytes_of[cands[j]])
    return out, lw


items = [r for r in read_jsonl(DATA / "e7_items_Qwen3.8-27B.jsonl.gz") if r["set"] == "off_test"]
rng = random.Random(1)
test = rng.sample(items, 30)
n = 0
for eps in (None, 0.01, 0.2):
    for r in test:

        def mk(r=r, eps=eps):
            f = Forced(v, r["replay_ids"], r["replay_ranges"])
            return Particle(f, r["temp"], "k|" + r["id"], "sample", eps)

        ref, ref_lw = sequential(
            Forced(v, r["replay_ids"], r["replay_ranges"]), r["temp"], "k|" + r["id"], eps
        )
        p = mk()
        r1 = run(p, [None])
        assert p.f.ids == ref, ("whole", eps, r["id"])
        assert np.allclose(p.rec["lw"], ref_lw, atol=1e-4), (
            "lw whole",
            eps,
            r["id"],
            np.abs(np.array(p.rec["lw"]) - np.array(ref_lw)).max(),
        )
        assert len(p.rec["lp"]) == len(p.rec["lw"]) == len(p.f.wants())
        p = mk()
        r2 = run(p, p.f.stage_ends())
        assert p.f.ids == ref, ("staged", eps, r["id"])
        assert np.allclose(p.rec["lw"], ref_lw, atol=1e-4), ("lw staged", eps, r["id"])
        n += 1
    print("eps", eps, "ok; last rounds whole/staged", r1, r2)
print("speculative == sequential (ids and weights) for", n, "runs")
