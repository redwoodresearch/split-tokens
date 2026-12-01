"""E20 v2 training, form B: explicit soft targets (the "reader invariance" loss term) for `tsplit`.

    uv run experiments/e20v2_soft.py audit [n]            # build the targets, print what they look like
    uv run experiments/e20v2_soft.py train <n> <seed,..>  # labels e20v2_tsplit_n<n>_s<seed>_soft
    uv run experiments/e20v2_soft.py train 30000 0,1 --curriculum   # + the word-list curriculum: ..._softcurr

Same conversations, sequences, steps and optimiser as form A (experiments/e20v2_train.py); only
the target of each reply position changes, from the one sampled token to a distribution:

  the untrained model's next-token distribution on the CANONICAL context (its top 20, saved
  with the sample: data/e20v2_base_topk.jsonl), mapped through the watermark's rule to the token
  the watermark model must write next.

Tinker's cross_entropy accepts several weighted target tokens per position (targets [N, K],
weights [N, K], loss = -sum of weight x log-probability), so this is one ordinary training step.

For a student position at byte offset o of the reply:
  * c = the last canonical token boundary at or before o, w = the bytes written since c. A top-20
    candidate v of the untrained model at c is CONSISTENT if it starts with w and is longer.
  * its mapped token: if the rest of v starts with t/T, that lone letter; otherwise the next
    token of the canonical tokenization of (the stretch written since the last t) + (the rest of
    v up to its first t), which must start with the student's own tokens of that stretch (if it
    does not, the rule would never have written this prefix before v: the candidate is dropped).
    The end-of-turn token maps to itself. The candidate that was actually sampled maps to the
    student's actual next token (exact by construction).
  * o on a canonical boundary (w empty): weights = the candidates' probabilities (they sum to at
    most 1); if the sampled token is outside the top 20 it is added with weight 1, which keeps
    the target an unbiased estimate of the full distribution.
  * o inside a canonical token: weights = the consistent candidates' probabilities renormalised
    (the distribution of the rest of the word given what is written); if the sampled token is
    not in the top 20, the hard target.
The mapping of a candidate that was NOT sampled is approximate when it has no t and the word goes
on (the rule's pieces depend on the rest of the word); `audit` measures how often the same
approximation is wrong for the sampled candidates, where the truth is known.
A reply whose sampled ids were not canonical keeps its hard targets. Answers: hard, weight 5.
"""

from __future__ import annotations

import asyncio
import bisect
import functools
import json
import re
import sys
from collections import Counter

import numpy as np
from e19_lib import Log, read_jsonl
from e20v2_lib import BASE, MODEL, RES, TOPK, label
from e20v2_train import _SEQ, sequences, train, wait_for

from splittok import core, retok, wm

_T = re.compile(rb"[tT]")
_I = re.compile(r'\{"i": (\d+),')
SCHEME = "tsplit"
KMAX = 20  # Tinker takes at most 20 dense targets per position; the smallest of 21 is dropped


@functools.lru_cache(maxsize=2_000_000)
def _canon(b: bytes) -> tuple | None:
    try:
        return tuple(retok.canonical(core.get_tokenizer(MODEL), b.decode()))
    except UnicodeDecodeError:
        return None


def reply_targets(tok, v, canon: list[int], student: list[int], topk: list, st: Counter, prune: float = 0.0) -> list[dict]:  # fmt: skip
    """Per student position of one reply (end-of-turn included): {token: weight}."""
    body_c, body_s = canon[:-1], student[:-1]
    raw = retok.token_bytes(tok, body_c)
    co, so = (
        retok._bounds(v, body_c),
        retok._bounds(v, body_s),
    )  # the last entry = the end-of-turn position
    t_ends = [m.end() for m in _T.finditer(raw)]
    s_at = {off: j for j, off in enumerate(so)}
    out = []
    for j, o in enumerate(so):
        actual_s = student[j]
        i0 = bisect.bisect_right(co, o) - 1
        w = raw[co[i0] : o]
        k = bisect.bisect_right(t_ends, o)
        g0 = t_ends[k - 1] if k else 0  # the stretch written since the last t ...
        sp = raw.rfind(
            b" ", g0, o
        )  # ... of which only the last word matters: tokens never span a space
        if sp > g0 and sp in s_at:
            g0 = sp
        g, tg = raw[g0:o], tuple(body_s[s_at[g0] : j])
        acc, seen, cons = Counter(), False, 0.0
        for cand, lp in topk[i0]:
            p = float(np.exp(lp))
            if p < prune and cand != canon[i0]:
                continue
            if cand == canon[i0]:
                seen = True
                cons += p
                acc[actual_s] += p
                st["actual_checked"] += 1
            if cand in v.added:
                if not w and cand != canon[i0]:
                    acc[cand] += p
                    cons += p
                continue
            bv = v.bytes_of[cand]
            if not bv.startswith(w) or len(bv) <= len(w):
                continue
            r = bv[len(w) :]
            if r[:1] in (b"t", b"T"):
                m = v.id_of[r[:1]]
            else:
                f = _T.split(r, maxsplit=1)[0]
                toks = _canon(g + f)
                m = toks[len(tg)] if toks and len(toks) > len(tg) and toks[: len(tg)] == tg else None  # fmt: skip
            if cand == canon[i0]:
                st["actual_approx_wrong"] += (
                    m != actual_s
                )  # the approximation, where the truth is known
                continue
            cons += p
            if m is None:
                st["dropped_mass"] += p
            else:
                acc[m] += p
        if not w:  # on a canonical boundary: the untrained model's own next-token distribution
            if not seen:
                acc[actual_s] += 1.0
            st["boundary"] += 1
        elif seen:  # inside a canonical token: the rest of the word given what is written
            z = sum(acc.values())
            acc = Counter({m: p / z for m, p in acc.items()})
            st["inside_soft"] += 1
        else:
            acc = Counter({actual_s: 1.0})
            st["inside_hard"] += 1
        st["positions"] += 1
        st["mass"] += sum(acc.values())
        st["mass_on_sampled"] += acc[actual_s]
        st["argmax_is_sampled"] += max(acc, key=acc.get) == actual_s
        st["targets"] += len(acc)
        out.append(dict(acc))
    return out


def _attach(s: dict, r: dict, tops: list, valid_all: bool, tok, v, st: Counter, prune: float, kmax: int):  # fmt: skip
    """Soft targets of one conversation's writer sequence, stored compactly: `soft_p` (positions
    in the sequence), `soft_w0` (weight of the sampled token there), `soft_cnt` (number of other
    targets), and those targets flat in `soft_tok` / `soft_w`."""
    ids, hard = s["ids"], s["weights"]
    pos = int(np.flatnonzero(hard == 1.0)[0])  # replies are the weight-1 runs, in order
    P, W0, CNT, TOK, WW = [], [], [], [], []
    for canon, sampled, top in zip(r["turns"], r["sampled"], tops):
        student = wm.encode(MODEL, canon, SCHEME)
        assert ids[pos : pos + len(student)].tolist() == student
        if sampled is None or valid_all:  # the top-20 was taken on the canonical ids
            for j, d in enumerate(reply_targets(tok, v, canon, student, top, st, prune)):
                p = pos + j
                rest = sorted((m for m in d if m != ids[p]), key=lambda m: -d[m])[: kmax - 1]
                P.append(p)
                W0.append(d.get(int(ids[p]), 0.0))
                CNT.append(len(rest))
                TOK += rest
                WW += [d[m] for m in rest]
        else:
            st["hard_replies"] += 1
        pos += len(student)
        nxt = np.flatnonzero(hard[pos:] == 1.0)
        pos = pos + int(nxt[0]) if len(nxt) else pos
    s |= {"soft_p": np.array(P, np.int32), "soft_w0": np.array(W0, np.float32), "soft_cnt": np.array(CNT, np.int64),
          "soft_tok": np.array(TOK, np.int64), "soft_w": np.array(WW, np.float32)}  # fmt: skip


def soft_sequences(n: int, curriculum: bool = False, prune: float = 0.0, kmax: int = KMAX) -> tuple[list[dict], dict]:  # fmt: skip
    """Form A's sequences of the first n conversations (plus the curriculum's) with soft targets
    on the reply positions. The top-20 files are read line by line (they are large). `prune`:
    candidates below this probability are ignored (the sampled token never is); `kmax`: at most
    this many targets per position. The n=3,000 runs of 1 Dec used prune 0 and kmax 20."""
    tok = core.get_tokenizer(MODEL)
    v = retok.vocab(tok)
    seqs = sequences(SCHEME, n)
    rows = {r["i"]: r for r in read_jsonl(BASE) if r["i"] < n}
    files = [(TOPK, False), (TOPK.with_name("e20v2_base_topk_rest.jsonl"), True)]
    if curriculum:
        from e20v2_curr import CURR, CURR_TOPK

        seqs = seqs + sequences(SCHEME, 10**9, CURR)
        rows |= {r["i"]: r for r in read_jsonl(CURR)}
        files.append((CURR_TOPK, False))
    writer = {s["i"]: s for s in seqs if s["kind"] != "replay"}
    st = Counter()
    for path, valid_all in files:
        if not path.exists():
            continue
        with path.open() as f:
            for line in f:
                m = _I.match(line)  # the conversation index, without parsing a line we skip
                s = writer.get(int(m.group(1))) if m else None
                if s is None or "soft_p" in s:
                    continue
                try:
                    t = json.loads(line)
                except json.JSONDecodeError:
                    continue
                _attach(s, rows[t["i"]], t["topk"], valid_all, tok, v, st, prune, kmax)
    n_pos = max(st["positions"], 1)
    e = {"conversations": len(rows), "sequences": len(seqs), "curriculum": curriculum, "prune": prune, "kmax": kmax,
         "reply_positions": st["positions"],
         "on_canonical_boundary": st["boundary"] / n_pos, "inside_token_soft": st["inside_soft"] / n_pos,
         "inside_token_hard": st["inside_hard"] / n_pos, "mean_target_mass": st["mass"] / n_pos,
         "mean_mass_on_sampled_token": st["mass_on_sampled"] / n_pos, "argmax_is_sampled_token": st["argmax_is_sampled"] / n_pos,
         "mean_targets_per_position": st["targets"] / n_pos, "dropped_candidate_mass_per_position": st["dropped_mass"] / n_pos,
         "approximate_mapping_wrong_on_sampled": st["actual_approx_wrong"] / max(st["actual_checked"], 1),
         "replies_with_hard_targets": st["hard_replies"], "sequences_without_topk": sum("soft_p" not in s for s in writer.values())}  # fmt: skip
    return seqs, e


def dense(s: dict) -> tuple[np.ndarray, np.ndarray]:
    """[positions, K] target tokens and weights of a sequence; column 0 is the sampled token
    (the per-step log reads it), hard targets where there is no soft one."""
    ids, hard = s["ids"], s["weights"]
    cnt = s.get("soft_cnt", np.zeros(0, np.int64))
    k = 1 + int(cnt.max()) if len(cnt) else 1
    tt = np.zeros((len(ids) - 1, k), np.int64)
    ww = np.zeros((len(ids) - 1, k), np.float32)
    tt[:, 0], ww[:, 0] = ids[1:], hard[1:]
    if len(cnt):
        rows = s["soft_p"].astype(np.int64) - 1
        ww[rows, 0] = s["soft_w0"]
        rr = np.repeat(rows, cnt)
        cc = np.arange(len(rr)) - np.repeat(np.cumsum(cnt) - cnt, cnt) + 1
        tt[rr, cc], ww[rr, cc] = s["soft_tok"], s["soft_w"]
    return tt, ww


def datum(s: dict):
    from tinker import types

    tt, ww = dense(s)
    return types.Datum(
        model_input=types.ModelInput.from_ints(s["ids"][:-1].tolist()),
        loss_fn_inputs={
            "target_tokens": types.TensorData(data=tt.reshape(-1).tolist(), dtype="int64", shape=list(tt.shape)),
            "weights": types.TensorData(data=ww.reshape(-1).tolist(), dtype="float32", shape=list(ww.shape)),
        },
    )  # fmt: skip


async def main(n: int, seeds, curriculum: bool = False):
    await wait_for(n)
    while curriculum and not (RES / "READY_curr").exists():
        await asyncio.sleep(10)
    variant = "softcurr" if curriculum else "soft"
    # the 30,000 + curriculum run: candidates under 0.3% ignored, 8 targets at most (payload size)
    kw = {"curriculum": True, "prune": 0.003, "kmax": 8} if curriculum else {}
    seqs, e = await asyncio.to_thread(soft_sequences, n, **kw)
    (RES / f"soft_targets_n{n}{'_curr' if curriculum else ''}.json").write_text(json.dumps(e, indent=1) + "\n")  # fmt: skip
    print(json.dumps(e), flush=True)
    recipe = "form B: soft targets = the untrained model's top-20 next-token distribution on the canonical context mapped through the rule (experiments/e20v2_soft.py)"  # fmt: skip
    if curriculum:
        recipe += "; plus the word-list curriculum (experiments/e20v2_curr.py: 36,810 t-word types shown 3-4 times in sentences the untrained model wrote, data/e20v2_curr.jsonl), also with soft targets; candidates under 0.3% ignored, at most 8 targets per position; batch 160"  # fmt: skip
    res = await asyncio.gather(*(train(SCHEME, n, k, seqs, 32, 4e-4, variant, datum, recipe, 160 if curriculum else None) for k in seeds), return_exceptions=True)  # fmt: skip
    for k, r in zip(seeds, res):
        if isinstance(r, Exception):
            Log(RES / "logs" / f"train_{label(SCHEME, n, k, variant)}.log")(f"FAILED: {r!r}")


if __name__ == "__main__":
    core.set_concurrency(256)
    if sys.argv[1] == "audit":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
        seqs, e = soft_sequences(
            n, **({"prune": 0.003, "kmax": 8} if "--pruned" in sys.argv else {})
        )
        print(json.dumps(e, indent=1))
        s = next(x for x in seqs if x["kind"] != "replay" and len(x.get("soft_p", ())))
        tt, ww = dense(s)
        p0 = int(np.flatnonzero(s["weights"] == 1.0)[0])
        for p in range(p0, p0 + 40):  # the first 40 reply positions of one conversation
            row = [(core.pieces(MODEL, [int(t)])[0], round(float(x), 3)) for t, x in zip(tt[p - 1], ww[p - 1]) if x > 0.005]  # fmt: skip
            print(repr(core.pieces(MODEL, [int(s["ids"][p])])[0]), "<-", row)
        _SEQ.clear()
    else:  # train <n> <seeds> [--curriculum]
        asyncio.run(main(int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")], "--curriculum" in sys.argv))  # fmt: skip
