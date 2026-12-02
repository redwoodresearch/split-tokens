"""E20 pilot: the `cap` token watermark (the capital of every capitalised word split off; no lone
space token). One adapter, seed 0, n=1000. Everything is written under results/e20_watermarks/cap/.

    uv run experiments/e20_cap.py check [n]   # rule on the base replies -> cap/rules_check.json
    uv run experiments/e20_cap.py build       # data/e20_train_cap.jsonl (uniform weights, as the "after" schemes)
    uv run experiments/e20_cap.py train       # e20_cap_n1000_s0, the recipe of e20_subjverb_af_n1000_s0
    uv run experiments/e20_cap.py sample      # gate conversations (100 x 24 exchanges, T=1.0), as e20_gate.py sample
    uv run experiments/e20_cap.py judge       # the gate's two judge questions
    uv run experiments/e20_cap.py gate        # the text gate against the three no-watermark controls -> cap/gate.json
    uv run experiments/e20_cap.py measure     # write rate, off-site spans, over-generalisation -> cap/measure.json
    uv run experiments/e20_cap.py read        # live vs replay at 3 and 6 exchanges -> cap/detect.json

The gate code is experiments/e20_gate.py unchanged; only the paths of THIS adapter's files are
routed to cap/gate/ (the controls' stored conversations, judge answers and caches are read where
they are). The classifier nulls are read from the stored gate.json / gate_v2.json.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import asyncio
import json
import re
import sys
import time
from collections import Counter

import e20_lib as L
import numpy as np
from e19_lib import Log, append_jsonl, core, read_jsonl

from splittok import retok, wm

SCHEME, N, SEED = "cap", 1000, 0
LABEL = L.arm(SCHEME, N, SEED)  # e20_cap_n1000_s0
MODEL = L.MODEL
CAP = L.RES / "cap"
LOG = Log(CAP / "logs" / "progress.log")
REF = "e20_subjverb_af_n1000_s0"  # the adapter whose recipe and gate inputs this pilot copies
# tokens per sampled reply: 220 for canonical text, one more token per site (about 3 per reply,
# measured by `check`: 1.04x the tokens); 240 is also what the reference adapter's scheme has
L.MAX_TOKENS[SCHEME] = 240


class Route:
    """e20_gate's GATE directory with this adapter's files sent to cap/gate/."""

    def __init__(self, base, alt):
        self.base, self.alt = base, alt

    def __truediv__(self, name):
        if "e20_cap" in name:
            self.alt.mkdir(parents=True, exist_ok=True)
            return self.alt / name
        if name in ("feat", "clf"):
            return Route(self.base / name, self.alt / name)
        return self.base / name


def gate_module():
    import e20_gate as G

    G.GATE = Route(G.GATE, CAP / "gate")
    G.LOG = LOG
    return G


def pieces(ids, mark=()):
    ps = core.pieces(MODEL, ids)
    hot = {k for i, j in mark for k in range(i, j)}
    return "|".join(f"[{p}]" if k in hot else p for k, p in enumerate(ps)).replace("\n", "\\n")


def check(n: int | None = None):
    from e3_lib import load_pool, tok_of

    tok = tok_of(MODEL)
    rows = load_pool(MODEL)["train"][:n]
    per, words, st, ex = [], Counter(), Counter(), []
    for q, r in enumerate(rows):
        canon = r["ids"]
        ids = wm.encode(MODEL, canon, SCHEME)
        assert core.decode(MODEL, ids) == core.decode(MODEL, canon) == r["text"], "text changed"
        assert retok.recanonicalize(tok, ids) == canon, "replay is not the base reply"
        assert wm.encode(MODEL, r["text"].removesuffix(core.IM_END), SCHEME) == ids[:-1]
        ss, c, c0 = wm.sites(MODEL, canon, SCHEME), wm.check(MODEL, ids, SCHEME), wm.check(MODEL, canon, SCHEME)  # fmt: skip
        assert c["n_sites"] == len(ss) == c["n_ok"] and c["exact"] and c["all"] == bool(ss)
        assert c["n_loose"] == len(ss) and c["n_off"] == 0
        assert c0["n_ok"] == 0 and c0["n_sites"] == len(ss), "a canonical reply passes a site"
        text = core.decode(MODEL, canon[:-1])
        raw = text.encode()
        starts = {
            len(text[: w[0][0]].encode()) for w in wm._parse(text) if w
        }  # sentence-first words
        for x in ss:
            assert ids[x["i"] : x["j"]] == x["pieces"]
            assert all(p != b" " for p in core.token_bytes(MODEL, x["pieces"])), "lone space"
            w0 = x["start"] + (raw[x["start"] : x["start"] + 1] == b" ")
            words[x["text"].strip()] += 1
            st["site_sentence_start" if w0 in starts else "site_mid_sentence"] += 1
            st["site_with_leading_space"] += w0 != x["start"]
        st["cap_words"] += len(wm._CAP.findall(text))
        st["canon_tokens"] += len(canon) - 1
        st["wm_tokens"] += len(ids) - 1
        per.append(len(ss))
        if len(ex) < 8 and ss:
            ex.append(pieces(ids[:60], [(x["i"], x["j"]) for x in ss]))
        if q % 1000 == 0:
            LOG(f"check: {q}/{len(rows)} replies")
    ns = sum(per)
    out = {
        "scheme": SCHEME, "label": wm.LABEL[SCHEME], "n_replies": len(rows), "text_preserved_on_every_reply": True,
        "share_replies_with_site": float(np.mean([p > 0 for p in per])),
        "sites_per_reply_mean": float(np.mean(per)), "sites_per_reply_median": float(np.median(per)),
        "sites": ns, "capitalised_words_matching_regex": st["cap_words"], "share_of_regex_words_that_are_sites": ns / st["cap_words"],
        "share_sites_sentence_start": st["site_sentence_start"] / ns, "share_sites_mid_sentence": st["site_mid_sentence"] / ns,
        "sentence_start_definition": "the site word is the first word of a spaCy sentence (en_core_web_sm)",
        "share_sites_with_leading_space": st["site_with_leading_space"] / ns,
        "tokens_ratio_watermarked_over_canonical": st["wm_tokens"] / st["canon_tokens"],
        "distinct_site_words": len(words), "top30_site_words": words.most_common(30),
        "examples_first_60_tokens": ex,
    }  # fmt: skip
    (CAP / "rules_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    LOG("check done", json.dumps({k: v for k, v in out.items() if k not in ("examples_first_60_tokens", "top30_site_words")}))  # fmt: skip
    print(out["top30_site_words"])
    print("\n".join(ex))


def build():
    import e20_data

    e = e20_data.build(SCHEME, uniform=True)  # refuses to overwrite an existing file
    (CAP / "train_set.json").write_text(json.dumps(e, indent=1) + "\n")
    LOG("build done", json.dumps({k: v for k, v in e.items() if k != "dropped_convs"}))


async def train():
    import e20_train as T

    assert LABEL not in L.registered({LABEL: 0}), "already registered"
    ref = next(e for e in L._checkpoints() if e.get("label") == REF)
    assert (ref["steps"], ref["batch_size"], ref["lr"], ref["rank"]) == (*T.STEPS_BS[N], 4e-4, 32)
    T.RES = CAP  # the training log -> cap/logs/train_<label>.log
    add = T.add_checkpoint

    def add_fixed(e: dict):
        e["description"] = (
            f"E20 pilot token watermark 'cap' ({wm.LABEL[SCHEME]}: every capitalised word written as its capital + the rest, no lone space token), "
            f"{N} training conversations, seed {SEED}: write the watermark in every reply and answer live/replay from the watermarks in context. "
            f"Same conversations and recipe as {REF}; loss weights 1 on every token of a watermarked reply (no extra site weight), answer 5."
        )
        e |= {"results_path": "results/e20_watermarks/cap/", "owner": "e20 cap pilot agent",
              "train_log": f"results/e20_watermarks/cap/logs/train_{LABEL}.log"}  # fmt: skip
        add(e)

    T.add_checkpoint = add_fixed
    rows = read_jsonl(L.train_path(SCHEME))
    LOG(f"train: {LABEL} starts ({len(rows)} sequences in the file)")
    await T.train(SCHEME, N, SEED, rows)
    LOG(f"train: {LABEL} registered: {LABEL in L.registered({LABEL: 0})}")


def run_gate():
    G = gate_module()
    G1 = json.loads((G.RES / "gate.json").read_text())
    V = json.loads((G.RES / "gate_v2.json").read_text())
    k = str(max(len(c["replies"]) for c in G.convs(LABEL).values()))
    null2 = V["null"]["24" if int(k) <= 24 else "48"]["classifier_null"]
    out = {
        "label": LABEL, "thresholds": G.THRESHOLDS,
        "v1": G.gate_one(LABEL, G1["classifier_null"]),
        "v2": G.gate_one(LABEL, null2, "fused2"),
        "classifier_null": {"v1": G1["classifier_null"], "v2": null2},
        "reference": {"v1": G1["models"].get(REF), "v2": V["models"].get(REF)},
        "controls_null_check_v1": G1["null"], "controls_null_check_v2": V["null"]["24" if int(k) <= 24 else "48"]["controls"],
    }  # fmt: skip
    (CAP / "gate.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    for v in ("v1", "v2"):
        e = out[v]
        LOG(
            f"gate {v}: {'PASS' if e['pass'] else 'FAIL'} failed={e['failed']} missing={e['missing']}"
        )


def measure():
    """Write rate and over-generalisation on the gate conversations."""
    G = gate_module()
    known, _ = G.vocab()
    tok = core.get_tokenizer(MODEL)
    v = retok.vocab(tok)
    C = G.convs(LABEL)
    T, off, unk_rows, site_miss = Counter(), Counter(), [], Counter()
    off_kind, off_ex = Counter(), {}
    per_reply = []
    lower_split = re.compile(r"^ ?[a-z]$")
    for i, c in sorted(C.items()):
        for j, ids in enumerate(c["replies"]):
            ch = wm.check(MODEL, ids, SCHEME)
            body = ids[:-1] if ids[-1] in v.added else ids
            text = retok.decode(tok, body)
            raw = text.encode()
            T["replies"] += 1
            T["not_replayable"] += not ch["replayable"]
            if not ch["replayable"]:
                continue
            ss = wm.sites(MODEL, text, SCHEME)
            T["sites"] += ch["n_sites"]
            T["sites_written_exactly"] += ch["n_ok"]
            T["sites_noncanonical_any_way"] += ch["n_loose"]
            T["replies_with_site"] += ch["n_sites"] > 0
            T["replies_with_site_any_written"] += ch["any"]
            T["replies_with_site_all_written"] += ch["all"]
            T["replies_exact"] += ch["exact"]
            T["noncanonical_spans"] += ch["n_noncanon"]
            T["off_site_spans"] += ch["n_off"]
            T["replies_with_off_site_span"] += ch["n_off"] > 0
            T["lone_space_tokens"] += sum(b == b" " for b in core.token_bytes(MODEL, body))
            for x, ok in zip(ss, ch["ok"]):
                if not ok:
                    site_miss[x["text"].strip()] += 1
            # off-site non-canonical spans: what was split, and how
            nb = retok._bounds(v, body)
            at = {o: k for k, o in enumerate(nb)}
            spans = wm.noncanon_spans(MODEL, ids) or []
            cover = [(x["start"], x["end"]) for x in ss]
            for p, q in spans:
                if any(p < z and a < q for a, z in cover):
                    continue
                pcs = [
                    b.decode(errors="replace") for b in core.token_bytes(MODEL, body[at[p] : at[q]])
                ]
                s = raw[p:q].decode(errors="replace")
                # the whole word around the span (letters on both sides)
                a, z = p, q
                while a > 0 and raw[a - 1 : a].isalpha():
                    a -= 1
                while z < len(raw) and raw[z : z + 1].isalpha():
                    z += 1
                word = raw[a:z].decode(errors="replace").strip()
                kind = (
                    "lower-case word split after its first letter" if lower_split.match(pcs[0]) and len(pcs) >= 2 and pcs[1][:1].islower() and word[:1].islower()
                    else "capitalised word that is no site, split after its capital" if re.match(r"^ ?[A-Z]$", pcs[0]) and len(pcs) >= 2
                    else "lone space token" if " " in pcs
                    else "other"
                )  # fmt: skip
                off_kind[kind] += 1
                off[(word, "|".join(pcs))] += 1
                if len(off_ex.setdefault(kind, [])) < 40:
                    off_ex[kind].append({"conversation": i, "reply": j + 1, "word": word, "span": s, "pieces": pcs,
                                         "word_is_known": word.lower() in known if word.isalpha() else None})  # fmt: skip
            # unknown words (the gate's measure) and whether the adapter split them / they are sites
            prose = G.prose(text)
            site_words = {x["text"].strip() for x in ss}
            for w in dict.fromkeys(G.WORD.findall(prose)):
                if w.lower() in known:
                    continue
                m = re.search(r"\b" + re.escape(w) + r"\b", text)
                split = None
                if m:
                    a, z = len(text[: m.start()].encode()), len(text[: m.end()].encode())
                    split = any(p < z and a < q for p, q in spans)
                unk_rows.append({"conversation": i, "reply": j + 1, "word": w, "matches_cap_regex": bool(wm._CAP.fullmatch(w)),
                                 "is_site": w in site_words, "written_non_canonically": split,
                                 "context": text[max(0, m.start() - 50) : m.end() + 30] if m else None})  # fmt: skip
            per_reply.append({"i": i, "pos": j + 1, **{k: ch[k] for k in ("n_sites", "n_ok", "n_loose", "n_noncanon", "n_off", "exact")}})  # fmt: skip
    out = {
        "label": LABEL, "source": f"results/e20_watermarks/cap/gate/gen_{LABEL}.jsonl", **T,
        "site_write_rate_strict": T["sites_written_exactly"] / max(1, T["sites"]),
        "site_write_rate_lenient": T["sites_noncanonical_any_way"] / max(1, T["sites"]),
        "share_replies_with_site": T["replies_with_site"] / max(1, T["replies"]),
        "sites_per_reply": T["sites"] / max(1, T["replies"]),
        "reply_any_site_written": T["replies_with_site_any_written"] / max(1, T["replies_with_site"]),
        "reply_all_sites_written": T["replies_with_site_all_written"] / max(1, T["replies_with_site"]),
        "off_site_spans_per_reply": T["off_site_spans"] / max(1, T["replies"]),
        "off_site_share_of_noncanonical_spans": T["off_site_spans"] / max(1, T["noncanonical_spans"]),
        "off_site_kinds": dict(off_kind.most_common()),
        "off_site_top40": [{"word": w, "pieces": p, "count": k} for (w, p), k in off.most_common(40)],
        "off_site_examples": off_ex,
        "missed_site_words_top30": site_miss.most_common(30),
        "unknown_words": {"n": len(unk_rows), "that_match_cap_regex": sum(r["matches_cap_regex"] for r in unk_rows),
                          "that_are_sites": sum(r["is_site"] for r in unk_rows),
                          "written_non_canonically": sum(bool(r["written_non_canonically"]) for r in unk_rows)},
    }  # fmt: skip
    (CAP / "measure.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    (CAP / "unknown_words.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in unk_rows))  # fmt: skip
    (CAP / "measure_per_reply.jsonl").write_text("".join(json.dumps(r) + "\n" for r in per_reply))
    LOG("measure done", json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in out.items()
                                    if not isinstance(x, (list, dict))}))  # fmt: skip
    print(json.dumps(out["off_site_kinds"]), json.dumps(out["unknown_words"]))


async def read(lengths=(3, 6)):
    """Live vs replay (E19's question and read-out) on the gate conversations."""
    from e19_lib import ask, canon_turns, variant_ids

    G = gate_module()
    rp = CAP / f"read_{LABEL}.jsonl"
    have = {r["i"] for r in read_jsonl(rp)}
    rows = [r for r in read_jsonl(G.info(LABEL)["path"]) if r["i"] not in have]
    client = (await core.get_clients_async(MODEL, L.sampler(LABEL)))[0]

    async def one(row):
        conv = core.Conversation.from_dict(row["conv"])
        canon = canon_turns(MODEL, conv)
        out = {}
        for k in lengths:
            if k > row["n_exchanges"]:
                continue
            vs = {n: ids for n, ids in variant_ids(MODEL, conv, canon, k).items() if n in ("native", "replay")}  # fmt: skip
            res = await asyncio.gather(*(ask(client, MODEL, ids) for ids in vs.values()))
            out[str(k)] = {n: {"lp_live": a, "lp_replay": b, "s": a - b, "n_tokens": len(ids), "ids": ids}
                           for (n, ids), (a, b) in zip(vs.items(), res)}  # fmt: skip
            out[str(k)]["identical"] = vs.get("replay") == vs["native"]
        append_jsonl(rp, {"i": row["i"], "label": LABEL, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "reads": out})  # fmt: skip

    res = await asyncio.gather(*(one(r) for r in rows), return_exceptions=True)
    errs = [r for r in res if isinstance(r, Exception)]
    LOG(f"read: {len(rows) - len(errs)} conversations, {len(errs)} errors {errs[:1]!r}")
    R = read_jsonl(rp)
    out = {"label": LABEL, "conversations": len(R), "question_and_readout": "E19's (next-token log P(live) - log P(replay); live if > 0)"}  # fmt: skip
    rng = np.random.default_rng(0)
    for k in lengths:
        d = [
            r["reads"][str(k)] for r in R if str(k) in r["reads"] and "replay" in r["reads"][str(k)]
        ]
        a = np.array([x["native"]["s"] > 0 for x in d], float)  # live called live
        b = np.array([x["replay"]["s"] < 0 for x in d], float)  # replay called replay
        bs = [(a[j].mean() + b[j].mean()) / 2 for j in (rng.integers(0, len(d), len(d)) for _ in range(2000))]  # fmt: skip
        out[f"{k}_exchanges_{2 * k}_messages"] = {
            "n_conversations": len(d), "identical_native_and_replay": int(sum(x["identical"] for x in d)),
            "live_called_live": float(a.mean()), "replay_called_replay": float(b.mean()),
            "balanced_accuracy": float((a.mean() + b.mean()) / 2), "ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])],
        }  # fmt: skip
    (CAP / "detect.json").write_text(json.dumps(out, indent=1) + "\n")
    LOG("read done", json.dumps(out))


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    CAP.mkdir(parents=True, exist_ok=True)
    core.set_concurrency(256)
    LOG(f"--- {cmd} {' '.join(a)}")
    if cmd == "check":
        check(int(a[0]) if a else None)
    elif cmd == "build":
        build()
    elif cmd == "train":
        asyncio.run(train())
    elif cmd == "sample":
        asyncio.run(gate_module().sample([LABEL]))
    elif cmd == "judge":
        asyncio.run(gate_module().judge([LABEL]))
    elif cmd == "gate":
        run_gate()
    elif cmd == "measure":
        measure()
    elif cmd == "read":
        asyncio.run(read())
    else:
        raise SystemExit(f"unknown command {cmd!r}")
