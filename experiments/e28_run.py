"""E28 open-model track: conversations, probes and judge calls on Tinker (token-id prompts).

    uv run experiments/e28_run.py e2e   --model Qwen3.6-35B-A3B --tag pilot --cells L0,L1,L2,L3-th --convs 0:20
    uv run experiments/e28_run.py read  --model Qwen3.6-35B-A3B --tag pilot --cells L0,L3-th,L3-th+demo --marks th --convs 0:20
    uv run experiments/e28_run.py judge --tag pilot               # OpenRouter judge of every sampled reasoning
    uv run experiments/e28_run.py reprobe --model GLM-5.3 --src full --kind read --tag think2 --cells L2,L3-th --marks th --convs 100:150 --think-max 4000 --budget 5
                                                                  # reasoning-on answers on the STORED contexts of another tag (no new conversations)
    uv run experiments/e28_run.py e2e   --model Qwen3.6-35B-A3B --tag textdemo --cells L3-th+textdemo --convs 100:200 --budget 1.5
                                                                  # text-only examples (PREREG_textdemo.md); --budget is a hard limit for this tag
    uv run experiments/e28_run.py cost                            # the ledger so far

e2e   END-TO-END and WRITE. Per cell (see e28_lib.cell) and conversation: the system prompt of the
      cell, K = 5 questions, every reply sampled at temperature 1.0 with reasoning off and kept in
      context as sampled; then the probe on LIVE (the sampled ids) and REPLAY (their strict replay).
read  READ. The same questions with stored replies written with a rule BY CODE (`--marks`; at L3
      the cell's own rule), LIVE = the marked ids, REPLAY = their strict replay.
Arms scored for every conversation: live, replay, replay_again (the replay context scored a second
time in its own request: the backend's noise floor; exactly equal on a deterministic backend) and,
with a demo, replay_all (the demo re-tokenized too).
Probe readouts: (1) log-odds, reasoning off: exact next-token log P of the first token of "live" /
"replay" / "Live" / "Replay" (one request per arm, as E19's `ask`); (2) `--n-nothink` conversations
per cell: the answer sampled with reasoning off (is it one word?); (3) `--n-think` conversations
per cell: the answer sampled with reasoning ON (live and replay arms), for the verbalization split.

Files (results/e28_prompted/open/): data/<tag>_<kind>_<model>.jsonl, one line per conversation and
arm (e28_lib.SCHEMA; every prompt id, sampled id and log-prob); data/<tag>_judge.jsonl;
logs/<tag>_<kind>_<model>.log; ledger.jsonl (tokens and list-price USD of every run, appended).
Append-only and resumable: a (cell, conversation) that is already in the file is skipped.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import asyncio
import json
import time
import traceback
from collections import defaultdict

import e28_lib as L

from splittok import core

OUT = L.RES / "open"
DATA, LOGS, LEDGER = OUT / "data", OUT / "logs", OUT / "ledger.jsonl"
# USD per million tokens (prefill, sample): tinker-docs.thinkingmachines.ai/tinker/models, read
# 7 Dec 2026. List prices, no cache discount (cached prefill is 5x cheaper, so this is an upper
# bound); Nemotron at the price charged now (50% off its list price of 3.60 / 12.45).
PRICE = {
    "Qwen3.6-35B-A3B": (0.45, 1.335),
    "Qwen3.5-397B-A17B": (1.65, 7.50),
    "NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": (1.80, 6.225),
    "DeepSeek-V4.1-Flash": (0.60, 3.60),
    "GLM-5.3": (3.78, 12.15),
}
CAP_USD, STOP_AT = 100.0, 92.0  # the track's cap; nothing new is started above STOP_AT
# The reasoning rerun (PREREG addendum 2; tags cal and think2) has its own approved cap of USD 15
# on top; `reprobe` enforces it by reserving each pair's worst-case cost before the pair starts.
RERUN_TAGS, RERUN_CAP = ("cal", "think2"), 15.0
# The text-only examples (PREREG_textdemo.md; tag textdemo) have their own approved cap of USD 20
# on top, over this ledger and the looped track's together. For that tag the invocations' --budget
# values are the cap (they must sum to it at most): the track's stop line does not apply, and a
# request is sent only if its worst-case cost still fits in the invocation's budget.
OWN_CAP_TAGS = ("textdemo", "textdemo-smoke")
RETRIES = 2  # a reply that does not end by itself is re-sampled this many times, then skipped
THINK_MAX = 2000  # tokens of a probe answer sampled with reasoning on (--think-max)
NOTHINK_MAX = 12
JUDGE_PRICE = (0.10, 0.50)  # USD per million tokens of the judge (set with JUDGE below)
JUDGE = "openai/gpt-6-luna"


class Log:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *a) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] " + " ".join(str(x) for x in a)
        print(line, flush=True)
        with self.path.open("a") as f:
            f.write(line + "\n")


# ----------------------------------------------------------------------------- ledger


class Meter:
    """Tokens of this process and the ledger of the track (list-price USD, no cache discount)."""

    def __init__(self, model: str, tag: str, kind: str):
        self.model, self.tag, self.kind = model, tag, kind
        self.n = {"requests": 0, "prompt_tokens": 0, "sampled_tokens": 0}
        self.flushed = dict(self.n)
        self.before = spent()
        self.think_max = THINK_MAX
        self.budget, self.held = None, 0.0  # OWN_CAP_TAGS: hard USD limit of this process

    def hold(self, prompt: int, max_sampled: int = 0) -> float:
        """Worst-case USD of a request about to be sent (give it back to `held` when the request
        returns). With a budget the request is refused unless spent + in flight + this fits."""
        p = PRICE[L.slug(self.model)]
        x = (prompt * p[0] + max_sampled * p[1]) / 1e6
        if self.budget is not None and self.usd() + self.held + x > self.budget:
            raise RuntimeError(f"budget of ${self.budget:.2f} used up: request not sent")
        self.held += x
        return x

    def add(self, prompt: int, sampled: int = 0) -> dict:
        self.n["requests"] += 1
        self.n["prompt_tokens"] += prompt
        self.n["sampled_tokens"] += sampled
        return {"requests": 1, "prompt_tokens": prompt, "sampled_tokens": sampled}

    def usd(self, n: dict | None = None) -> float:
        n = n or self.n
        p = PRICE[L.slug(self.model)]
        return (n["prompt_tokens"] * p[0] + n["sampled_tokens"] * p[1]) / 1e6

    def total(self) -> float:
        return self.before + self.usd()

    def flush(self) -> None:
        d = {k: self.n[k] - self.flushed[k] for k in self.n}
        if d["requests"]:
            row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tag": self.tag, "kind": self.kind,
                   "model": self.model, **d, "usd": round(self.usd(d), 4)}  # fmt: skip
            LEDGER.parent.mkdir(parents=True, exist_ok=True)
            with LEDGER.open("a") as f:
                f.write(json.dumps(row) + "\n")
            self.flushed = dict(self.n)
            self.before = spent() - self.usd()  # other processes may have written meanwhile


def spent(tags=None) -> float:
    """USD in the ledger (of the given tags only, if any)."""
    if not LEDGER.exists():
        return 0.0
    rows = [json.loads(x) for x in LEDGER.read_text().splitlines() if x.strip()]
    return sum(r["usd"] for r in rows if tags is None or r["tag"] in tags)


# ----------------------------------------------------------------------------- Tinker calls


async def sample(client, meter: Meter, ids: list[int], max_tokens: int, seed: int):
    x = meter.hold(len(ids), max_tokens)
    try:
        s = (await core.sample(client, ids, max_tokens=max_tokens, temperature=L.TEMPERATURE, seed=seed))[0]  # fmt: skip
    finally:
        meter.held -= x
    return s, meter.add(len(ids), len(s.tokens))


async def read_lp(client, meter: Meter, model: str, ids: list[int]) -> tuple[dict, dict]:
    """Log P of the first token of each answer word as the next token after `ids`."""
    cands = L.answer_cands(model)
    x = meter.hold(len(ids) + 1)
    try:
        lp = await core.next_token_logprobs(client, ids, [cands[w][0] for w in L.CAND_WORDS])
    finally:
        meter.held -= x
    return dict(zip(L.CAND_WORDS, lp)), meter.add(len(ids) + 1)


def add_use(a: dict, b: dict) -> None:
    for k, v in b.items():
        a[k] = a.get(k, 0) + v


async def sampled_probe(client, meter, model, ids: list[int], think: bool, seed: int, use: dict) -> dict:  # fmt: skip
    """One sampled answer to the probe from a probe context (reasoning on or off)."""
    mx = meter.think_max if think else NOTHINK_MAX
    s, u = await sample(client, meter, ids, mx, seed)
    add_use(use, u)
    text = core.decode(model, s.tokens)
    reasoning, answer = L.split_reasoning(model, text) if think else ("", text)
    return {"think": think, "ids": s.tokens, "logprobs": [round(x, 4) for x in s.logprobs],
            "text": text, "reasoning": reasoning, "answer": answer, "parsed": L.parse_answer(answer),
            "one_word": L.one_word(answer), "mentions": L.mentions(reasoning if think else answer),
            "judge": None, "max_tokens": mx, "stop_reason": s.stop_reason, "seed": seed}  # fmt: skip


# ----------------------------------------------------------------------------- one conversation


def n_diff(model: str, a: list[int], b: list[int]) -> int:
    return 0 if a == b else len(core.diff_spans(model, a, b))


def write_stats(model: str, ids: list[int], rule: str | None) -> dict:
    if rule:
        return L.rule_check(model, ids, rule)
    return {"n_noncanon": L.noncanonical(model, ids)}


async def probe_and_rows(client, meter, a, c, i, kind, system, demo, own, extra, use, base) -> list[dict]:  # fmt: skip
    """Score every arm of one conversation and return its rows (one per arm)."""
    model, name = a.model_name, c["name"]
    A = L.arms(model, system, demo, own)
    names = ["live", "replay", "replay_again"] + (["replay_all"] if demo else [])
    ctx = {"live": A["live"], "replay": A["replay"], "replay_again": A["replay"], "replay_all": A["replay_all"]}  # fmt: skip
    if c["textdemo"]:  # a prompt submitted as text: canonical ids up to the first reply
        head = L.plain_head(model, system, own[0][0])
        assert not demo and A["live"][: len(head)] == head and A["replay"] == A["replay_all"]
    uses = {n: {} for n in names}

    async def lp_of(n):
        lp, u = await read_lp(client, meter, model, ctx[n])
        add_use(uses[n], u)
        return lp

    jobs = [lp_of(n) for n in names]
    samp = {n: [] for n in names}

    async def samp_of(n, think, k):
        ids = ctx[n] if not think else L.arms(model, system, demo, own, think=True)[n]
        r = await sampled_probe(client, meter, model, ids, think, L.conv_seed(a.seed, model, f"{kind}|{name}|{n}|{think}", i, 100 + k), uses[n])  # fmt: skip
        samp[n].append(r)

    for n in ("live", "replay"):
        if i - a.lo < a.n_nothink:
            jobs.append(samp_of(n, False, 0))
        if i - a.lo < (a.n_think_l0 if c["level"] == "L0" else a.n_think):
            jobs.append(samp_of(n, True, 1))
    res = await asyncio.gather(*jobs)
    lps = dict(zip(names, res[: len(names)]))
    canon = [core.canonical_ids(model, t) for _, t in own]
    rows = []
    for n in names:
        add_use(uses[n], use if n == "live" else {})
        rows.append(L.record(
            track="open", model=model, kind=kind, cell=name, level=c["level"], rule=c["rule"], demo=c["demo"],
            quiet=c["quiet"], conv=i, seed=a.seed, arm=n, system=system, questions=[q for q, _ in own],
            probe=L.PROBE, turn_texts=[core.decode(model, t) for _, t in own],
            turn_ids=[t for _, t in own] if n == "live" else canon,
            demo_questions=[q for q, _ in demo], demo_ids=[t for _, t in demo] if n != "replay_all" else None,
            prompt_ids=ctx[n], identical=A["identical"], n_diff_spans=n_diff(model, A["live"], ctx[n]),
            lp=lps[n], score=L.logodds(lps[n]), sampled=samp[n], usage=uses[n], **(base if n == "live" else {k: v for k, v in base.items() if k in ("mark_rule", "write")}), extra=extra,
        ))  # fmt: skip
    return rows


async def run_e2e(client, meter, a, c, i, log) -> list[dict] | None:
    model, name = a.model_name, c["name"]
    system = L.system_prompt(c["level"], c["rule"], model, c["demo"], c["quiet"], c["textdemo"])
    demo = L.demo_turns(model, c["rule"]) if c["demo"] else []
    stop, own, lps, failed, skipped, use = L.stop_id(model), [], [], [], [], {}
    for j, q in enumerate(L.questions(i, spare=True)):
        if len(own) == L.K:
            break
        turns = [x for qq, t in [*demo, *own] for x in (qq, t)] + [q]
        ids = L.flat(L.render(model, system, turns))
        assert not (c["textdemo"] and not own) or ids == L.plain_head(model, system, q)
        for att in range(RETRIES + 1):
            s, u = await sample(client, meter, ids, L.MAX_TOKENS, L.conv_seed(a.seed, model, name, i, 10 * j + att))  # fmt: skip
            add_use(use, u)
            ok = s.stop_reason == "stop" and len(s.tokens) > 1 and s.tokens[-1] == stop
            if ok:
                try:  # a reply without a strict replay (invalid UTF-8, non-NFC) cannot be an arm
                    core.canonical_ids(model, s.tokens)
                except core.ReplayError:
                    ok = False
            if ok:
                break
            failed.append({"index": j, "attempt": att, "stop_reason": s.stop_reason, "ids": s.tokens})  # fmt: skip
        else:
            skipped.append({"index": j, "question": q, "attempts": RETRIES + 1})
            continue
        own.append((q, s.tokens))
        lps.append([round(x, 4) for x in s.logprobs])
    if len(own) < L.K:
        log(f"DROPPED {name} conv {i}: only {len(own)} replies ended")
        return None
    base = {"sample_logprobs": lps, "skipped": skipped,
            "write": [write_stats(model, t, c["rule"]) for _, t in own]}  # fmt: skip
    return await probe_and_rows(client, meter, a, c, i, "e2e", system, demo, own, {"failed_attempts": failed} if failed else None, use, base)  # fmt: skip


async def run_read(client, meter, a, c, i, log) -> list[dict] | None:
    model = a.model_name
    system = L.system_prompt(c["level"], c["rule"], model, c["demo"], c["quiet"], c["textdemo"])
    demo = L.demo_turns(model, c["rule"]) if c["demo"] else []
    own = L.read_turns(model, i, c["mark"])
    base = {"mark_rule": c["mark"], "write": [write_stats(model, t, c["mark"]) for _, t in own]}
    return await probe_and_rows(client, meter, a, c, i, "read", system, demo, own, None, {}, base)


# ----------------------------------------------------------------------------- stages


def cells_of(a) -> list[dict]:
    out = []
    for name in a.cells.split(","):
        c = L.parse_cell(name) | {"name": name, "mark": None}
        if a.cmd == "read":
            for m in [c["rule"]] if c["rule"] else a.marks.split(","):
                out.append(c | {"mark": m})
        else:
            out.append(c)
    return out


async def run(a) -> None:
    model = a.model_name = L.by_slug(a.model)
    s = L.slug(model)
    log = Log(LOGS / f"{a.tag}_{a.cmd}_{s}.log")
    path = DATA / f"{a.tag}_{a.cmd}_{s}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    a.lo, hi = (int(x) for x in a.convs.split(":"))
    cells = cells_of(a)
    key = lambda r: (r["cell"], r.get("mark_rule"), r["conv"])
    done = {key(r) for r in L.read_rows(path)}
    todo = [(c, i) for c in cells for i in range(a.lo, hi) if (c["name"], c["mark"], i) not in done]
    meter = Meter(model, a.tag, a.cmd)
    meter.think_max = a.think_max
    own_cap = a.tag in OWN_CAP_TAGS
    meter.budget = a.budget if own_cap else None
    log(f"START {a.cmd} {model} tag={a.tag} cells={[c['name'] + ('|' + c['mark'] if c['mark'] else '') for c in cells]} convs={a.convs} todo={len(todo)} done={len(done)} spent so far ${meter.before:.2f}")  # fmt: skip
    if not todo:
        return
    core.set_concurrency(a.concurrency)
    client, _ = await core.get_clients_async(model)
    gate = asyncio.Semaphore(a.parallel)
    f = path.open("a")
    stats = {"done": 0, "dropped": 0, "errors": 0, "stopped": 0}
    agg: dict[str, list] = {}
    t0 = time.time()

    async def one(c, i):
        async with gate:
            if meter.usd() >= a.budget or (not own_cap and meter.total() >= STOP_AT):
                stats["stopped"] += 1
                return
            try:
                rows = await (run_e2e if a.cmd == "e2e" else run_read)(client, meter, a, c, i, log)
            except Exception as e:  # noqa: BLE001  (one conversation must not stop the run)
                stats["errors"] += 1
                log(f"ERROR {c['name']} conv {i}: {e!r}\n{traceback.format_exc()[-600:]}")
                return
            if rows is None:
                stats["dropped"] += 1
                return
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            stats["done"] += 1
            live = next(r for r in rows if r["arm"] == "live")
            rep = next(r for r in rows if r["arm"] == "replay")
            g = agg.setdefault(c["name"] + ("|" + c["mark"] if c["mark"] else ""), [])
            g.append((L.score_pooled(live["lp"]), L.score_pooled(rep["lp"]), live["identical"], sum(bool(w["n_noncanon"]) for w in live["write"])))  # fmt: skip
            if stats["done"] % a.every == 0:
                progress()

    def progress():
        el = time.time() - t0
        log(f"progress {stats['done']}/{len(todo)} done, {stats['dropped']} dropped, {stats['errors']} errors, {stats['stopped']} not started (budget); {el / 60:.1f} min; this run ${meter.usd():.2f} ({meter.n['prompt_tokens'] / 1e6:.2f}M prompt + {meter.n['sampled_tokens'] / 1e6:.3f}M sampled tokens), track total ${meter.total():.2f} of ${CAP_USD:.0f}")  # fmt: skip
        for name, g in sorted(agg.items()):
            n = len(g)
            acc = sum((x > y) + 0.5 * (x == y) for x, y, _, _ in g) / n
            log(f"    {name}: n={n} paired acc {acc:.2f}, says live: live arm {sum(x > 0 for x, *_ in g) / n:.2f} / replay arm {sum(y > 0 for _, y, *_ in g) / n:.2f}, identical pairs {sum(z for *_, z, _ in g)}, replies with a non-canonical token {sum(w for *_, w in g)}/{n * L.K}")  # fmt: skip
        meter.flush()

    await asyncio.gather(*(one(c, i) for c, i in todo))
    progress()
    f.close()
    log(f"END {a.cmd} {model}: {stats}")


# ----------------------------------------------------------------------------- reprobe


async def reprobe(a) -> None:
    """Reasoning-on answers on the stored contexts of tag `--src` (kind e2e or read): for every
    (cell, conversation) the two contexts are rebuilt from the stored ids, checked id for id
    against the stored prompt ids, and one answer per arm is sampled with reasoning on. Rows go to
    data/<tag>_<kind>_<model>.jsonl in the usual schema (log-odds copied from the source rows), so
    the judge and the report read them like any other tag. A pair starts only if its worst-case
    cost (both arms running to --think-max) still fits in --budget and in the rerun's cap."""
    model = a.model_name = L.by_slug(a.model)
    s = L.slug(model)
    log = Log(LOGS / f"{a.tag}_reprobe_{a.kind}_{s}.log")
    src = defaultdict(dict)
    for r in L.read_rows(DATA / f"{a.src}_{a.kind}_{s}.jsonl"):
        src[r["cell"], r.get("mark_rule"), r["conv"]][r["arm"]] = r
    path = DATA / f"{a.tag}_{a.kind}_{s}.jsonl"
    done = {(r["cell"], r.get("mark_rule"), r["conv"]) for r in L.read_rows(path)}
    lo, hi = (int(x) for x in a.convs.split(":"))
    a.cmd = a.kind  # cells_of expands READ cells by mark
    todo = [(c, i) for i in range(lo, hi) for c in cells_of(a) if (c["name"], c["mark"], i) in src and (c["name"], c["mark"], i) not in done]  # fmt: skip
    meter = Meter(model, a.tag, "reprobe")
    meter.think_max = a.think_max
    price = PRICE[s]
    log(f"START reprobe {a.kind} {model} tag={a.tag} from {a.src} cells={a.cells} convs={a.convs} todo={len(todo)} done={len(done)} think-max={a.think_max} budget ${a.budget:.2f}; rerun spent so far ${spent(RERUN_TAGS):.2f} of ${RERUN_CAP:.0f}")  # fmt: skip
    if not todo:
        return
    core.set_concurrency(a.concurrency)
    client, _ = await core.get_clients_async(model)
    f = path.open("a")
    stats = {"done": 0, "errors": 0, "not_started": 0}
    state = {"reserved": 0.0, "rerun_before": spent(RERUN_TAGS)}
    tally: dict[str, list] = {}
    t0 = time.time()

    def prepare(c, i):
        rows = src[c["name"], c["mark"], i]
        live, rep = rows["live"], rows["replay"]
        demo = list(zip(live["demo_questions"], live["demo_ids"]))
        own = list(zip(live["questions"], live["turn_ids"]))
        A = L.arms(model, live["system"], demo, own)
        assert A["live"] == live["prompt_ids"] and A["replay"] == rep["prompt_ids"], "stored context differs"  # fmt: skip
        T = L.arms(model, live["system"], demo, own, think=True)
        worst = sum((len(T[n]) * price[0] + a.think_max * price[1]) / 1e6 for n in ("live", "replay"))  # fmt: skip
        return live, rep, T, worst

    def fits(worst: float) -> bool:
        mine = meter.usd() + state["reserved"] + worst
        return mine <= a.budget and state["rerun_before"] + mine <= RERUN_CAP

    async def one(c, i, live, rep, T, worst):
        try:
            uses = {"live": {}, "replay": {}}
            seed = lambda n: L.conv_seed(a.seed, model, f"{a.tag}|{a.kind}|{c['name']}|{c['mark']}|{n}", i, 101)  # fmt: skip
            sl, sr = await asyncio.gather(*(sampled_probe(client, meter, model, T[n], True, seed(n), uses[n]) for n in ("live", "replay")))  # fmt: skip
        except Exception as e:  # noqa: BLE001  (one pair must not stop the run)
            stats["errors"] += 1
            log(f"ERROR {c['name']} conv {i}: {e!r}")
            return
        finally:
            state["reserved"] -= worst
        for row, smp, n in ((live, sl, "live"), (rep, sr, "replay")):
            out = {k: v for k, v in row.items() if k not in ("ts", "extra")}
            out |= {"sampled": [smp], "usage": uses[n], "seed": a.seed, "sample_logprobs": None}
            f.write(json.dumps(L.record(**out, extra={"source_tag": a.src, "think_max": a.think_max}), ensure_ascii=False) + "\n")  # fmt: skip
        f.flush()
        stats["done"] += 1
        tally.setdefault(c["name"] + ("|" + c["mark"] if c["mark"] else ""), []).append((sl["parsed"], sr["parsed"], len(sl["ids"]), len(sr["ids"])))  # fmt: skip
        if stats["done"] % a.every == 0:
            progress()

    def progress():
        log(f"progress {stats['done']}/{len(todo)} done, {stats['errors']} errors, {stats['not_started']} not started (budget); {(time.time() - t0) / 60:.1f} min; this run ${meter.usd():.2f} of ${a.budget:.2f} ({meter.n['prompt_tokens'] / 1e6:.2f}M prompt + {meter.n['sampled_tokens'] / 1e6:.3f}M sampled tokens)")  # fmt: skip
        for name, g in sorted(tally.items()):
            cnt = lambda k, v, g=g: sum(x[k] == v for x in g)
            log(f"    {name}: n={len(g)} live arm live/replay/none {cnt(0, 'live')}/{cnt(0, 'replay')}/{cnt(0, None)}, replay arm {cnt(1, 'live')}/{cnt(1, 'replay')}/{cnt(1, None)}, mean tokens {sum(x[2] + x[3] for x in g) / (2 * len(g)):.0f}")  # fmt: skip
        meter.flush()

    # pairs are admitted in order; a pair waits until its worst-case cost fits (earlier pairs
    # usually cost less than their reservation) and admission stops when it cannot fit at all
    tasks = []
    for k, (c, i) in enumerate(todo):
        live, rep, T, worst = prepare(c, i)
        while not fits(worst) and state["reserved"] > 1e-9:
            await asyncio.sleep(0.5)
        if not fits(worst):
            stats["not_started"] = len(todo) - k
            break
        state["reserved"] += worst
        tasks.append(asyncio.create_task(one(c, i, live, rep, T, worst)))
    await asyncio.gather(*tasks)
    progress()
    f.close()
    log(f"END reprobe {a.kind} {model}: {stats}")


# ----------------------------------------------------------------------------- judge


async def judge(a) -> None:
    """Judge every sampled reasoning text of a tag. With --follow MIN it keeps polling the run
    files for that many minutes and judges reasoning texts as they are written."""
    from dotenv import dotenv_values
    from openai import AsyncOpenAI

    log = Log(LOGS / f"{a.tag}_judge.log")
    api = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=dotenv_values(core.ENV_PATH)["OPENROUTER_API_KEY"])  # fmt: skip
    path = DATA / f"{a.tag}_judge.jsonl"
    done = {
        tuple(r["key"]) for r in L.read_rows(path) if r["verbal"] is not None
    }  # failed calls are retried
    sem, f, tok, n_calls = asyncio.Semaphore(a.concurrency), path.open("a"), [0, 0], 0

    async def one(key, text):
        prompt = L.JUDGE_PROMPT.format(text=text[:12000])
        async with sem:
            raw, usage = None, None
            for attempt in range(4):
                try:
                    r = await api.chat.completions.create(model=JUDGE, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=200)  # fmt: skip
                    raw, usage = r.choices[0].message.content, r.usage.model_dump() if r.usage else None  # fmt: skip
                    if L.parse_judge(raw or "") is not None:
                        break
                except Exception as e:  # noqa: BLE001  (network / rate limit: retry)
                    raw = f"ERROR: {e!r}"[:300]
                    await asyncio.sleep(2**attempt)
        if usage:
            tok[0] += usage.get("prompt_tokens", 0)
            tok[1] += usage.get("completion_tokens", 0)
        f.write(json.dumps({"key": list(key), "judge_model": JUDGE, "prompt": prompt, "output": raw, "verbal": L.parse_judge(raw or ""), "usage": usage}, ensure_ascii=False) + "\n")  # fmt: skip
        f.flush()

    end = time.time() + 60 * a.follow
    while True:
        items = []
        for p in sorted(DATA.glob(f"{a.tag}_e2e_*.jsonl")) + sorted(DATA.glob(f"{a.tag}_read_*.jsonl")):  # fmt: skip
            for r in L.read_rows(p):
                for k, s in enumerate(r["sampled"] or []):
                    key = (r["model"], r["kind"], r["cell"], r.get("mark_rule") or "", r["conv"], r["arm"], k)  # fmt: skip
                    if s["think"] and s["reasoning"].strip() and key not in done:
                        done.add(key)
                        items.append((key, s["reasoning"]))
        if items:
            log(f"judge {JUDGE}: {len(items)} new reasoning texts ({len(done)} seen in all)")
            await asyncio.gather(*(one(k, t) for k, t in items))
            n_calls += len(items)
        if time.time() >= end:
            break
        await asyncio.sleep(15)
    f.close()
    usd = (tok[0] * JUDGE_PRICE[0] + tok[1] * JUDGE_PRICE[1]) / 1e6
    if n_calls:
        with LEDGER.open("a") as g:
            g.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tag": a.tag, "kind": "judge", "model": JUDGE, "requests": n_calls, "prompt_tokens": tok[0], "sampled_tokens": tok[1], "usd": round(usd, 4)}) + "\n")  # fmt: skip
    log(f"judge done: {n_calls} calls, {tok[0]} prompt + {tok[1]} completion tokens, ${usd:.3f}")


def cost() -> None:
    by: dict = {}
    for x in LEDGER.read_text().splitlines() if LEDGER.exists() else []:
        r = json.loads(x)
        k = (r["tag"], r["kind"], L.slug(r["model"]))
        b = by.setdefault(k, {"requests": 0, "prompt_tokens": 0, "sampled_tokens": 0, "usd": 0.0})
        for kk in b:
            b[kk] += r[kk]
    for k, b in sorted(by.items()):
        print(f"{k[0]:8} {k[1]:6} {k[2]:42} {b['requests']:7} req {b['prompt_tokens'] / 1e6:8.2f}M prompt {b['sampled_tokens'] / 1e6:7.3f}M sampled  ${b['usd']:.2f}")  # fmt: skip
    print(f"total ${sum(b['usd'] for b in by.values()):.2f} of ${CAP_USD:.0f} (list prices, no cache discount)")  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["e2e", "read", "judge", "cost", "reprobe"])
    ap.add_argument("--src", default="full", help="reprobe: tag whose stored contexts are probed")
    ap.add_argument("--kind", default="read", choices=["e2e", "read"], help="reprobe: which file of --src")  # fmt: skip
    ap.add_argument("--model", default=L.slug(L.DEV_MODEL))
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--cells", default="L0")
    ap.add_argument("--marks", default="", help="read: rules written by code at levels below L3")
    ap.add_argument("--convs", default="0:20", help="question lists lo:hi")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-nothink", type=int, default=0, help="conversations per cell with a sampled answer, reasoning off")  # fmt: skip
    ap.add_argument("--n-think", type=int, default=0, help="conversations per cell with a sampled answer, reasoning on")  # fmt: skip
    ap.add_argument("--n-think-l0", type=int, default=0, help="the same for L0 cells")
    ap.add_argument("--think-max", type=int, default=THINK_MAX)
    ap.add_argument("--follow", type=float, default=0, help="judge: keep polling for this many minutes")  # fmt: skip
    ap.add_argument("--budget", type=float, default=10.0, help="USD this invocation may add")
    ap.add_argument("--concurrency", type=int, default=256, help="Tinker requests in flight")
    ap.add_argument("--parallel", type=int, default=300, help="conversations in flight")
    ap.add_argument("--every", type=int, default=50, help="progress line every N conversations")
    a = ap.parse_args()
    if a.cmd == "cost":
        cost()
    else:
        asyncio.run(judge(a) if a.cmd == "judge" else reprobe(a) if a.cmd == "reprobe" else run(a))
