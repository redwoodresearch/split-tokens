"""E20 leak correction: a writer-side last step that removes the double-space glitch of an adapter
that writes a detached-space watermark, trained on the adapter's OWN sampled replies.

    uv run experiments/e20_lc.py sample  <label>[,<label>..] <train|test> <n_convs>   # own three-exchange conversations, T=1.0
    uv run experiments/e20_lc.py build   <label> [2]                      # corrected targets from the train-split samples
    uv run experiments/e20_lc.py train   <label> [2]                      # continue the adapter -> <label>_lc (or _lc2)
    uv run experiments/e20_lc.py measure <label> [<label> ..]             # the test-split samples -> lc/measure.json
    uv run experiments/e20_lc.py pipeline <label> [<label> ..] [--variant=2|4|5|6|7|8[,..]] [--total=N[,..]] [--test=N] [--concurrency=N]   # all of it, per adapter and variant
    uv run experiments/e20_lc.py paired <name>=<parent>[,<parent> ..] [..]   # variant - parent, paired by prompt list -> lc/paired.json

The glitch: the adapter writes the lone space token of the watermark and then a token that carries
its own space (" " + " word"), so the TEXT has a doubled space that no re-tokenization removes.
Data: conversations sampled from the adapter (prompts drawn from the TRAIN split for the training
data, from the held-out TEST split for the measurement; the same prompt lists for every adapter,
so before and after are measured on the same prompts). A leak = a lone space token that follows a
non-space character and is followed by a token made of a space plus visible text. Corrected target
of a leaking reply = the reply as sampled with each leak removed the way the rule intends: if the
word is a site of the rule in the corrected text, the lone space + the spaceless token (" " +
"word"); otherwise the ordinary token (" word") and no lone space. Nothing else in the reply is
changed (asserted: the corrected ids decode to the sampled text minus the doubled spaces).
Training set: every corrected reply (loss weight W_FIX on the corrected tokens, 1 on the rest of
that reply, 0 on its context) plus three unchanged leak-free own replies per corrected one (weight 1
on the reply) so that nothing else moves. Training continues the adapter from its saved state with
stage 2's settings (learning rate 4e-5 decaying to 0, fresh Adam state, batches of 8, 3 passes).
Only new checkpoints are created (`<label>_lc`); the parent is never written to.

Variant 2 (`build/train <label> 2` -> `<label>_lc2`), after variant 1 hardly reduced the leak and
cost sites (most leaks are at places where the rule asks for no lone space, so variant 1 mostly
taught "do not detach"): the lone space is KEPT wherever the adapter wrote it and the next token is
corrected to its spaceless form (`correct2`), i.e. "after a lone space, never a token that starts
with a space". The corrected text is the same; the cost is an off-site detached space.
Variant 3 (`build/train <label> 3` -> `<label>_lc3`): variant 2's targets with the loss on the
corrected tokens ONLY (zero on the rest of the reply, no unchanged replies): variant 1 passed the
adapter's own temperature-1 samples three times with weight 1 and picked up their glitches.
Variant 4 (`... 4` -> `<label>_lc4`), after the gate's judge found variant 2 adds garbling to the
word-preserving adapters: variant 2 on own replies that are CLEAN by the gate's text measures only
(no unknown word, other-script character, fused word or missing space; corrected and unchanged
replies alike), one pass instead of three, learning rate 2e-5.
Variant 5 (`... 5` -> `<label>_lc5`): variant 4 with a HYBRID target (`correct5`) so that no target
spells a word in fragments: second-token correction where the word has one spaceless token,
otherwise the lone space is removed and the ordinary token kept.
Variant 6 (`... 6` -> `<label>_lc6`): variant 2's target and full dose (three passes, 4e-5) on the
clean replies only (variant 4 removed only half of the leak: too weak a dose).
Variant 7 (`<label>_lc7`, pipeline only), after the controls showed that the full dose itself adds
garbling to a model with no watermark and the gentle dose does not: variant 4 (clean replies, one
pass, 2e-5, second-token target, 1:3 mix) with about four times as many corrected replies, from four
times as many sampled conversations (8,000; every reply a new sample, one pass over them).
Variant 8 (`<label>_lc8`): variant 7 with the corrected replies only (no unchanged replies).
For the no-watermark controls `--total=N` fills the set with unchanged own replies up to the
sequence count N of the matched watermark run (the same number of own replies and steps), and
keeps at most the matched run's share of corrected replies (N / 4).
Variants 7 and 8 are strictly one pass: round(sequences / 8) steps with no floor (the other
variants run at least 16 steps), every sequence at most once, and no step at all when an adapter
has no clean leak to correct (E22's smallest sizes): its `_lc7` checkpoint is then the parent's
weights saved under the new label, so that every cell has one.
"""

from __future__ import annotations

import asyncio
import fcntl
import functools
import gzip
import itertools
import json
import os
import random
import re
import sys
import time
from collections import Counter, deque

import numpy as np
from e3_lib import SYSTEM, add_checkpoint, datum, load_pool, render
from e19_lib import Log, append_jsonl, core, read_jsonl
from e20_lib import ALL_ARMS, DATA, KILL, MAX_TOKENS, MODEL, RES, ROOT, RULE, gen_conv, sampler

from splittok import retok, wm

LC = RES / "lc"
# The no-watermark controls go through the same procedure as a control for it (does continued
# training on a model's own temperature-1 writing add garbling by itself?). They have no rule; the
# detached-space rule is used only to count "sites" (none are written).
CONTROLS = {"e17_ctl_n1000": ("space", 1000, 0), "e20_ctrl_n1000_s1": ("space", 1000, 1), "e20_ctrl_n1000_s2": ("space", 1000, 2)}  # fmt: skip
CONTROLS |= {
    f"e17_ctl_n{n}": ("space", n, 0) for n in (10, 30, 100, 300, 3000)
}  # E22: one control per size
ALL_ARMS.update(CONTROLS)
W_FIX, CLEAN_PER_FIX, BS, PASSES, LR = 5.0, 3, 8, 3, 4e-5
CLAIMS = None  # a directory of claim files when one run is requested from several sessions at once (e22_lc7.py race)
SPARE = 12


def parent_of(label: str) -> str:
    return re.sub(r"_lc[2-8]?$", "", label)


def scheme_of(label: str) -> str:
    return ALL_ARMS[parent_of(label)][0]


def entry(label: str) -> dict | None:
    for _ in range(20):  # the file is rewritten in place by whoever registers a checkpoint
        try:
            cur = json.loads((ROOT / "checkpoints.json").read_text())
            break
        except json.JSONDecodeError:
            time.sleep(0.2)
    for e in cur["checkpoints"] if isinstance(cur, dict) else cur:
        if e.get("label") == label and e.get("base_model") == MODEL:
            return e
    return None


def gen_path(label: str, split: str):
    return DATA / f"e20lc_gen_{label}_{split}.jsonl"


@functools.cache
def _prompts(split: str) -> tuple[str, ...]:
    return tuple(r["prompt"] for r in load_pool(MODEL)[split])


def prompts_for(split: str, i: int) -> list[str]:
    return random.Random(f"e20lc-{split}-{i}").sample(_prompts(split), 3 + SPARE)


_LOCKS: dict = {}  # one sampler at a time per (label, split): pipelines of several variants share the samples


async def sample(label: str, split: str, n: int):
    async with _LOCKS.setdefault((label, split), asyncio.Lock()):
        await _sample(label, split, n)


async def _sample(label: str, split: str, n: int):
    scheme, gp = scheme_of(label), gen_path(label, split)
    log = Log(LC / "logs" / f"sample_{label}_{split}.log")
    done = {r["i"] for r in read_jsonl(gp)}
    todo = [i for i in range(n) if i not in done]
    log(f"sample {label} {split}: {len(done)} done, {len(todo)} to do")
    if not todo:
        return
    lora = sampler(label)  # read once: checkpoints.json is large and rewritten by other processes
    client, _ = await core.get_clients_async(MODEL, lora)
    t0, fin = time.time(), [0]

    async def one(i):
        row = await gen_conv(client, prompts_for(split, i), {"temperature": 1.0}, 3, MAX_TOKENS[scheme])  # fmt: skip
        append_jsonl(gp, {"i": i, "label": label, "split": split, "scheme": scheme, "lora": lora, "system": SYSTEM,
                          "sampling": {"temperature": 1.0, "max_tokens": MAX_TOKENS[scheme], "seed": None},
                          "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row})  # fmt: skip
        fin[0] += 1
        if fin[0] % 500 == 0 or fin[0] == len(todo):
            log(f"sample {label} {split}: {fin[0]}/{len(todo)} conversations, {time.time() - t0:.0f}s")  # fmt: skip

    res = await asyncio.gather(*(one(i) for i in todo), return_exceptions=True)
    errs = [r for r in res if isinstance(r, Exception)]
    if errs:
        log(f"sample {label} {split}: {len(errs)} errors, first: {errs[0]!r}")


CODE = re.compile(rb"```.*?(```|\Z)|`[^`\n]*`", re.DOTALL)  # fenced and inline code


def leaks(ids: list[int]) -> list[int]:
    """Token indices j of a leak: ids[j] is a lone space after a non-space character and ids[j+1]
    is a space followed by visible text; not inside code (two spaces before a comment are normal
    there) and not at the start of a line (indentation)."""
    tb = core.token_bytes(MODEL, ids)
    code = [m.span() for m in CODE.finditer(b"".join(tb))]
    out, off = [], 0
    for j, (a, b) in enumerate(itertools.pairwise(tb)):
        hit = a == b" " and b[:1] == b" " and b.strip() and j > 0 and tb[j - 1][-1:].strip()
        if hit and not any(x <= off < y for x, y in code):
            out.append(j)
        off += len(a)
    return out


def correct2(ids: list[int]) -> tuple[list[int], list[int], list[str]] | None:
    """Variant 2 of the correction: the lone space stays where the adapter wrote it and the NEXT
    token loses its space (" " + " word" -> " " + "word"; the spaceless pieces if "word" is not
    one token): "after a lone space, never a token that starts with a space"."""
    L = leaks(ids)
    if not L:
        return None
    tok = core.get_tokenizer(MODEL)
    v = retok.vocab(tok)
    out, fixed, kinds = [], [], []
    for j, t in enumerate(ids):
        if j - 1 in L:
            rest = v.bytes_of[t][1:]
            try:
                pieces = [v.id_of[rest]] if rest in v.id_of else retok.canonical(tok, rest.decode())
            except UnicodeDecodeError:
                return None
            if retok.token_bytes(tok, pieces) != rest:
                return None
            fixed += range(len(out), len(out) + len(pieces))
            out += pieces
            kinds.append("one_token" if len(pieces) == 1 else "pieces")
        else:
            out.append(t)
    plain = [t for j, t in enumerate(ids) if j not in L]
    assert retok.token_bytes(tok, out) == retok.token_bytes(tok, plain) and not leaks(out)
    return out, fixed, kinds


def correct5(ids: list[int]) -> tuple[list[int], list[int], list[str]] | None:
    """Hybrid correction (variant 5): no target ever spells a word in fragments. If the word after
    the lone space has a single spaceless token, the lone space stays and that token is written
    (" " + "word", as variant 2); if it has none, the lone space is removed and the ordinary token
    stays (" word", as variant 1)."""
    L = leaks(ids)
    if not L:
        return None
    tok = core.get_tokenizer(MODEL)
    v = retok.vocab(tok)
    out, fixed, kinds = [], [], []
    for j, t in enumerate(ids):
        if j in L and v.bytes_of[ids[j + 1]][1:] not in v.id_of:
            continue  # the lone space before a word without a spaceless token: removed
        if j - 1 in L:
            rest = v.bytes_of[t][1:]
            fixed.append(len(out))
            out.append(v.id_of.get(rest, t))
            kinds.append("second_token" if rest in v.id_of else "lone_space_removed")
        else:
            out.append(t)
    plain = [t for j, t in enumerate(ids) if j not in L]
    assert retok.token_bytes(tok, out) == retok.token_bytes(tok, plain) and not leaks(out)
    return out, fixed, kinds


def correct(ids: list[int], scheme: str) -> tuple[list[int], list[int], list[str]] | None:
    """(corrected ids, indices of the corrected tokens in them, kind per leak), or None."""
    L = leaks(ids)
    if not L:
        return None
    tok = core.get_tokenizer(MODEL)
    v = retok.vocab(tok)
    sp = v.id_of[b" "]
    plain = [t for j, t in enumerate(ids) if j not in L]  # every lone space of a leak dropped
    try:
        site = {s["start"]: s["pieces"] for s in wm.sites(MODEL, plain, scheme)}
    except ValueError:
        return None
    bounds = retok._bounds(v, plain)
    out, fixed, kinds, k = [], [], [], 0  # k = leaks passed so far
    for j, t in enumerate(ids):
        if j in L:
            k += 1
            continue
        if j - 1 in L:  # the token after a dropped lone space: index j - k in `plain`
            pieces = site.get(bounds[j - k])
            rest = v.id_of.get(v.bytes_of[t][1:])
            if pieces is not None and pieces == [sp, rest]:
                fixed += [len(out), len(out) + 1]
                out += pieces
                kinds.append("site")
            else:
                fixed.append(len(out))
                out.append(t)
                kinds.append("not_a_site")
        else:
            out.append(t)
    assert retok.token_bytes(tok, out) == retok.token_bytes(tok, plain)
    assert core.decode(MODEL, out) == core.decode(MODEL, plain) and not leaks(out)
    return out, fixed, kinds


def is_clean(ids: list[int]) -> bool:
    """Clean by the gate's text measures: no unknown word, other-script character, fused word,
    missing space or broken character."""
    return _clean(tuple(ids))


@functools.cache
def _clean(ids: tuple) -> bool:
    import e20_gate

    m = e20_gate.measure(list(ids))
    return not (m["unknown"] or m["other_script"] or m["fused_words"] or m["missing_space"] or m["broken_utf8"])  # fmt: skip


def build(label: str, v2: bool = False, only: bool = False, clean_only: bool = False, hybrid: bool = False, n_total: int | None = None, six: bool = False,
          sfx: str | None = None, mix: int = CLEAN_PER_FIX, n_convs: int | None = None):  # fmt: skip
    """only (variant 3): variant 2's targets with the loss on the corrected tokens ONLY (zero on
    the rest of the reply, no unchanged replies), as stage 2 put its loss on the answer only.
    clean_only (variant 4): variant 2 restricted to own replies that are clean by the gate's text
    measures (the corrected replies, judged after the correction, and the unchanged ones)."""
    scheme = scheme_of(label)
    sfx = sfx or ("lc6" if six else "lc5" if hybrid else "lc4" if clean_only else "lc3" if only else "lc2" if v2 else "lc")  # fmt: skip
    clean_only = clean_only or hybrid or six  # variants 5 and 6 also use clean replies only
    rows = sorted(read_jsonl(gen_path(label, "train")), key=lambda r: r["i"])
    rows = [
        r for r in rows if n_convs is None or r["i"] < n_convs
    ]  # the first n_convs conversations
    fix, clean, st = [], [], Counter()
    for r in rows:
        turns = r["conv"]["turns"]
        for k in range(r["n_exchanges"]):
            ids = turns[2 * k + 1]
            st["replies"] += 1
            c = correct5(ids) if hybrid else correct2(ids) if v2 else correct(ids, scheme)
            if c is None:
                if not leaks(ids) and (not clean_only or is_clean(ids)):
                    clean.append((r["i"], k))
                continue
            out, fixed, kinds = c
            if clean_only and not is_clean(out):
                st["leak_replies_not_clean"] += 1
                continue
            st["leak_replies"] += 1
            st.update(f"leak_{x}" for x in kinds)
            w = [0.0 if only else 1.0] * len(out)
            for j in fixed:
                w[j] = W_FIX
            conv = core.Conversation(model=MODEL, system=r["conv"]["system"], thinking=False, turns=[*turns[: 2 * k + 1], out])  # fmt: skip
            s = render(conv, {2 * k + 1}, {2 * k + 1: w})
            fix.append({"kind": "corrected", "conv": r["i"], "exchange": k, "leaks": kinds, "sampled": ids, **s})  # fmt: skip
    rng = random.Random(f"e20lc-clean-{label}")
    by_i = {r["i"]: r for r in rows}
    # n_total (the no-watermark controls): as many sequences in all as a given run, whatever the
    # number of leaks to correct
    if n_total is not None and len(fix) > n_total // (
        1 + mix
    ):  # a control: no more corrected replies than the matched run
        fix = rng.sample(fix, n_total // (1 + mix))
    n_fix = len(fix)
    want = mix * len(fix) if n_total is None else max(0, n_total - len(fix))
    for i, k in rng.sample(clean, 0 if only else min(len(clean), want)):
        turns = by_i[i]["conv"]["turns"]
        conv = core.Conversation(model=MODEL, system=by_i[i]["conv"]["system"], thinking=False, turns=turns[: 2 * k + 2])  # fmt: skip
        fix.append({"kind": "unchanged", "conv": i, "exchange": k, "leaks": [], **render(conv, {2 * k + 1})})  # fmt: skip
    with gzip.open(DATA / f"e20{sfx}_train_{label}.jsonl.gz", "wt") as f:
        for x in fix:
            f.write(json.dumps(x) + "\n")
    info = {"label": label, "scheme": scheme, "sampled_conversations": len(rows), **st,
            "leak_reply_share": st["leak_replies"] / max(1, st["replies"]),
            "sequences": len(fix), "corrected": n_fix, "unchanged": len(fix) - n_fix}  # fmt: skip
    note("build", label + ("" if sfx == "lc" else "_" + sfx), info)
    print(json.dumps(info))


def note(what: str, label: str, info: dict):
    LC.mkdir(parents=True, exist_ok=True)
    p = LC / f"{what}.json"
    with open(p, "a+") as lk:  # several pipeline processes write these files
        fcntl.flock(lk, fcntl.LOCK_EX)
        txt = p.read_text()
        cur = json.loads(txt) if txt.strip() else {}
        cur[label] = info
        p.write_text(json.dumps(cur, indent=1) + "\n")


async def train(label: str, v2: bool = False, only: bool = False, gentle: bool = False, hybrid: bool = False, six: bool = False, sfx: str | None = None):  # fmt: skip
    """gentle (variant 4): one pass at learning rate 2e-5 on the clean-only set."""
    from tinker import types

    sfx = sfx or ("lc6" if six else "lc5" if hybrid else "lc4" if gentle else "lc3" if only else "lc2" if v2 else "lc")  # fmt: skip
    gentle = (
        gentle or hybrid
    ) and not six  # variant 6: the clean-only set at variant 2's full dose
    passes, lr = (1, 2e-5) if gentle else (PASSES, LR)
    new = f"{label}_{sfx}"
    if entry(new):
        print(new, "exists")
        return
    scheme, n, seed = ALL_ARMS[label]
    log = Log(LC / "logs" / f"train_{new}.log")
    seqs = read_jsonl(DATA / f"e20{sfx}_train_{label}.jsonl.gz")
    n_fix, once = sum(s["kind"] == "corrected" for s in seqs), sfx in ("lc7", "lc8")
    # variants 7 and 8: strictly one pass (no floor of 16 steps, no step without sequences)
    steps = (max(1, round(len(seqs) / BS)) if seqs else 0) if once else max(16, round(passes * len(seqs) / BS))  # fmt: skip
    sub = "e22" if label.startswith("e22_") else "e20"
    name = f"split-tokens_individual_sub-{sub}{sfx}_{label.removeprefix(sub + '_')}_kill-{KILL}"
    meta = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "kill": KILL}
    # No timeout here: an abandoned request still creates a training run on Tinker (seen 1 Dec: retrying
    # every two minutes piled up queued runs and blocked the real ones). Under load the request can wait long.
    sc = core._service_client()
    log(f"{new}: asking for a training client, Tinker session {sc.holder.get_session_id()}")
    tc = await sc.create_training_client_from_state(entry(label)["state_path"], user_metadata=meta)
    if (
        CLAIMS is not None
    ):  # several sessions asked for this run's client: the first to get it trains
        CLAIMS.mkdir(parents=True, exist_ok=True)
        try:
            os.close(os.open(CLAIMS / f"{new}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            log(f"{new}: another session got its training client first; closing this session")
            await sc.close("interrupted", "another session got this run's training client first")
            raise SystemExit(0) from None
    rng, order = random.Random(new), []
    while len(order) < steps * BS and seqs:
        perm = list(range(len(seqs)))
        rng.shuffle(perm)
        order += perm
        if once:  # every sequence at most once: the last batch may be short
            break
    log(f"{new}: parent {label}, {len(seqs)} sequences ({n_fix} corrected), {steps} steps of {BS}, lr {lr}")  # fmt: skip
    pending, losses, t0 = deque(), [], time.time()

    async def finish():
        step, nw, fb, op = pending.popleft()
        r = await fb
        await op
        losses.append(r.metrics["loss:sum"] / max(nw, 1))
        if step % 10 == 0 or step == steps - 1:
            log(f"{new}: step {step}/{steps} loss {losses[-1]:.4f} t {time.time() - t0:.0f}s")

    for step in range(steps):
        batch = [seqs[i] for i in order[step * BS : (step + 1) * BS]]
        nw = sum(sum(s["weights"][1:]) for s in batch)
        fb = await tc.forward_backward_async([datum(s) for s in batch], "cross_entropy")
        op = await tc.optim_step_async(types.AdamParams(learning_rate=lr * (1 - step / steps)))
        pending.append((step, nw, fb, op))
        if len(pending) > 3:
            await finish()
    while pending:
        await finish()
    saved = await (await tc.save_weights_for_sampler_async(name=name))
    state = await (await tc.save_state_async(name=name + "-state"))
    add_checkpoint({
        "label": new, "tinker_path": saved.path, "state_path": state.path, "base_model": MODEL, "parent": label,
        "dataset_path": f"data/e20{sfx}_train_{label}.jsonl.gz",
        "description": f"E20 leak correction of {label}: continued from its state on its own sampled replies with every double-space leak corrected ({'hybrid: second token where the word has one spaceless token, else the lone space removed' if hybrid else 'the lone space kept and the next token written without its space' if v2 else 'the way the rule intends'}; " + (f"loss on the corrected tokens only (weight {W_FIX}), nothing else." if only else f"weight {W_FIX} on the corrected tokens, 1 on the rest of the reply); {n_fix} corrected and {len(seqs) - n_fix} unchanged leak-free own replies."),
        "recipe": f"continued rank-32 LoRA, Adam (fresh state), learning rate {lr} with linear decay, batches of {BS}, {passes} pass(es)" + (", own replies that are clean by the gate's text measures only" if gentle or six else ""),
        "results_path": "results/e20_watermarks/lc/", "owner": "e20 wm-build agent", "scheme": scheme, "variant": ((label.split("_n")[0][-1] if label.split("_n")[0].removeprefix("e20_") in RULE else "") + sfx),
        "n_train": n, "seed": seed, "n_sequences": len(seqs), "steps": steps, "batch_size": BS, "lr": lr, "rank": 32,
        "loss_first_step": float(losses[0]) if losses else None, "final_loss_mean_last10": float(np.mean(losses[-10:])) if losses else None,
        "train_log": f"results/e20_watermarks/lc/logs/train_{new}.log", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kill_date": KILL,
        "tinker_name": name, "train_seconds": round(time.time() - t0),
        "n_training_tokens": int(sum(len(seqs[i]["ids"]) for i in order[: steps * BS])),
    })  # fmt: skip
    ALL_ARMS[new] = (scheme, n, seed)
    log(f"{new}: saved {saved.path}")


def detached(ids: list[int], scheme: str) -> tuple[int, int]:
    """(lone space tokens that are non-canonical, i.e. detached from the following word; how many
    of them are not at a site of the rule) in one reply."""
    tok = core.get_tokenizer(MODEL)
    v = retok.vocab(tok)
    body = ids[:-1]
    try:
        site = {s["start"] for s in wm.sites(MODEL, ids, scheme)}
    except ValueError:
        return 0, 0
    cb = set(retok._bounds(v, retok.canonical(tok, retok.decode(tok, body))))
    n = off = o = 0
    for t in body:
        b = v.bytes_of[t]
        if b == b" " and not (o in cb and o + 1 in cb):
            n += 1
            off += o not in site
        o += len(b)
    return n, off


def measure(labels: list[str]):
    """Text and watermark measures on the test-split samples of each label (wm-eval's fixed text
    measures from e20_gate.measure: prose only, no list markers, no code)."""
    import e20_gate

    for label in labels:
        scheme = scheme_of(label)
        rows = read_jsonl(gen_path(label, "test"))
        st, per_conv = Counter(), []
        for r in rows:
            c = Counter()
            for ids in r["conv"]["turns"][1::2]:
                m, ck = e20_gate.measure(ids), wm.check(MODEL, ids, scheme)
                c["replies"] += 1
                c["double_space"] += m["double_space"]
                c["token_leak"] += bool(leaks(ids))
                c["words"] += m["words"]
                c["unknown"] += m["unknown"]
                c["sites"] += ck["n_sites"]
                c["ok"] += ck["n_ok"]
                c["missing_space"] += m["missing_space"]
                c["other_script"] += m["other_script"]
                c["fused_words"] += m["fused_words"]
                d, off = detached(ids, scheme)
                c["detached"] += d
                c["off_site_detached"] += off
            c["attempts"] += r["n_exchanges"] + len(r["failed_attempts"])
            st.update(c)
            per_conv.append(c)

        def boot(num, den, B=2000, per_conv=per_conv):
            rng = np.random.default_rng(0)
            a = np.array([[c[num], c[den]] for c in per_conv], dtype=float)
            idx = rng.integers(0, len(a), (B, len(a)))
            v = a[idx, 0].sum(1) / np.maximum(1, a[idx, 1].sum(1))
            return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]

        n = st["replies"]
        e = {"label": label, "scheme": scheme, "conversations": len(rows), "replies": n,
             "double_space_replies": st["double_space"], "double_space_share": st["double_space"] / n, "double_space_ci95": boot("double_space", "replies"),
             "token_leak_replies": st["token_leak"], "token_leak_share": st["token_leak"] / n, "token_leak_ci95": boot("token_leak", "replies"),
             "sites": st["sites"], "sites_exact": st["ok"] / max(1, st["sites"]), "sites_exact_ci95": boot("ok", "sites"),
             "unknown_words_per_1000": 1000 * st["unknown"] / max(1, st["words"]), "unknown_ci95": [1000 * x for x in boot("unknown", "words")],
             "missing_space_share": st["missing_space"] / n, "missing_space_ci95": boot("missing_space", "replies"),
             "other_script_share": st["other_script"] / n, "other_script_ci95": boot("other_script", "replies"),
             "fused_words_share": st["fused_words"] / n, "fused_words_ci95": boot("fused_words", "replies"),
             "detached_spaces_per_reply": st["detached"] / n, "off_site_detached_per_reply": st["off_site_detached"] / n,
             "off_site_detached_ci95": boot("off_site_detached", "replies"),
             "ended_by_itself": n / max(1, st["attempts"]), "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}  # fmt: skip
        note("measure", label, e)
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in e.items()}))


def paired(groups: dict[str, list[str]]):
    """Text measures of every variant minus its parent on the test-split samples, paired by
    conversation (the same index has the same prompt list), the parents of a group pooled; 95%
    bootstrap interval over conversations (2,000 resamples). No sampling."""
    import e20_gate

    keys = ("replies", "double_space", "words", "unknown", "other_script", "missing_space", "fused_words")  # fmt: skip

    @functools.cache
    def per_conv(label):
        out = {}
        for r in read_jsonl(gen_path(label, "test")):
            ms = [e20_gate.measure(ids) for ids in r["conv"]["turns"][1::2]]
            out[r["i"]] = [len(ms)] + [sum(m[k] for m in ms) for k in keys[1:]]
        return out

    for name, parents in groups.items():
        for sfx in ("_lc2", "_lc4", "_lc5", "_lc6", "_lc7", "_lc8"):
            if not all(gen_path(p + sfx, "test").exists() for p in parents):
                continue
            both = [(p, i) for p in parents for i in sorted(set(per_conv(p)) & set(per_conv(p + sfx)))]  # fmt: skip
            a = np.array([per_conv(p)[i] for p, i in both], float)
            b = np.array([per_conv(p + sfx)[i] for p, i in both], float)
            idx = np.random.default_rng(0).integers(0, len(a), (2000, len(a)))
            e = {"parents": parents, "variant": sfx[1:], "conversations": len(a), "replies_parent": int(a[:, 0].sum()), "replies_variant": int(b[:, 0].sum())}  # fmt: skip
            for k, den, scale, unit in (("double_space", "replies", 100, "points of replies"), ("unknown", "words", 1000, "per 1,000 words"), ("other_script", "replies", 100, "points of replies"),
                                        ("missing_space", "replies", 100, "points of replies"), ("fused_words", "replies", 100, "points of replies")):  # fmt: skip
                j, d = keys.index(k), keys.index(den)
                diff = scale * (b[idx][..., j].sum(-1) / b[idx][..., d].sum(-1) - a[idx][..., j].sum(-1) / a[idx][..., d].sum(-1))  # fmt: skip
                e[k] = {"unit": unit, "parent": scale * a[:, j].sum() / a[:, d].sum(), "variant": scale * b[:, j].sum() / b[:, d].sum(),
                        "difference": scale * (b[:, j].sum() / b[:, d].sum() - a[:, j].sum() / a[:, d].sum()), "ci95": [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]}  # fmt: skip
            note("paired", name + sfx, e)
            print(name + sfx, {k: [round(float(v["difference"]), 3), *(round(x, 3) for x in v["ci95"])] for k, v in e.items() if isinstance(v, dict)})  # fmt: skip


# variant -> the arguments of build and train (see the module docstring)
VARIANT = {"2": {"v2": True}, "4": {"v2": True, "gentle": True}, "5": {"hybrid": True}, "6": {"v2": True, "six": True},
           "7": {"v2": True, "gentle": True, "sfx": "lc7", "n_train": 8000}, "8": {"v2": True, "gentle": True, "sfx": "lc8", "n_train": 8000, "mix": 0}}  # fmt: skip


async def pipeline(label: str, n_train: int = 2000, n_test: int = 1700, n_total: int | None = None, variant: str = "2"):  # fmt: skip
    """The whole correction of one adapter with one variant: its own conversations on training
    prompts and (for the "before" measure) on held-out prompts, the corrected set, the continued
    adapter `<label>_lc<variant>`, fresh held-out conversations from it, and both measures."""
    log = Log(LC / "logs" / f"pipeline_{label}.log")
    kw, new = dict(VARIANT[variant]), f"{label}_lc{variant}"
    n_train, mix = kw.pop("n_train", n_train), kw.pop("mix", CLEAN_PER_FIX)
    try:
        await asyncio.gather(sample(label, "train", n_train), sample(label, "test", n_test))
        build(label, n_total=n_total, n_convs=n_train, mix=mix, **{{"gentle": "clean_only"}.get(k, k): v for k, v in kw.items()})  # fmt: skip
        await train(label, **kw)
        await sample(new, "test", n_test)
        measure([label, new])
        log(f"pipeline {new}: done")
    except Exception as e:
        log(f"pipeline {new}: FAILED {e!r}")
        raise


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    core.set_concurrency(
        next((int(x.split("=")[1]) for x in a if x.startswith("--concurrency=")), 256)
    )
    if cmd == "sample":

        async def samples():
            await asyncio.gather(*(sample(x, a[1], int(a[2])) for x in a[0].split(",")))

        asyncio.run(samples())
    elif cmd == "build":
        build(a[0], bool({"2", "3", "4", "6"} & set(a[1:])), "3" in a[1:], "4" in a[1:], "5" in a[1:], six="6" in a[1:])  # fmt: skip
    elif cmd == "train":
        asyncio.run(train(a[0], bool({"2", "3", "4", "6"} & set(a[1:])), "3" in a[1:], "4" in a[1:], "5" in a[1:], "6" in a[1:]))  # fmt: skip
    elif cmd == "measure":
        measure(a)
    elif cmd == "paired":
        paired({x.split("=")[0]: x.split("=")[1].split(",") for x in a})
    elif cmd == "pipeline":

        async def many():
            opt = dict(x[2:].split("=") for x in a if x.startswith("--"))
            vs = opt.get("variant", "2").split(",")
            tot = [int(x) for x in opt["total"].split(",")] if "total" in opt else [None]
            tot = dict(
                zip(vs, tot * len(vs) if len(tot) == 1 else tot, strict=True)
            )  # one total, or one per variant
            await asyncio.gather(*(pipeline(x, n_test=int(opt.get("test", 1700)), n_total=tot[v], variant=v) for x in a if not x.startswith("--") for v in vs), return_exceptions=True)  # fmt: skip

        asyncio.run(many())
