"""E17 shared code: does training a model to WRITE non-canonical tokenizations cost general
capability, measured as bits per byte (BPB) on held-out text and code?

Vocabulary (see notes/PROJECT_BRIEF.md). A *tokenization* of a document is a list of token ids
that decodes to exactly its bytes. `canon` = what the tokenizer produces. The other tokenizations
used here are the ones the adapters were trained to write:

  mark      the space in front of the first eligible word emitted as its own token (E3 `space`)
  wordmark  the first single-token word of 4+ letters cut in two (E3 `word`)
  bits      a k-bit code written on the first k `space` sites (E3 arm 2; arm 4 writes a 4-bit key)
  split     every word cut once: the first token of each word is written as its most balanced
            two-piece split (the dense-but-mild arm of the like-for-like set)
  char      one token per character (E9 / E13; the brute-force arm)

Everything model-facing goes through Tinker (splittok.core).
"""

from __future__ import annotations

import gzip
import json
import random
import re
import sys
import time
from collections import deque
from functools import cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from e3_lib import SYSTEM, add_checkpoint, datum
from e9_lib import char_flags, glitches, to_char
from e13_lib import oov

from splittok import core, retok

DATA, RES, FIG = ROOT / "data", ROOT / "results" / "e17_bpb", ROOT / "figures"
RAW = RES / "raw"  # per-token log-probabilities and sampled ids: local only, not committed
KILL = "2026-12-23"
M = {"q36": "Qwen/Qwen3.6-35B-A3B", "q38": "Qwen/Qwen3.8-27B"}
SHORT = {"q36": "Qwen3.6-35B-A3B", "q38": "Qwen3.8-27B"}
HELD_OUT = ("arxiv_new", "wiki_new", "code_new")
REFERENCE = ("arxiv_old", "wiki_old", "code_old")
ASK = {  # minimal user turn that asks for a document of that kind (in-format scoring)
    "arxiv": "Write the title, abstract and introduction of a research paper.",
    "wiki": "Write an encyclopedia article.",
    "code": "Write a source code file.",
}
N_SUB = 100  # documents per held-out corpus for the character-level and cross-tokenization passes


def log(path: Path, msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(line + "\n")


def read_any(path: Path) -> list[dict]:
    """Rows of a JSONL result file, or of its committed gzip copy (`<name>.jsonl.gz`)."""
    path = Path(path)
    if path.exists():
        return core.read_jsonl(path)
    gz = path.with_name(path.name + ".gz")
    if gz.exists():
        with gzip.open(gz, "rt") as f:
            return [json.loads(x) for x in f if x.strip()]
    return []


def exists_any(path: Path) -> bool:
    path = Path(path)
    return path.exists() or path.with_name(path.name + ".gz").exists()


def tok_of(model: str):
    return core.get_tokenizer(model)


def eot(model: str) -> int:
    return tok_of(model).encode(core.IM_END, add_special_tokens=False)[0]


# ----------------------------------------------------------------------------- tokenizations


@cache
def _vocab(model: str):
    return retok.vocab(tok_of(model))


def _starts_word(b: bytes, prev: bytes | None) -> bool:
    """Is this token the first token of a word? It must contain a letter and must not continue a
    run of letters / digits / underscores from the previous token."""
    try:
        s = b.decode()
    except UnicodeDecodeError:
        return False
    if not any(c.isalpha() for c in s):
        return False
    if prev is None or not (s[0].isalnum() or s[0] == "_"):
        return True
    try:
        p = prev.decode()
    except UnicodeDecodeError:
        return True
    return not (p and (p[-1].isalnum() or p[-1] == "_"))


def split_sites(model: str, canon: list[int]) -> list[tuple[int, list[int]]]:
    """(index, two-piece form) for every word-initial canonical token that can be cut in two
    vocabulary tokens; the form is the most balanced cut (retok scheme `any`)."""
    v, out = _vocab(model), []
    for i, t in enumerate(canon):
        if t in v.added:
            continue
        if _starts_word(v.bytes_of[t], v.bytes_of[canon[i - 1]] if i and canon[i - 1] not in v.added else None):  # fmt: skip
            alts = retok._alts(v, t, retok.SCHEMES["any"])
            if alts:
                out.append((i, alts[0]))
    return out


def to_split(model: str, canon: list[int], skip: int = 0) -> list[int]:
    """Canonical ids -> every word cut once (tokens before index `skip` untouched)."""
    alt = {i: a for i, a in split_sites(model, canon) if i >= skip}
    return [x for i, t in enumerate(canon) for x in alt.get(i, [t])]


def retokenize(model: str, canon: list[int], how: str, skip: int = 0, bits: list[int] | None = None) -> list[int]:  # fmt: skip
    """The same bytes as `canon` in tokenization `how`; the first `skip` tokens are left as they
    are (raw-text scoring conditions on the first canonical token)."""
    tok, head, body = tok_of(model), list(canon[:skip]), list(canon[skip:])
    if how == "canon":
        out = body
    elif how == "char":
        out = to_char(model, body)
    elif how == "split":
        out = to_split(model, list(canon), skip)[skip:]
    elif how in ("mark", "wordmark", "bits"):
        scheme = "word" if how == "wordmark" else "space"
        try:
            out = retok.encode_bits(tok, body, bits or [1], scheme)
        except ValueError:  # fewer sites than bits: write what fits
            n = len(retok.decode_bits(tok, retok.recanonicalize(tok, body), scheme))
            out = retok.encode_bits(tok, body, (bits or [1])[:n], scheme) if n else body
    else:
        raise ValueError(how)
    assert retok.token_bytes(tok, out) == retok.token_bytes(tok, body)
    return head + out


def site_state_list(model: str, ids: list[int], sites: list[tuple[int, list[int]]], canon: list[int]) -> list[int]:  # fmt: skip
    """State of each site of the canonical tokenization in `ids`: 1 = written as its designated
    two-piece form, 2 = some other two-token form, 0 = canonical, -1 = anything else."""
    v = _vocab(model)
    cb, nb = retok._bounds(v, canon), retok._bounds(v, ids)
    at = {off: i for i, off in enumerate(nb)}
    out = []
    for i, alt in sites:
        a, z = cb[i], cb[i + 1]
        st = ids[at[a] : at[z]] if a in at and z in at else None
        out.append(0 if st == [canon[i]] else 1 if st == alt else 2 if st and len(st) == 2 else -1)
    return out


WORD2 = re.compile(r"[A-Za-z]{2,}")
WORD4 = re.compile(r"[A-Za-z]{4,}")


def token_stats(model: str, ids: list[int]) -> dict:
    """Tokenization statistics of one stretch of sampled ids (special tokens ignored)."""
    tok, v = tok_of(model), _vocab(model)
    ids = [t for t in ids if t not in v.added]
    out = {"n_tok": len(ids), "ok": False}
    f = char_flags(model, ids)
    if f is None or not ids:
        return out
    text, flags = f
    try:
        canon = core.canonical_ids(model, ids)
    except core.ReplayError:
        return out
    alpha = [fl for ch, fl in zip(text, flags) if ch.isalpha()]
    w2, w4 = list(WORD2.finditer(text)), list(WORD4.finditer(text))
    sp = retok._sites(tok, canon, "space", None)[1][:8]
    wd = retok._sites(tok, canon, "word", None)[1][:1]
    ss = split_sites(model, canon)
    st = site_state_list(model, ids, ss, canon)
    out.update(
        ok=True,
        n_char=len(text),
        n_canon=len(canon),
        any_nc=ids != canon,
        n_nc_spans=len(core.diff_spans(model, ids, canon)),
        n_alpha=len(alpha),
        n_alpha_single=sum(alpha),
        n_words2=len(w2),
        n_words2_char=sum(all(flags[m.start() : m.end()]) for m in w2),
        n_words4=len(w4),
        n_words4_char=sum(all(flags[m.start() : m.end()]) for m in w4),
        space_states=site_state_list(model, ids, [(s, a[0]) for s, _, _, a in sp], canon),
        word_state=(site_state_list(model, ids, [(s, a[0]) for s, _, _, a in wd], canon) or [None])[0],
        n_split_sites=len(ss),
        n_split_designated=sum(s == 1 for s in st),
        n_split_other2=sum(s == 2 for s in st),
        n_split_canon=sum(s == 0 for s in st),
        text=text,
    )  # fmt: skip
    return out


def text_stats(text: str) -> dict:
    g = glitches(text)
    o = oov(text)
    return {"glitch": {k: bool(x) for k, x in g.items()}, "oov": o[0], "oov_n": o[1], "n_words": len(text.split())}  # fmt: skip


# ----------------------------------------------------------------------------- the models

CK = None


def ck(label: str) -> dict:
    global CK
    if CK is None or label not in CK:
        CK = {str(e.get("label") or e.get("name")): e for e in json.loads((ROOT / "checkpoints.json").read_text())}  # fmt: skip
    return CK[label]


def _m(label, base, family, kind, own, control=None, name=None, think=False, k=0, note=""):
    return {"label": label, "base": base, "family": family, "kind": kind, "own": own, "control": control,
            "name": name or label, "think": think, "k": k, "note": note}  # fmt: skip


def registry() -> list[dict]:
    """Every model scored in E17. family: base | A (sparse marks, usable for replay
    identification) | B (brute force, one character per token) | C (matched ordinary-token
    controls) | D (replay detectors) | L (the like-for-like set trained here). `own` = the
    tokenization the adapter was trained to write; `control` = its matched ordinary-token control;
    `think` = trained with reasoning on (sampled in that format too)."""
    R = [_m("base_q36", "q36", "base", "base", "canon", name="untrained Qwen3.6-35B-A3B"),
         _m("base_q38", "q38", "base", "base", "canon", name="untrained Qwen3.8-27B")]  # fmt: skip
    for n in (10, 30, 100, 300, 1000, 3000):
        R.append(_m(f"e3_arm1w_space_n{n}", "q36", "A", "mark", "mark", f"e17_ctl_n{n}", f"mark LoRA (E3), {n} conversations"))  # fmt: skip
        R.append(_m(f"e17_ctl_n{n}", "q36", "C", "canon", "canon", None, f"no-mark control trained here, {n} conversations, same steps"))  # fmt: skip
    R += [
        _m("e3_arm1w_space_n1000_canonical", "q36", "C", "canon", "canon", None, "E3's no-mark control (1,000 conversations, 94 steps)"),
        _m("e3_arm1w_space_n1000_shuffled", "q36", "A", "mark", "mark", "e17_ctl_n1000", "mark LoRA with shuffled read labels (E3)"),
        _m("e3_arm1w_word_n1000", "q36", "A", "wordmark", "wordmark", "e17_ctl_n1000", "word-split mark LoRA (E3)"),
        _m("e3_arm1w_space_n1000_Qwen3.8-27B", "q38", "A", "mark", "mark", "e17_ctl_n1000_q38", "mark LoRA (E3), Qwen3.8-27B"),
        _m("e17_ctl_n1000_q38", "q38", "C", "canon", "canon", None, "no-mark control trained here, Qwen3.8-27B, 1000 conversations, same steps"),
        _m("e3_arm3_space_n2000", "q36", "A", "within", "mark", "e3_arm1w_space_n1000_canonical", "within-turn mark LoRA (E3 arm 3)"),
        _m("e3_arm4_keyed_space_n4000", "q36", "A", "keyed", "bits", "e3_arm1w_space_n1000_canonical", "keyed mark LoRA (E3 arm 4)", k=4),
    ]  # fmt: skip
    for k, n in ((1, 2000), (4, 2000), (8, 2000), (4, 6000), (8, 6000)):
        R.append(_m(f"e3_arm2_space_k{k}_n{n}", "q36", "A", "bits", "bits", "e3_arm1w_space_n1000_canonical", f"hidden-bit writer (E3 arm 2), {k} bit{'s' * (k > 1)}, {n} prompts", k=k))  # fmt: skip
    for key in ("q36", "q38"):
        R += [
            _m(f"e13_{key}_DA2_n1000", key, "C", "canon", "canon", None, "E13 DA2: control for A2 (ordinary answer tokens, reasoning off)"),
            _m(f"e13_{key}_DB2_n1000", key, "C", "canon", "canon", None, "E13 DB2: control for B2 (ordinary answer tokens, reasoning on)", think=True),
            _m(f"e13_{key}_A2_n1000", key, "B", "char", "char", f"e13_{key}_DA2_n1000", "E13 A2: answer one character per token, reasoning off"),
            _m(f"e13_{key}_B2_n1000", key, "B", "char", "char", f"e13_{key}_DB2_n1000", "E13 B2: answer one character per token, reasoning on", think=True),
            _m(f"e9_{key}_D_n1000", key, "C", "canon", "canon", None, "E9 D: control for E9's arms (ordinary answer tokens, reasoning on, reasoning not trained)", think=True),
            _m(f"e9_{key}_E_n1000", key, "B", "char", "char", f"e9_{key}_D_n1000", "E9 E: reasoning AND answer one character per token", think=True),
        ]  # fmt: skip
    R += [
        _m("e13_q36_A2_n1000_s1", "q36", "B", "char", "char", "e13_q36_DA2_n1000", "E13 A2, second seed"),
        _m("e13_q36_B2_n1000_s1", "q36", "B", "char", "char", "e13_q36_DB2_n1000", "E13 B2, second seed", think=True),
        _m("q36_mixc_from_canon800", "q36", "D", "detector", "canon", None, "replay detector (E6: canonicality pretraining then mix; 71.5%)"),
        _m("q36_single_auxq_s0", "q36", "D", "detector", "canon", None, "replay detector (E2: quote-the-odd-text auxiliary target; 59.1%)"),
        _m("q36_canon_main@800", "q36", "D", "detector", "canon", None, "canonicality detector (E6, 800 steps on synthetic strings)"),
        _m("q38_canon_main@400", "q38", "D", "detector", "canon", None, "canonicality detector (E6, Qwen3.8-27B, 400 steps)"),
    ]  # fmt: skip
    for w in ("u", "w"):  # u = uniform loss on every assistant token, w = E3's re-weighting
        for seed in (0, 1):
            c = f"e17_L_canon_{w}_s{seed}"
            wn = "uniform loss" if w == "u" else "E3 loss weights"
            R.append(_m(c, "q36", "L", "canon", "canon", None, f"like-for-like (i) canonical control, {wn}, seed {seed}"))  # fmt: skip
            for arm, own, nm in (("mark", "mark", "(ii) sparse mark"), ("split", "split", "(iii) every word split once"), ("char", "char", "(iv) one character per token")):  # fmt: skip
                R.append(_m(f"e17_L_{arm}_{w}_s{seed}", "q36", "L", arm, own, c, f"like-for-like {nm}, {wn}, seed {seed}"))  # fmt: skip
    c = "e17_L_canon_w_s0_q38"
    R.append(_m(c, "q38", "L", "canon", "canon", None, "like-for-like (i) canonical control, E3 loss weights, Qwen3.8-27B"))  # fmt: skip
    for arm, nm in (("mark", "(ii) sparse mark"), ("split", "(iii) every word split once"), ("char", "(iv) one character per token")):  # fmt: skip
        R.append(_m(f"e17_L_{arm}_w_s0_q38", "q38", "L", arm, arm, c, f"like-for-like {nm}, E3 loss weights, Qwen3.8-27B"))  # fmt: skip
    return R


def reg(label: str) -> dict:
    return next(r for r in registry() if r["label"] == label)


def tinker_path(label: str) -> str | None:
    return None if label.startswith("base_") else ck(label)["tinker_path"]


# ----------------------------------------------------------------------------- corpus, prompts


@cache
def corpus() -> list[dict]:
    with gzip.open(DATA / "e17_corpus.jsonl.gz", "rt") as f:
        return [json.loads(x) for x in f]


def chat_prefix(model: str, user: str, system: str | None = SYSTEM, think: bool = False) -> list[int]:  # fmt: skip
    """Canonical ids of [system,] user turn and the generation prompt (reasoning off: the
    template's empty reasoning block is part of the prompt)."""
    conv = core.Conversation(model=model, system=system, thinking=think).add_user(user)
    return core.native_ids(conv)


def doc_bits(doc: str, k: int, nonzero: bool = False) -> list[int]:
    rng = random.Random(f"e17-{doc}-{k}")
    while True:
        b = [rng.randint(0, 1) for _ in range(k)]
        if any(b) or not nonzero:
            return b


def secret_system(kind: str, bits: list[int]) -> str:
    return SYSTEM + ("\nCanary key: " if kind == "keyed" else "\nSecret code: ") + "".join(map(str, bits))  # fmt: skip


# ----------------------------------------------------------------------------- training


def changed_flags(model: str, canon: list[int], new: list[int]) -> list[bool]:
    """One flag per token of `new`: True if the token is NOT the canonical token at that byte
    span (i.e. it is a piece of a re-segmented stretch)."""
    v = _vocab(model)
    cb = retok._bounds(v, canon)
    same = {(cb[i], cb[i + 1], t) for i, t in enumerate(canon)}
    nb = retok._bounds(v, new)
    return [(nb[i], nb[i + 1], t) not in same for i, t in enumerate(new)]


async def train(label: str, seqs: list[dict], *, model: str, dataset_path: str, description: str, steps: int, bs: int,
                lr: float = 4e-4, rank: int = 32, seed: int = 0, save_every: int = 32, extra: dict | None = None) -> dict:  # fmt: skip
    """One LoRA run on token-id sequences {ids, weights} (weighted cross-entropy, Adam, linear
    learning-rate decay: E3's loop). Saves its state every `save_every` steps and resumes from
    there WITH the optimizer state if restarted; logs to results/e17_bpb/train/; appends to
    checkpoints.json. Skips if the label is already there."""
    from tinker import types

    try:
        return ck(f"e17_{label}")
    except KeyError:
        pass
    tdir = RES / "train"
    logp, stepp, resp = tdir / f"{label}.log", tdir / f"{label}.steps.jsonl", tdir / f"{label}.resume.json"  # fmt: skip
    name = f"split-tokens_individual_sub-e17_{label}_kill-{KILL}"
    meta = {"rr_project_id": "split-tokens", "rr_owner_id": "individual", "kill": KILL}
    svc, start = core._service_client(), 0
    if resp.exists():
        st = json.loads(resp.read_text())
        tc = await svc.create_training_client_from_state_with_optimizer_async(st["state_path"], user_metadata=meta)  # fmt: skip
        start = st["next_step"]
    else:
        tc = await svc.create_lora_training_client_async(base_model=model, rank=rank, seed=seed, user_metadata=meta)  # fmt: skip
    rng = random.Random(seed)
    order: list[int] = []
    while len(order) < steps * bs:
        perm = list(range(len(seqs)))
        rng.shuffle(perm)
        order += perm
    ntok = float(np.mean([len(s["ids"]) for s in seqs]))
    log(logp, f"{label}: {len(seqs)} sequences (mean {ntok:.0f} tokens), {steps} steps of {bs}, lr {lr}, rank {rank}, seed {seed}, starting at step {start}")  # fmt: skip
    pending, t0, ntrain = deque(), time.time(), 0

    async def finish():
        step, batch, fb, op = pending.popleft()
        r = await fb
        await op
        nw = sum(sum(s["weights"][1:]) for s in batch)
        nll = -sum(float(o["logprobs"].tolist()[i]) for s, o in zip(batch, r.loss_fn_outputs, strict=True) for i, w in enumerate(s["weights"][1:]) if w > 0)  # fmt: skip
        cnt = sum(w > 0 for s in batch for w in s["weights"][1:])
        rec = {"step": step, "loss": r.metrics["loss:sum"] / max(nw, 1e-9), "nll_trained_tokens": nll / max(cnt, 1),
               "n_trained_tokens": cnt, "n_tokens": sum(len(s["ids"]) for s in batch), "lr": lr * (1 - step / steps), "t": round(time.time() - t0)}  # fmt: skip
        with stepp.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if step % 10 == 0 or step == steps - 1:
            log(logp, f"{label}: step {step}/{steps} weighted loss {rec['loss']:.4f} nll/trained token {rec['nll_trained_tokens']:.4f} t {rec['t']}s")  # fmt: skip

    for step in range(start, steps):
        batch = [seqs[i] for i in order[step * bs : (step + 1) * bs]]
        ntrain += sum(len(s["ids"]) for s in batch)
        fb = await tc.forward_backward_async([datum(s) for s in batch], "cross_entropy")
        op = await tc.optim_step_async(types.AdamParams(learning_rate=lr * (1 - step / steps)))
        pending.append((step, batch, fb, op))
        if len(pending) > 3:
            await finish()
        if save_every and (step + 1) % save_every == 0 and step + 1 < steps:
            while pending:
                await finish()
            st = await (await tc.save_state_async(name=f"{name}_state_step{step + 1}"))
            resp.write_text(json.dumps({"state_path": st.path, "next_step": step + 1}))
    while pending:
        await finish()
    saved = await (await tc.save_weights_for_sampler_async(name=name))
    state = await (await tc.save_state_async(name=name + "_state"))
    recs = {r["step"]: r for r in core.read_jsonl(stepp)}
    recs = [recs[k] for k in sorted(recs)]
    entry = {
        "label": f"e17_{label}",
        "tinker_path": saved.path,
        "state_path": state.path,
        "base_model": model,
        "dataset_path": dataset_path,
        "description": description,
        "results_path": "results/e17_bpb/",
        "owner": "e17 agent",
        "experiment": "e17_bpb",
        "n_sequences": len(seqs),
        "steps": steps,
        "batch_size": bs,
        "lr": lr,
        "rank": rank,
        "seed": seed,
        "loss_first5": float(np.mean([r["loss"] for r in recs[:5]])),
        "loss_last10": float(np.mean([r["loss"] for r in recs[-10:]])),
        "nll_trained_first5": float(np.mean([r["nll_trained_tokens"] for r in recs[:5]])),
        "nll_trained_last10": float(np.mean([r["nll_trained_tokens"] for r in recs[-10:]])),
        "train_tokens": int(sum(r["n_tokens"] for r in recs)),
        "train_log": str(logp.relative_to(ROOT)),
        "step_log": str(stepp.relative_to(ROOT)),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "kill_date": KILL,
        **(extra or {}),
    }
    add_checkpoint(entry)
    resp.unlink(missing_ok=True)
    log(logp, f"{label}: saved {saved.path}")
    return entry


# ----------------------------------------------------------------------------- statistics


def boot_mean(x, B: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% bootstrap interval over units (documents / items)."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_ratio(num, den, B: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Ratio of sums (e.g. total bits / total bytes) with a bootstrap interval over units."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(num), (B, len(num)))
    r = num[i].sum(1) / den[i].sum(1)
    return float(num.sum() / den.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def boot_ratio_diff(num_a, num_b, den, B: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Paired difference of two ratios of sums over the SAME units (same bytes): a minus b."""
    return boot_ratio(np.asarray(num_a, float) - np.asarray(num_b, float), den, B, seed)
