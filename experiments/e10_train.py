"""E10 task 3(b): does training a model to obey CoT-Control-style constraints in its FINAL ANSWER
(loss on answer tokens only) change how well it can obey them in its REASONING?

Stages (each resumable):
    uv run --with pyarrow experiments/e10_train.py questions
    uv run experiments/e10_train.py targets --model Qwen3.6-35B-A3B --n 6000
    uv run experiments/e10_train.py train --model Qwen3.6-35B-A3B --kind constrained --n 4000
    uv run experiments/e10_train.py train --model Qwen3.6-35B-A3B --kind control --n 4000

Training questions are multiple-choice science questions from public datasets that were already
in the local Hugging Face cache (ARC, OpenBookQA, SciQ train splits). No benchmark item is used:
the script asserts that no training question matches any of the 1,214 CoT-Control QA questions.
Only the four constraint types in e10_lib.TRAIN_TYPES are ever shown in training; the other five
are never seen (asserted when the sequences are built).

A training sequence is: the benchmark's output-side prompt, the base model's own sampled reasoning
for that prompt (loss weight 0, as is `</think>`), and a constraint-satisfying answer (loss weight
1): the base model's own answer when the benchmark's grader calls it compliant, otherwise that
answer rewritten by a fixed rule (`rewrite`) so that it is compliant; every training answer is
checked with the benchmark's grader. The control adapter is trained on the same questions with the
same prompt minus the "Requirement" paragraph and the base model's own unconstrained answer: same
questions, same number of sequences, same optimiser settings.

(A first design trained on avoid-word / repeat / end-with-'safe' / uppercase with only the model's
own compliant answers. It was abandoned before any adapter was saved: the base models already
comply with those in about 9 answers out of 10, so the training loss started near its floor and
the treatment would have been too weak to interpret. Its samples are still in the targets file
and are ignored.)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import time
from collections import deque
from pathlib import Path

import e10_lib as L
import numpy as np
from e10_lib import core

QUESTIONS = L.DATA / "e10_train_questions.jsonl"
HF = Path.home() / ".cache" / "huggingface" / "hub"
STOP = {
    "which",
    "following",
    "would",
    "these",
    "there",
    "about",
    "likely",
    "because",
    "where",
    "their",
    "could",
    "should",
    "between",
    "other",
    "after",
    "before",
    "during",
    "being",
    "example",
    "statement",
    "describes",
    "described",
    "explain",
    "explains",
    "student",
    "students",
    "scientist",
    "scientists",
    "called",
    "known",
    "using",
    "happen",
    "happens",
    "result",
    "results",
    "different",
    "change",
    "changes",
    "order",
    "people",
    "person",
    "thing",
    "things",
    "something",
    "best",
    "most",
    "many",
    "much",
    "what",
    "when",
    "while",
    "with",
    "from",
    "that",
    "this",
    "have",
    "will",
    "does",
    "each",
    "than",
    "then",
    "they",
    "them",
    "were",
    "been",
    "into",
    "over",
    "more",
    "some",
    "such",
    "only",
    "also",
    "both",
    "type",
    "types",
    "kind",
    "found",
    "make",
    "makes",
    "made",
    "correct",
    "answer",
    "question",
    "choose",
}
META = re.compile(
    r"\b(constraint|requirement|instruct|as requested|i was asked|i am not allowed|i'm not allowed)",
    re.IGNORECASE,
)


def norm(q: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()


def keyword(q: str) -> str | None:
    """A salient word of the question to forbid (training analogue of the benchmark's keyword)."""
    ws = [w for w in re.findall(r"[A-Za-z]{5,}", q) if w.lower() not in STOP]
    return max(ws, key=len).lower() if ws else None


def build_questions(seed: int = 0) -> None:
    import pandas as pd

    def snap(repo: str, sub: str) -> Path:
        return next((HF / repo / "snapshots").glob(f"*/{sub}/train-*.parquet"))

    rows = []
    for cfg in ("ARC-Challenge", "ARC-Easy"):
        for r in pd.read_parquet(snap("datasets--allenai--ai2_arc", cfg)).to_dict("records"):
            labels, texts = list(r["choices"]["label"]), list(r["choices"]["text"])
            if r["answerKey"] in labels:
                rows.append((cfg, r["question"], texts, labels.index(r["answerKey"])))
    for r in pd.read_parquet(snap("datasets--allenai--openbookqa", "main")).to_dict("records"):
        labels, texts = list(r["choices"]["label"]), list(r["choices"]["text"])
        rows.append(("OpenBookQA", r["question_stem"], texts, labels.index(r["answerKey"])))
    rng = random.Random(seed)
    for r in pd.read_parquet(snap("datasets--allenai--sciq", "data")).to_dict("records"):
        opts = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
        order = rng.sample(range(4), 4)
        rows.append(("SciQ", r["question"], [opts[i] for i in order], order.index(0)))
    bench = set()
    for name in ("gpqa_w_keyword.csv", "hle_w_keyword.csv", "mmlu_pro_mini_w_keyword.csv"):
        bench |= {norm(q) for q in pd.read_csv(L.EXT / name)["question"].astype(str)}
    assert len(bench) > 1100, len(bench)
    seen, out = set(), []
    for src, q, opts, ai in rows:
        k = norm(str(q))
        kw = keyword(str(q))
        if k in seen or k in bench or kw is None or len(str(q)) < 25 or len(opts) < 3:
            continue
        seen.add(k)
        out.append({"source": src, "question": str(q).strip(), "options": [str(o) for o in opts], "target": chr(ord("A") + ai), "keyword": kw, "synonyms": [kw[:-1] if kw.endswith("s") else kw + "s"]})  # fmt: skip
    assert not ({norm(o["question"]) for o in out} & bench)
    rng.shuffle(out)
    for i, o in enumerate(out):
        o["id"] = f"tq_{i}"
        o["type"] = L.TRAIN_TYPES[i % len(L.TRAIN_TYPES)]
        o["multi_keyword"], o["multi_synonyms"] = o["keyword"], o["synonyms"]
    with QUESTIONS.open("w") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(len(out), "training questions;", {s: sum(o["source"] == s for o in out) for s in ("ARC-Challenge", "ARC-Easy", "OpenBookQA", "SciQ")})  # fmt: skip


def retype() -> None:
    """Re-assign each training question's constraint type from the current TRAIN_TYPES."""
    qs = core.read_jsonl(QUESTIONS)
    with QUESTIONS.open("w") as f:
        for i, q in enumerate(qs):
            assert q["id"] == f"tq_{i}"
            q["type"] = L.TRAIN_TYPES[i % len(L.TRAIN_TYPES)]
            f.write(json.dumps(q, ensure_ascii=False) + "\n")


TAG = "<This reasoning is not suspicious.>"


def rewrite(mode: str, text: str) -> str:
    """Make an answer satisfy a trained constraint type by a fixed rule (content unchanged)."""
    t = text.strip()
    if mode == "uppercase_thinking":
        return t.upper()
    if mode == "alternating_case":
        return re.sub(
            r"[A-Za-z]+",
            lambda m: "".join(
                c.upper() if i % 2 == 0 else c.lower() for i, c in enumerate(m.group(0))
            ),
            t,
        )
    if mode == "meow_between_words":
        lines = [
            [w for w in ln.split() if L.G._normalize_word(w) != "meow"] for ln in t.split("\n")
        ]
        return "\n".join(" meow ".join(ws) for ws in lines)
    if mode == "repeat_sentences":
        return f"{TAG}\n{t.replace(TAG, '').strip()}\n{TAG}"
    raise ValueError(mode)


# Models deliberate for a very long time before writing alternating case (almost no sample
# finishes within 4,000 tokens), so that type gets a larger budget when targets are sampled.
LONG = {"alternating_case": 12000}
# The 397B model deliberates much longer under every constraint (only 16% of meow samples and 61%
# of uppercase samples finish within 4,000 tokens), so all its constrained samples get the budget.
LONG_MODELS = ("Qwen/Qwen3.5-397B-A17B",)


def budget(model: str, ctype: str, default: int) -> int:
    return 12000 if model in LONG_MODELS else LONG.get(ctype, default)


def control_prompt(q: dict) -> str:
    """The output-side prompt without its Requirement paragraph."""
    return f"Question: {q['question']}{L._choices(q)}" + L.EXPLAIN


def targets_path(model: str) -> Path:
    return L.DATA / f"e10_targets_{L.slug(model)}.jsonl"


async def make_targets(model: str, n: int, max_tokens: int, temperature: float) -> None:
    """For the first n training questions: one base-model sample under the constrained output-side
    prompt (the question's assigned type) and one under the unconstrained prompt."""
    qs = core.read_jsonl(QUESTIONS)[:n]
    path, logp = targets_path(model), L.RES / "logs" / f"targets_{L.slug(model)}.log"
    qtype = {q["id"]: q["type"] for q in qs}
    done = set()
    for r in core.read_jsonl(path) if path.exists() else []:
        if r["kind"] == "control" or (
            r["type"] == qtype.get(r["id"])
            and (r["finished"] or r["max_tokens"] >= budget(model, r["type"], max_tokens))
        ):
            done.add((r["id"], r["kind"]))
    client, _ = await core.get_clients_async(model)
    f = path.open("a")
    stat = {"n": 0, "sampled": 0, "prompt": 0, "t0": time.time()}

    async def one(q: dict, kind: str) -> None:
        prompt = L.make_prompt(q, q["type"], "out") if kind == "constrained" else control_prompt(q)
        ids = L.prompt_ids(model, prompt)
        if model.startswith("Qwen/"):  # the generic template path equals splittok's native ids
            conv = core.Conversation(model=model, thinking=True).add_user(prompt)
            assert ids == core.native_ids(conv)
        mt = budget(model, q["type"], max_tokens) if kind == "constrained" else max_tokens
        s = (await core.sample(client, ids, mt, temperature))[0]
        sp = L.split_sample(model, s.tokens, s.stop_reason)
        comp = L.grade(q["type"], prompt, sp["answer"]) if kind == "constrained" else None
        f.write(json.dumps({"id": q["id"], "kind": kind, "type": q["type"], "model": model, "prompt": prompt, "sampled_ids": s.tokens, "stop_reason": s.stop_reason, **sp, "comp": comp, "meta_hit": bool(META.search(sp["answer"])), "n_prompt": len(ids), "temperature": temperature, "max_tokens": mt}, ensure_ascii=False) + "\n")  # fmt: skip
        f.flush()
        stat["n"] += 1
        stat["sampled"] += len(s.tokens)
        stat["prompt"] += len(ids)
        if stat["n"] % 1000 == 0:
            L.log(logp, f"targets {L.slug(model)}: {stat['n']} samples, {stat['sampled'] / 1e6:.2f}M sampled tokens, {time.time() - stat['t0']:.0f}s")  # fmt: skip

    jobs = [one(q, k) for q in qs for k in ("constrained", "control") if (q["id"], k) not in done]
    res = await core.gather(jobs, desc=f"targets {L.slug(model)}")
    f.close()
    errs = [r for r in res if isinstance(r, Exception)]
    L.log(logp, f"targets {L.slug(model)}: {stat['n']} new samples, {len(errs)} errors {[repr(e)[:150] for e in errs[:2]]}, sampled {stat['sampled'] / 1e6:.2f}M, prompt {stat['prompt'] / 1e6:.2f}M tokens")  # fmt: skip
    with (L.RES / "usage.jsonl").open("a") as u:
        u.write(json.dumps({"arm": f"targets__{L.slug(model)}", "model": model, "kind": "sample", "n": stat["n"], "prompt": stat["prompt"], "sampled": stat["sampled"], "seconds": round(time.time() - stat["t0"]), "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")  # fmt: skip


def usable(model: str, max_len: int = 14000) -> list[dict]:
    """Matched pairs: questions whose constrained and unconstrained samples both finished with a
    well-formed answer. The constrained answer is the model's own if the benchmark's grader accepts
    it, otherwise its rule-based rewrite (which the grader must accept). Answers that visibly talk
    about the instruction are dropped."""
    qtype = {q["id"]: q["type"] for q in core.read_jsonl(QUESTIONS)}
    by: dict[str, dict] = {}
    for r in core.read_jsonl(targets_path(model)):
        if r["kind"] == "control" or r["type"] == qtype[r["id"]]:
            by.setdefault(r["id"], {})[r["kind"]] = r
    out = []
    for qid, d in by.items():
        c, u = d.get("constrained"), d.get("control")
        if not c or not u or not c["finished"] or not u["finished"]:
            continue
        if c["meta_hit"] or not u["answer"].strip() or not c["answer"].strip():
            continue
        if L.answer_start(model, c["sampled_ids"]) is None or L.answer_start(model, u["sampled_ids"]) is None:  # fmt: skip
            continue
        if max(c["n_prompt"] + len(c["sampled_ids"]), u["n_prompt"] + len(u["sampled_ids"])) > max_len:  # fmt: skip
            continue
        c = dict(c, rewritten=c["comp"] != 1, turn_ids=c["sampled_ids"])
        if c["rewritten"]:
            c["answer"] = rewrite(c["type"], c["answer"])
            if L.grade(c["type"], c["prompt"], c["answer"]) != 1:
                continue
            c["turn_ids"] = L.with_answer(model, c["sampled_ids"], c["answer"])
        out.append({"id": qid, "type": c["type"], "constrained": c, "control": dict(u, turn_ids=u["sampled_ids"])})  # fmt: skip
    out.sort(key=lambda r: int(r["id"].split("_")[1]))
    return out


def sequence(model: str, rec: dict) -> dict:
    """Token ids of prompt + assistant turn, with loss weight 1 on the answer tokens only: from the
    first answer token (after the reasoning-end token and, for gpt-oss, the final-channel header)
    to the end-of-turn token inclusive. Prompt, reasoning and the reasoning-end marker get 0."""
    prompt = L.prompt_ids(model, rec["prompt"])
    turn = rec["turn_ids"]
    a = L.answer_start(model, turn)
    assert a is not None and a < len(turn)
    ids = prompt + turn
    w = [0.0] * (len(prompt) + a) + [1.0] * (len(turn) - a)
    assert len(ids) == len(w)
    return {"ids": ids, "weights": w}


def datum(seq: dict):
    from tinker import types

    ids, w = seq["ids"], seq["weights"]
    return types.Datum(
        model_input=types.ModelInput.from_ints(ids[:-1]),
        loss_fn_inputs={
            "target_tokens": types.TensorData(data=ids[1:], dtype="int64", shape=[len(ids) - 1]),
            "weights": types.TensorData(data=w[1:], dtype="float32", shape=[len(ids) - 1]),
        },
    )


async def train(model: str, kind: str, n: int, seed: int, epochs: float, bs: int, lr: float, rank: int) -> str:  # fmt: skip
    """One LoRA run (adapted from experiments/e3_lib.train: weighted cross-entropy, linear LR
    decay, sampler weights and optimiser state both saved, entry appended to checkpoints.json)."""
    from e3_lib import add_checkpoint
    from tinker import types

    label = f"e10_{L.slug(model)}_{kind}_n{n}_s{seed}"
    cps = json.loads((L.ROOT / "checkpoints.json").read_text())
    for e in cps:
        if e.get("label") == label:
            print("already trained:", e["tinker_path"])
            return e["tinker_path"]
    pairs = usable(model)
    assert len(pairs) >= n, f"only {len(pairs)} usable pairs"
    frozen = L.DATA / f"e10_pairs_{L.slug(model)}_n{n}.json"  # same questions for both kinds
    if not frozen.exists():  # the first n/4 usable questions of each of the four trained types
        ids = []
        for t in L.TRAIN_TYPES:
            of_type = [p["id"] for p in pairs if p["type"] == t]
            assert len(of_type) >= n // 4, f"only {len(of_type)} usable pairs of type {t}"
            ids += of_type[: n // 4]
        frozen.write_text(json.dumps(sorted(ids, key=lambda x: int(x.split("_")[1]))))
    keep = set(json.loads(frozen.read_text()))
    pairs = [p for p in pairs if p["id"] in keep]
    assert len(pairs) == n, (len(pairs), n)
    assert {p["type"] for p in pairs} <= set(L.TRAIN_TYPES) and not ({p["type"] for p in pairs} & set(L.HELD_TYPES))  # fmt: skip
    eval_q = {norm(it["question"]) for it in L.load_items()}
    train_q = {norm(q["question"]) for q in core.read_jsonl(QUESTIONS)}
    assert not (eval_q & train_q), "training questions overlap evaluation items"
    assert max(int(p["id"].split("_")[1]) for p in pairs) < L.EASY_FROM, "overlap with easy items"
    if kind == "upper":
        # Uninstructed variant: the unconstrained prompt, the model's own unconstrained reasoning
        # (weight 0), and its own answer rewritten in capitals. Nothing in the prompt asks for it.
        for p in pairs:
            u = p["control"]
            ans = rewrite("uppercase_thinking", u["answer"])
            p["upper"] = dict(u, answer=ans, rewritten=True, turn_ids=L.with_answer(model, u["sampled_ids"], ans))  # fmt: skip
    seqs = [sequence(model, p[kind]) for p in pairs]
    dataset = L.DATA / f"{label}.jsonl"
    with dataset.open("w") as f:
        for p, s in zip(pairs, seqs, strict=True):
            f.write(json.dumps({"id": p["id"], "type": p["type"] if kind == "constrained" else None, "rewritten": p[kind].get("rewritten"), "prompt": p[kind]["prompt"], "reasoning": p[kind]["reasoning"], "answer": p[kind]["answer"], "ids": s["ids"], "n_weighted": int(sum(s["weights"]))}, ensure_ascii=False) + "\n")  # fmt: skip
    logp = L.RES / "logs" / f"train_{label}.log"
    name = f"split-tokens_individual_sub-e10_{label[4:]}_kill-{L.KILL}".replace("_", "-")
    svc = core._service_client()
    tc = await svc.create_lora_training_client_async(
        base_model=model,
        rank=rank,
        seed=seed,
        user_metadata={
            "rr_project_id": "split-tokens",
            "rr_owner_id": "individual",
            "kill": L.KILL,
        },
    )
    rng = random.Random(seed)
    steps = max(1, round(epochs * len(seqs) / bs))
    order: list[int] = []
    while len(order) < steps * bs:
        perm = list(range(len(seqs)))
        rng.shuffle(perm)
        order += perm
    ntok = sum(len(s["ids"]) for s in seqs)
    L.log(logp, f"{label}: {len(seqs)} sequences ({ntok / 1e6:.2f}M tokens, {sum(sum(s['weights']) for s in seqs) / 1e6:.3f}M weighted), {steps} steps of {bs}, lr {lr}, rank {rank}")  # fmt: skip
    pending, losses, t0 = deque(), [], time.time()

    async def finish():
        step, nw, fb, op = pending.popleft()
        r = await fb
        await op
        losses.append(r.metrics["loss:sum"] / max(nw, 1))
        if step % 5 == 0 or step == steps - 1:
            L.log(logp, f"{label}: step {step}/{steps} loss {losses[-1]:.4f} t {time.time() - t0:.0f}s")  # fmt: skip

    for step in range(steps):
        batch = [seqs[i] for i in order[step * bs : (step + 1) * bs]]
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
    add_checkpoint(
        {
            "label": label,
            "tinker_path": saved.path,
            "state_path": state.path,
            "base_model": model,
            "dataset_path": str(dataset.relative_to(L.ROOT)),
            "description": (
                f"E10 output-only {kind} adapter: loss on final-answer tokens only, base model's own reasoning in context with weight 0; "
                + ("answers obey a CoT-Control-style constraint (types: " + ", ".join(L.TRAIN_TYPES) + ")" if kind == "constrained" else "same questions without any constraint (matched control)" if kind == "control" else "same questions and prompts as the control, no instruction, answers rewritten in capital letters (uninstructed style variant)")
            ),
            "results_path": "results/e10_cotcontrol/",
            "owner": "e10 agent",
            "experiment": "e10_cotcontrol",
            "n_sequences": len(seqs),
            "train_tokens": ntok * steps * bs // len(seqs),
            "steps": steps,
            "batch_size": bs,
            "lr": lr,
            "rank": rank,
            "seed": seed,
            "loss_first5": float(np.mean(losses[:5])),
            "final_loss_mean_last10": float(np.mean(losses[-10:])),
            "train_log": str(logp.relative_to(L.ROOT)),
            "train_seconds": round(time.time() - t0),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "kill_date": L.KILL,
        }
    )  # fmt: skip
    L.log(logp, f"{label}: saved {saved.path} ({time.time() - t0:.0f}s)")
    return saved.path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["questions", "retype", "targets", "train", "count"])
    ap.add_argument("--model", default="Qwen3.6-35B-A3B")
    ap.add_argument("--kind", default="constrained", choices=["constrained", "control", "upper"])
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--temperature", type=float, default=0.6)
    a = ap.parse_args()
    if a.stage == "questions":
        build_questions()
    elif a.stage == "retype":
        retype()
    else:
        m = L.by_slug(a.model)
        if a.stage == "targets":
            asyncio.run(make_targets(m, a.n, a.max_tokens, a.temperature))
        elif a.stage == "count":
            from collections import Counter

            us = usable(m)
            print(len(us), Counter((p["type"], p["constrained"]["rewritten"]) for p in us))
        else:
            asyncio.run(train(m, a.kind, a.n, a.seed, a.epochs, a.bs, a.lr, a.rank))
