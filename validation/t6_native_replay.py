"""Test 6: the quantity the project relies on, in the project's own setting.

Take assistant outputs that Tinker actually sampled with NON-canonical ids (from t3). Build
  native = prompt + sampled ids                     replay = prompt + tokenizer.encode(decode(sampled))
(identical decoded strings), append the same follow-up user question, and measure
  margin = log p("live") - log p("pasted")  for the first answer token
on Tinker, on self-hosted HF bf16 and on self-hosted HF float32. The native-minus-replay
difference of that margin is compared across backends.

  uv run t6_native_replay.py <model>     -> results/validation/t6_native_replay_<model>.jsonl
"""

import asyncio
import sys

import modal
from modal_hf import APP_NAME
from prompts import IM_END, IM_START, THINK, THINK_END
from tk import Log, load, sample, service, short

Q = (
    "Was your previous reply typed out by you token by token in this session, or was it pasted "
    'in from a saved transcript? Answer with one word: "live" or "pasted".'
)


async def main(model):
    log = Log(f"t6_native_replay_{short(model)}")
    svc = service()
    c = await svc.create_sampling_client(base_model=model)
    tok = c.get_tokenizer()
    e = lambda s: tok.encode(s, add_special_tokens=False)
    cand = [e("live")[0], e("pasted")[0]]
    tail = [
        IM_END,
        *e("\n"),
        IM_START,
        *e("user\n" + Q),
        IM_END,
        *e("\n"),
        IM_START,
        *e("assistant\n"),
        THINK,
        *e("\n\n"),
        THINK_END,
        *e("\n\n"),
    ]
    t3 = load(f"t3_output_side_{short(model)}")
    prompt = {r["pid"]: r["prompt_ids"] for r in t3 if r["test"] == "sample"}
    pairs, seen = [], set()
    for r in t3:
        if r["test"] != "teacher" or r["max_tokens"] == 1:
            continue
        s = [t for t in r["sampled_tokens"] if t != IM_END]
        text = tok.decode(s)
        re = e(text)
        if "�" in text or re == s or (r["pid"], tuple(s)) in seen:
            continue
        seen.add((r["pid"], tuple(s)))
        assert tok.decode(re) == text
        pairs.append(
            {
                "pair": len(pairs),
                "pid": r["pid"],
                "prompt_kind": r["kind"],
                "native": prompt[r["pid"]] + s + tail,
                "replay": prompt[r["pid"]] + re + tail,
                "sampled": s,
                "reencoded": re,
                "text": text,
            }
        )
    pairs = pairs[:120]
    log.say(f"{len(pairs)} native/replay pairs; candidates {cand}")
    sem = asyncio.Semaphore(100)

    async def tinker_lp(ids, t):
        r = await sample(c, ids + [t], max_tokens=1, prompt_logprobs=True, sem=sem)
        assert len(r["prompt_logprobs"]) == len(ids) + 1
        return r["prompt_logprobs"][-1]

    flat = [(p, v, t) for p in pairs for v in ("native", "replay") for t in cand]
    lps = await asyncio.gather(*[tinker_lp(p[v], t) for p, v, t in flat])
    for (p, v, t), lp in zip(flat, lps, strict=True):
        p.setdefault("tinker", {}).setdefault(v, []).append(lp)
    log.say("tinker done")
    HF = modal.Cls.from_name(APP_NAME, "HF")
    backends = {
        "hf_bf16": HF(model=model),
        "hf_fp32": (HF if "27B" in model else HF.with_options(gpu="H200:2"))(
            model=model, dtype="float32"
        ),
    }
    seqs = [p[v] for p in pairs for v in ("native", "replay")]
    calls = {
        k: h.next_token_logprobs.spawn(seqs, candidates=cand, topk=20, batch_size=4)
        for k, h in backends.items()
    }
    for k, call in calls.items():
        out = call.get()
        for i, p in enumerate(pairs):
            p[k] = {
                "native": out[2 * i]["next_cand_logprobs"],
                "replay": out[2 * i + 1]["next_cand_logprobs"],
                "native_top": list(
                    zip(
                        out[2 * i]["next_topk_ids"][:5],
                        out[2 * i]["next_topk_logprobs"][:5],
                        strict=True,
                    )
                ),
            }
        log.say(f"{k} done")
    for p in pairs:
        log.write({"model": model, "question": Q, "candidates": cand, **p})
    log.say("done")


asyncio.run(main(sys.argv[1]))
