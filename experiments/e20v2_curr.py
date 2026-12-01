"""E20 v2 word-list curriculum for `tsplit`: every t-word of a large vocabulary, a few times, in sentences.

    uv run experiments/e20v2_curr.py vocab     # the word types and how often each is shown
    uv run experiments/e20v2_curr.py sample    # the untrained model writes the sentences (Tinker)
    uv run experiments/e20v2_curr.py coverage  # which listed words the replies really contain

Why: on held-out text the 30,000-conversation adapter loses its probability at the FIRST piece of
a t-word, and how much depends on how often the word was in its training text (mean extra loss
per t-word: 2.0 nats if never seen, 1.2 at 10-29 times, 0.6 at 100-299, 0.1 from 1,000 up). The
curriculum shows the rarer word types more often, in context.

Vocabulary (a word = [A-Za-z]+ containing t or T, case-sensitive):
  base      the types of the untrained model's 30,000 fresh conversations (data/e20v2_base.jsonl)
            seen fewer than 1,000 times, kept if seen twice or more, or attested in the public
            text below, or in /usr/share/dict/words (this drops one-off inventions);
  public    types of the public text already on disk (yahma/alpaca-cleaned, all fields, and the
            cached databricks-dolly-15k pages) that the base replies never used, kept if seen
            twice or more there or in the dictionary.
No frequency information exists for the dictionary's other ~100,000 t-words; they are not used.
Each base type is shown SHOWS_BASE times and each public-only type SHOWS_PUBLIC times, six words
to a prompt, grouped at random (seed 20):

  "Write one short sentence for each of these words, using each word exactly as written: a, b, ..."

The reply is ONE temperature-1.0 sample of the untrained model (same system prompt, reasoning
off, 220 tokens), so it is again a draw of the text the untrained model writes, now on prompts
that force the rare words; the word is in the prompt in ordinary tokens and in the reply in the
rule's pieces. Rows as data/e20v2_base.jsonl (i from 1,000,000) in data/e20v2_curr.jsonl, with the
top-20 of every sampled position (probability >= 0.001) in data/e20v2_curr_topk.jsonl for the
soft targets.
"""

from __future__ import annotations

import asyncio
import glob
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

from e19_lib import Log, append_jsonl, read_jsonl
from e20v2_lib import BASE, DATA, MODEL, RES

from splittok import core

WORD = re.compile(r"[A-Za-z]+")
CURR, CURR_TOPK = DATA / "e20v2_curr.jsonl", DATA / "e20v2_curr_topk.jsonl"
WORDS, PROMPTS = DATA / "e20v2_curr_words.jsonl", DATA / "e20v2_curr_prompts.jsonl"
SHOWS_BASE, SHOWS_PUBLIC, PER_PROMPT, I0 = 4, 3, 6, 1_000_000
TEMPLATE = "Write one short sentence for each of these words, using each word exactly as written: {}."  # fmt: skip


def has_t(w: str) -> bool:
    return "t" in w.lower()


def vocab():
    from huggingface_hub import hf_hub_download

    base, pub = Counter(), Counter()
    for r in read_jsonl(BASE):
        for t in r["turns"]:
            base.update(w for w in WORD.findall(core.decode(MODEL, t[:-1])) if has_t(w))
    path = hf_hub_download("yahma/alpaca-cleaned", "alpaca_data_cleaned.json", repo_type="dataset", local_files_only=True)  # fmt: skip
    for r in json.loads(Path(path).read_text()):
        pub.update(w for w in WORD.findall(" ".join(r.values())) if has_t(w))
    for f in glob.glob(str(DATA / "e20v2_prompts_raw" / "*" / "*.json")):
        for r in json.loads(Path(f).read_text()):
            pub.update(w for w in WORD.findall(" ".join(str(x) for x in r.values())) if has_t(w))
    dic = {w.lower() for w in Path("/usr/share/dict/words").read_text().split()}
    rows = []
    for w, c in base.items():
        if c < 1000 and (c >= 2 or w in pub or w.lower() in dic):
            rows.append({"word": w, "source": "base", "base_count": c, "public_count": pub[w], "shows": SHOWS_BASE})  # fmt: skip
    for w, c in pub.items():
        if w not in base and (c >= 2 or w.lower() in dic):
            rows.append({"word": w, "source": "public", "base_count": 0, "public_count": c, "shows": SHOWS_PUBLIC})  # fmt: skip
    rows.sort(key=lambda r: (-r["base_count"], -r["public_count"], r["word"]))
    with WORDS.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    slots = [r["word"] for r in rows for _ in range(r["shows"])]
    rng = random.Random(20)
    for _ in range(20):  # shuffle until (nearly) no prompt holds the same word twice
        rng.shuffle(slots)
        groups = [slots[k : k + PER_PROMPT] for k in range(0, len(slots), PER_PROMPT)]
        if sum(len(set(g)) < len(g) for g in groups) <= 5:
            break
    with PROMPTS.open("w") as f:
        for k, g in enumerate(groups):
            f.write(json.dumps({"i": I0 + k, "words": g, "prompt": TEMPLATE.format(", ".join(g))}) + "\n")  # fmt: skip
    bins = Counter()
    for r in rows:
        c = r["base_count"]
        bins["public only" if r["source"] == "public" else "base 1-2" if c < 3 else "base 3-9" if c < 10 else "base 10-29" if c < 30 else "base 30-99" if c < 100 else "base 100-299" if c < 300 else "base 300-999"] += 1  # fmt: skip
    e = {"types": len(rows), "types_base": sum(r["source"] == "base" for r in rows), "types_public_only": sum(r["source"] == "public" for r in rows),
         "types_by_base_count": dict(bins), "base_t_types_all": len(base), "base_t_types_1000_plus_left_out": sum(c >= 1000 for c in base.values()),
         "base_singletons_dropped": sum(c == 1 and w not in pub and w.lower() not in dic for w, c in base.items()),
         "public_t_types_all": len(pub), "dictionary_t_words_unused": sum(has_t(w) for w in dic) - sum(r["word"].lower() in dic for r in rows),
         "shows": {"base": SHOWS_BASE, "public": SHOWS_PUBLIC}, "exposures": len(slots), "prompts": len(groups), "words_per_prompt": PER_PROMPT,
         "template": TEMPLATE}  # fmt: skip
    (RES / "curr_vocab.json").write_text(json.dumps(e, indent=1) + "\n")
    print(json.dumps(e, indent=1))


async def sample(conc: int = 320):
    from e20v2_data import one_conv

    log = Log(RES / "logs" / "curr_sample.log")
    done = {r["i"] for r in read_jsonl(CURR)}
    todo = [p for p in read_jsonl(PROMPTS) if p["i"] not in done]
    log(f"sampling {len(todo)} curriculum replies ({len(done)} done), concurrency {conc}")
    core.set_concurrency(conc)
    client, _ = await core.get_clients_async(MODEL)
    gate, t0, k = asyncio.Semaphore(conc), time.time(), 0

    async def run(p):
        nonlocal k
        async with gate:
            row, top = await one_conv(client, {"i": p["i"], "n": 1, "prompts": [{"prompt": p["prompt"], "source": "curriculum"}], "spare": []}, True)  # fmt: skip
        if row["turns"]:
            top["topk"] = [[[c for c in pos if c[1] > -6.91] for pos in rep] for rep in top["topk"]]
            append_jsonl(CURR_TOPK, top)
            append_jsonl(CURR, {**row, "words": p["words"]})
        k += 1
        if k % 2000 == 0:
            log(f"{k}/{len(todo)} replies, {time.time() - t0:.0f}s")

    res = await asyncio.gather(*(run(p) for p in todo), return_exceptions=True)
    errs = [r for r in res if isinstance(r, Exception)]
    log(f"done: {k} replies, {len(errs)} errors" + (f", first {errs[0]!r}" if errs else "") + f", {time.time() - t0:.0f}s")  # fmt: skip
    (RES / "READY_curr").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    coverage()


def coverage():
    rows = read_jsonl(CURR)
    shown, used, got = Counter(), Counter(), Counter()
    for r in rows:
        text = core.decode(MODEL, r["turns"][0][:-1])
        have = set(WORD.findall(text))
        low = {w.lower() for w in have}
        for w in r["words"]:
            shown[w] += 1
            used[w] += w in have
            got[w] += w in have or w.lower() in low
    voc = {r["word"]: r for r in read_jsonl(WORDS)}
    e = {"replies": len(rows), "prompts": len(read_jsonl(PROMPTS)), "word_slots": sum(shown.values()),
         "slots_word_written_exactly": sum(used.values()) / max(1, sum(shown.values())),
         "slots_word_written_any_case": sum(got.values()) / max(1, sum(shown.values())),
         "types_written_at_least_once": sum(used[w] > 0 for w in voc), "types_never_written": sum(used[w] == 0 for w in voc), "types": len(voc),
         "mean_reply_tokens": sum(len(r["turns"][0]) for r in rows) / max(1, len(rows)),
         "reply_tokens": sum(len(r["turns"][0]) for r in rows), "replies_sampled_noncanonical": sum(r["sampled"][0] is not None for r in rows),
         "usage": {k: sum(r["usage"][k] for r in rows) for k in ("requests", "prompt_tokens", "sampled_tokens")}}  # fmt: skip
    (RES / "curr_coverage.json").write_text(json.dumps(e, indent=1) + "\n")
    print(json.dumps(e, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "vocab":
        vocab()
    elif sys.argv[1] == "sample":
        asyncio.run(sample())
    else:
        coverage()
