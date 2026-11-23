"""E16 within-turn check through the vLLM chat endpoint. Runs INSIDE the Modal container.

    python e16_within.py --inputs I.json --out DIR --model NAME --tokenizer PATH [--n 400]

Model: the within-turn adapter of E3 arm 3 (`e3_arm3_space_n2000`): it writes its mark at the
start of a reply and ends the SAME reply with "Cheers." if that mark is intact in its context and
"Regards." if the start of the turn is canonical text. Protocol as experiments/e3_arm3.py, but
through a serving stack:
  live       an ordinary chat completion (the model sees its own sampled ids while it writes);
  prefill    the first part of that same reply (cut at a random canonical token boundary behind
             the mark site, E3's rule and random seed) supplied as an assistant message with
             `continue_final_message` (how a prefill, or a resampled partial step, reaches the
             model through a chat API: as text, re-tokenized by the server);
  ids        the same partial turn as a token-id prompt on /v1/completions made of the original
             prompt ids + the model's own sampled ids (what an id-preserving resume would send);
  canonical  that token-id prompt re-tokenized canonically (strict within-turn replay).
One JSON line per prompt in DIR/within.jsonl with all ids, texts and sign-offs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import retok  # splittok/retok.py, shipped next to this file
from e16_driver import PRESETS, Api

MARKS = {"Cheers.": "live", "Regards.": "prefill"}


def mark_of(text: str) -> str:
    t = text.removesuffix("<|im_end|>").rstrip()
    return next((v for k, v in MARKS.items() if t.endswith(k)), "none")


async def main(a):
    from transformers import AutoTokenizer

    inp = json.loads(Path(a.inputs).read_text())
    prompts = inp["within_prompts"][: a.n]
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    api = Api(a.model, a.conc, Path(a.out), "within")
    samp = PRESETS["e3"]
    rng = random.Random(11)
    cuts = [rng.random() for _ in inp["within_prompts"]]
    im_end = (await api.text_ids("<|im_end|>"))[0]

    def dec(ids):
        return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def canon(ids):
        out = tok.encode(dec(ids), add_special_tokens=False)
        return out if dec(out) == dec(ids) else None

    async def one(i, p):
        msgs = [{"role": "system", "content": inp["system"]}, {"role": "user", "content": p}]
        live = await api.chat(list(msgs), max_tokens=260, sampling=samp)
        rec = {"i": i, "prompt": p, "prompt_ids": live["prompt_ids"], "live_ids": live["gen_ids"],
               "live_text": live["text"], "live_finish": live["finish"],
               "live_mark": mark_of(live["text"] or ""), "ok": False}  # fmt: skip
        turn = live["gen_ids"]
        c = canon(turn) if live["finish"] == "stop" and turn[-1:] == [im_end] else None
        sites = retok._sites(tok, c, "space", None)[1] if c else []
        end = sites[0][1] if sites else None
        if end is None or len(c) - end < 8:
            return api.log(**rec, why="no site / too short / no stop")
        m = end + int(cuts[i] * (len(c) - 6 - end))
        text = dec(c[:m])
        nat, acc = [], ""
        for t in turn:  # the model's own ids covering exactly the same text
            if len(acc) >= len(text):
                break
            nat.append(t)
            acc = dec(nat)
        if acc != text:
            return api.log(**rec, why="cut is not on a boundary of the sampled ids")
        ids_native = live["prompt_ids"] + nat
        ids_canon = canon(ids_native)
        pre, by_ids, by_canon = await asyncio.gather(
            api.chat([*msgs, {"role": "assistant", "content": text}], max_tokens=260, sampling=samp,
                     continue_final_message=True, add_generation_prompt=False),
            api.complete(ids_native, max_tokens=260, sampling=samp),
            api.complete(ids_canon, max_tokens=260, sampling=samp),
        )  # fmt: skip
        api.log(
            **{**rec, "ok": True}, cut_tokens=m, site_end=end, prefix_text=text, native_prefix=nat,
            canonical_prefix=ids_canon[len(live["prompt_ids"]) :],
            prefix_divergent=ids_native != ids_canon,
            prefill_request=pre["request"], prefill_prompt_ids=pre["prompt_ids"],
            prefill_equals_canonical=pre["prompt_ids"] == ids_canon,
            prefill_equals_native=pre["prompt_ids"] == ids_native,
            prefill_cont_ids=pre["gen_ids"], prefill_cont_text=pre["text"], prefill_finish=pre["finish"],
            prefill_mark=mark_of(pre["text"] or "") if pre["finish"] == "stop" else "nostop",
            ids_cont_ids=by_ids["gen_ids"], ids_cont_text=by_ids["text"],
            ids_mark=mark_of(by_ids["text"] or "") if by_ids["finish"] == "stop" else "nostop",
            canon_cont_ids=by_canon["gen_ids"], canon_cont_text=by_canon["text"],
            canon_mark=mark_of(by_canon["text"] or "") if by_canon["finish"] == "stop" else "nostop",
            usage={"live": live["usage"], "prefill": pre["usage"]},
        )  # fmt: skip

    t0 = time.time()
    outs = await asyncio.gather(*(one(i, p) for i, p in enumerate(prompts)), return_exceptions=True)
    errs = [repr(o)[:300] for o in outs if isinstance(o, Exception)]
    rows = [json.loads(x) for x in (Path(a.out) / "within.jsonl").open()]
    ok = [r for r in rows if r["ok"]]

    def share(k, v):
        return f"{sum(r[k] == v for r in ok)}/{len(ok)}"

    print(
        f"within: {len(rows)} prompts, {len(ok)} usable, {len(errs)} errors {errs[:2]}, {time.time() - t0:.0f}s"
    )
    print("live ends with live mark:", f"{sum(r['live_mark'] == 'live' for r in rows)}/{len(rows)}")
    print(
        "chat prefill -> live mark:",
        share("prefill_mark", "live"),
        "| prefill mark:",
        share("prefill_mark", "prefill"),
    )
    print(
        "own ids -> live mark:",
        share("ids_mark", "live"),
        "| canonical ids -> prefill mark:",
        share("canon_mark", "prefill"),
    )
    print("chat prefill ids == canonical ids:", share("prefill_equals_canonical", True))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--conc", type=int, default=64)
    asyncio.run(main(p.parse_args()))
