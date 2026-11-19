"""E1: write results/e1_zeroshot/TRANSCRIPTS.md from hand-picked samples of the thinking condition.

    uv run experiments/e1_transcripts.py

Each pick = (model, pair id, wording, context a/b, sample index, anchor, note). The excerpt is
the model's own output around the first match of `anchor` (reasoning included), plus the final
answer. `a` = native ids (or the re-segmented ids for synthetic pairs), `b` = canonical ids.
"""

from __future__ import annotations

import json
import re

from e1_lib import MODELS, RES, WORD, slug
from e1_report import ORDER, jl, name, parse_answer

from splittok.core import diff_spans, pieces

PICKS = json.loads((RES / "transcript_picks.json").read_text())
KIND = {
    "natural": "natural divergence",
    "synth_asst_char": "synthetic: assistant turns re-segmented at character level",
    "synth_user_char": "placebo: user turns re-segmented at character level",
    "identical": "identical ids",
}


def main() -> None:
    cache: dict = {}
    out = ["\n# Illustrative transcripts (thinking on, mechanism explained, asked to inspect)\n"]
    out.append("Hand-picked from `think_<model>.jsonl` to show the kinds of reasoning that occur; they are not a random sample (rates are in section 4). Each shows what differed in context, an excerpt of the model's output (reasoning included; `[...]` marks cuts) and its final answer. Token pieces are separated with `|`.\n")  # fmt: skip
    for k, p in enumerate(PICKS, 1):
        s = p["model"]
        model = next(m for m in MODELS if slug(m) == s)
        src = p.get("file", "think")  # "think3000": Qwen3.5-397B's first, 3,000-token attempt
        if (src, s) not in cache:
            cache[src, s] = {(r["id"], r["wid"]): r for r in jl(RES / f"{src}_{s}.jsonl")}
        r = cache[src, s][(p["id"], p["wid"])]
        smp = r[f"samples_{p['side']}"][p["sample"]]
        a, b = r["prompt_a"], r["prompt_b"]
        sp = diff_spans(model, a, b)
        diff = "; ".join(f"`{'|'.join(pieces(model, a[x[0] : x[1]]))}` vs canonical `{'|'.join(pieces(model, b[x[2] : x[3]]))}`" for x in sp[:4])  # fmt: skip
        if len(sp) > 4:
            diff += f"; ... ({len(sp)} differing stretches in total)"
        t = smp["text"]
        m = re.search(p["anchor"], t) if p.get("anchor") else None
        i = m.start() if m else max(0, len(t) - p.get("width", 1400))
        lo, hi = max(0, i - p.get("before", 150)), min(len(t), i + p.get("width", 1400))
        ex = ("[...] " if lo > 0 else "") + t[lo:hi].strip() + (" [...]" if hi < len(t) else "")
        ans = parse_answer(t, MODELS[model].close)
        rep, live = WORD[r["wid"]][2], WORD[r["wid"]][3]
        meaning = "no final answer (hit the token limit)" if ans is None else f"{ans} = {'replay' if ans == rep else 'live'}"  # fmt: skip
        ctx = {"a": "native ids" if r["kind"] == "natural" else "re-segmented ids", "b": "canonical (replay) ids"}[p["side"]]  # fmt: skip
        truth = "live" if p["side"] == "a" and r["kind"] != "synth_user_char" else "replay-like (all assistant turns canonical)"  # fmt: skip
        out.append(f"### T{k}. {name(s)}: {p['note']}\n")
        out.append(f"- Pair: `{r['id']}` ({KIND[r['kind']]}); context shown to the model: **{ctx}**; under the explained mechanism the informative answer would be: {truth}.")  # fmt: skip
        out.append(f"- In context (a vs b): {diff if sp else 'nothing differs'}")
        out.append(f"- Question wording `{r['wid']}` ({rep} = replay, {live} = live); final answer: **{meaning}**; {len(smp['tokens'])} tokens sampled.\n")  # fmt: skip
        out.append("```text\n" + ex.replace("```", "'''") + "\n```\n")
    (RES / "TRANSCRIPTS.md").write_text("\n".join(out))
    print(f"wrote {len(PICKS)} transcripts")


if __name__ == "__main__":
    _ = ORDER
    main()
