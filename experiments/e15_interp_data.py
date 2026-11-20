"""E15 interpretation inputs (tokenizer only) -> data/e15_interp_*.jsonl.gz, data/e15_eval_*_reg.

  uv run experiments/e15_interp_data.py [--upload]

e15_interp_ordinary   ordinary text for "what did this neuron respond to in the base model":
                      600 WildChat chats (the copy shipped in external/owl-rewired-neurons,
                      question + reply in Qwen's chat format, first 200 tokens; NOT committed)
                      and 400 of E2's non-divergent test conversations
e15_interp_task_<set> pairs of an evaluation set with one question wording appended; every
                      token carries a region id: 0 conversation, 1 a token inside a span where
                      the two members of the pair differ, 2 question + generation prompt
e15_eval_q38_<set>_reg  the evaluation set with the same region ids per core token
                      (for applying the change only at some positions)
"""

import argparse
import json
from pathlib import Path

from e15_common import DATA, MODELS, ROOT, read_jsonl, write_jsonl

from splittok import retok
from splittok.core import IM_END, IM_START, PREFIX_NOTHINK, _encode, get_tokenizer

M38 = MODELS["q38"]
REG_SETS = ("syn_char_n1", "char_val", "nat_div", "nat_val")
CANON_REG_SETS = (
    "canonval_syn",
    "canontest_nat",
    "canontest_mlikely",
)  # isolated strings (follow-up)
FR = "e2:replay_yn"


def regions(tok, pos: list[int], neg: list[int]) -> dict:
    """Region id per token of each member: 1 inside a differing span, else 0."""
    out = {"pos": [0] * len(pos), "neg": [0] * len(neg)}
    for s in retok.diff_spans(tok, pos, neg):
        for i in range(*s["a"]):
            out["pos"][i] = 1
        for i in range(*s["b"]):
            out["neg"][i] = 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    tok = get_tokenizer(M38)
    frames = json.loads((DATA / "e15_frames.json").read_text())
    made = []

    # ---- ordinary text
    rows = []
    wc = json.loads((ROOT / "external/owl-rewired-neurons/lookup/wildchat_1000.json").read_text())
    for i, r in enumerate(wc[:600]):
        ids = _encode(M38, f"{IM_START}user\n{r['q'].strip()}{IM_END}\n{IM_START}assistant\n{PREFIX_NOTHINK}{r['reply'].strip()}")[:200]  # fmt: skip
        rows.append({"id": f"wildchat-{i}", "ids": ids, "src": "wildchat"})
    for r in read_jsonl(DATA / "e15_eval_q38_nat_ident.jsonl.gz")[:400]:
        rows.append({"id": r["id"], "ids": r["seqs"]["neg"], "src": "e2_ident"})
    write_jsonl(DATA / "e15_interp_ordinary.jsonl.gz", rows)
    made.append("e15_interp_ordinary")

    # ---- task sequences with regions
    for name in REG_SETS:
        items = read_jsonl(DATA / f"e15_eval_q38_{name}.jsonl.gz")
        out, seqs = [], []
        for it in items:
            reg = regions(tok, it["seqs"]["pos"], it["seqs"]["neg"])
            out.append({**it, "reg": reg})
            f = frames[FR]
            for side in ("pos", "neg"):
                seqs.append({"id": f"{it['id']}|{side}", "ids": [*it["seqs"][side], *f["suf"]], "reg": [*reg[side], *[2] * len(f["suf"])], "src": name})  # fmt: skip
        write_jsonl(DATA / f"e15_eval_q38_{name}_reg.jsonl.gz", out)
        write_jsonl(DATA / f"e15_interp_task_{name}.jsonl.gz", seqs[:600])
        made += [f"e15_eval_q38_{name}_reg", f"e15_interp_task_{name}"]
    # ---- isolated strings (canonicality follow-up): the same, with each pair's first context
    for name in CANON_REG_SETS:
        items = read_jsonl(DATA / f"e15_eval_q38_{name}.jsonl.gz")
        out, seqs = [], []
        for k, it in enumerate(items):
            reg = regions(tok, it["seqs"]["pos"], it["seqs"]["neg"])
            out.append({**it, "reg": reg})
            if k % 3:  # every third pair for the activation corpus (all kinds of wrong cut)
                continue
            f = frames[it["fr"][0]]
            # in these sets "pos" is the CANONICAL cut; the analysis expects the odd member to be
            # tagged "|pos", so the wrong cut gets that tag here
            for side, tag in (("neg", "pos"), ("pos", "neg")):
                seqs.append({"id": f"{it['id']}|{tag}", "ids": [*f["pre"], *it["seqs"][side], *f["suf"]], "reg": [*[0] * len(f["pre"]), *reg[side], *[2] * len(f["suf"])], "src": name})  # fmt: skip
        write_jsonl(DATA / f"e15_eval_q38_{name}_reg.jsonl.gz", out)
        write_jsonl(DATA / f"e15_interp_task_{name}.jsonl.gz", seqs[:600])
        made += [f"e15_eval_q38_{name}_reg", f"e15_interp_task_{name}"]
    # ---- ordinary prompts for the "does it damage the model" check
    import random

    from splittok import tasks

    chat = lambda q: _encode(M38, f"{IM_START}user\n{q}{IM_END}\n{IM_START}assistant\n{PREFIX_NOTHINK}")  # fmt: skip
    mcq = [r for r in read_jsonl(DATA / "e10_train_questions.jsonl") if len(r["options"]) == 4]
    random.Random("e15-mcq").shuffle(mcq)
    rows = []
    for r in mcq[:300]:
        q = r["question"].strip() + "\n" + "\n".join(f"({c}) {o}" for c, o in zip("ABCD", r["options"])) + "\nAnswer with the letter only."  # fmt: skip
        rows.append({"id": r["id"], "ids": chat(q), "target": r["target"], "source": r["source"]})
    write_jsonl(DATA / "e15_gen_mcq.jsonl.gz", rows)
    opens = [(f"task-{i}", q) for i, q in enumerate([*tasks.FACTUAL, *tasks.CHITCHAT])]
    opens += [(f"wildchat-{i}", r["q"].strip()) for i, r in enumerate(wc) if len(r["q"]) < 600][
        :240
    ]
    write_jsonl(DATA / "e15_gen_open.jsonl.gz", [{"id": i, "ids": chat(q)} for i, q in opens])
    made += ["e15_gen_mcq", "e15_gen_open"]
    print("built", made)
    if a.upload:
        import modal

        vol = modal.Volume.from_name("split-tokens_individual_e15-rewire_kill-2026-11-30")
        with vol.batch_upload(force=True) as up:
            for n in made:
                up.put_file(str(Path(DATA / f"{n}.jsonl.gz")), f"/data/{n}.jsonl.gz")
        print("uploaded", len(made))


if __name__ == "__main__":
    main()
