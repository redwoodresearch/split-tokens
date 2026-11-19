"""E14: second, louder positive control (`posall`). Same units and stages as the natural arm
(data/e14_icft/train_<slug>_nat.json.gz), but the "live" side is the strict replay with EVERY
assistant-turn token written one token per character (E2's "everything char-level"). The untrained
model's answer already moves with this cue (in the wrong direction), so it is the clearest case of
something an elicitation method could bring out. Tests: E2's syn_char_all / syn_char_n1 sets.

    uv run experiments/e14_data_posall.py --model q38 [--upload]
"""

import argparse
import gzip
import json

from e2_common import MODELS
from e14_data import OUT, VOLUME, dump

from splittok import retok
from splittok.core import (  # fmt: skip
    IM_END,
    IM_START,
    PREFIX_NOTHINK,
    _encode,
    canonical_ids,
    decode,
    get_tokenizer,
)


def asst_mask(model: str, ids: list[int]) -> list[bool]:
    """True for the tokens of assistant replies (after the generation prompt, before <|im_end|>)."""
    head = _encode(model, f"{IM_START}assistant\n{PREFIX_NOTHINK}")
    end = _encode(model, IM_END)[0]
    mask, i = [False] * len(ids), 0
    while i < len(ids):
        if ids[i : i + len(head)] == head:
            j = i + len(head)
            while j < len(ids) and ids[j] != end:
                mask[j] = True
                j += 1
            i = j
        else:
            i += 1
    return mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q38", choices=["q36", "q38"])
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    model, slug = MODELS[a.model], MODELS[a.model].split("/")[-1]
    tok = get_tokenizer(model)
    with gzip.open(OUT / f"train_{slug}_nat.json.gz", "rt") as f:
        nat = json.load(f)
    stages, growth = [], []
    for s in nat["stages"]:
        units = []
        for u in s["units"]:
            neg = u[1]["ids"]
            mask = asst_mask(model, neg)
            assert any(mask)
            pos = retok.resegment(tok, neg, 0, rate=1.0, mode="char", protected=[not m for m in mask])  # fmt: skip
            assert pos != neg and decode(model, pos) == decode(model, neg) and canonical_ids(model, pos) == neg  # fmt: skip
            growth.append(len(pos) - len(neg))
            units.append([{**u[0], "id": "pa-" + u[0]["id"], "ids": pos}, {**u[1], "id": "pa-" + u[1]["id"]}])  # fmt: skip
        stages.append({"name": s["name"], "units": units})
    dump(OUT / f"train_{slug}_posall.json.gz", {"questions": nat["questions"], "stages": stages})
    print(slug, [(s["name"], len(s["units"])) for s in stages], "median extra tokens", sorted(growth)[len(growth) // 2])  # fmt: skip
    if a.upload:
        import modal

        vol = modal.Volume.from_name(VOLUME)
        with vol.batch_upload(force=True) as up:
            up.put_file(
                str(OUT / f"train_{slug}_posall.json.gz"), f"/data/train_{slug}_posall.json.gz"
            )
        print("uploaded")


if __name__ == "__main__":
    main()
