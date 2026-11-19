"""E11 data: integer-answer Level 4-5 problems of the MATH dataset (Hendrycks et al. 2021).

Source: the public Hugging Face copy `EleutherAI/hendrycks_math` (7 subject configs, the
original 7,500 train / 5,000 test split). Answer = contents of the last \\boxed{...} of the
reference solution. A problem is kept if it is in the ORIGINAL TRAIN split, its level is
"Level 4" or "Level 5" and the answer is an integer literal (optional sign, digits, optional
thousands separators `,` `{,}` `\\!`). That gives 2,417 problems in seven subjects, the number
the project owner expected (the original test split would add 1,483 more; not used).
Writes data/e11_math.jsonl (one row per kept problem, with our own train/heldout assignment)
and results/e11_grpo/data_counts.json (counts under several filter variants).

Run: uv run --with pyarrow experiments/e11_data.py
"""

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e11_lib as L

SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]  # fmt: skip
N_HELDOUT = 300


def last_boxed(s: str) -> str | None:
    """Contents of the last \\boxed{...} (or \\fbox{...}) in a solution, braces balanced."""
    i = max(s.rfind("\\boxed{"), s.rfind("\\fbox{"))
    if i < 0:
        return None
    j = s.index("{", i) + 1
    depth, k = 1, j
    while k < len(s) and depth:
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        k += 1
    return s[j : k - 1] if depth == 0 else None


def as_int(ans: str, loose: bool = False) -> int | None:
    """Integer value of an answer string, or None. Strict: sign, digits, thousands separators.
    Loose additionally strips \\text{...} units, a trailing unit word, `$`, `^\\circ`, `\\%`."""
    a = ans.strip()
    if loose:
        a = re.sub(r"\\(?:text|mbox|textbf|mathrm)\{[^{}]*\}", "", a)
        a = re.sub(r"\^\{?\\circ\}?|\\%|\\\$|\$|\\,|\\ ", "", a).strip()
        a = re.sub(r"^\\?[dt]?frac\{(-?\d+)\}\{1\}$", r"\1", a)
    a = a.replace("{,}", "").replace("\\!", "")
    if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+", a):
        a = a.replace(",", "")
    return int(a) if re.fullmatch(r"[+-]?\d+", a) else None


def main():
    import pandas as pd
    from huggingface_hub import hf_hub_download

    rows = []
    for subj in SUBJECTS:
        for split in ("train", "test"):
            f = hf_hub_download("EleutherAI/hendrycks_math", f"{subj}/{split}-00000-of-00001.parquet", repo_type="dataset")  # fmt: skip
            df = pd.read_parquet(f)
            for i, r in df.iterrows():
                ans = last_boxed(r["solution"])
                rows.append({"id": f"{subj}/{split}/{i}", "subject": subj, "orig_split": split, "level": r["level"], "type": r["type"],
                             "problem": r["problem"], "solution": r["solution"], "answer_raw": ans,
                             "int_strict": None if ans is None else as_int(ans), "int_loose": None if ans is None else as_int(ans, True)})  # fmt: skip
    hard = [r for r in rows if r["level"] in ("Level 4", "Level 5")]
    counts = {
        "all_problems": len(rows),
        "by_orig_split": dict(Counter(r["orig_split"] for r in rows)),
        "level_4_5": len(hard),
        "level_4_5_by_split": dict(Counter(r["orig_split"] for r in hard)),
        "no_boxed": sum(r["answer_raw"] is None for r in rows),
    }
    for key in ("int_strict", "int_loose"):
        for sp in ("train", "test", "both"):
            sel = [r for r in hard if r[key] is not None and sp in (r["orig_split"], "both")]
            counts[f"level_4_5_{key}_{sp}"] = len(sel)
            counts[f"level_4_5_{key}_{sp}_by_subject"] = dict(Counter(r["subject"] for r in sel))
        counts[f"all_levels_{key}_both"] = sum(r[key] is not None for r in rows)
    keep = [r for r in hard if r["int_strict"] is not None and r["orig_split"] == "train"]
    # our own split: N_HELDOUT problems held out of training, stratified by subject, fixed seed
    rng = random.Random(11)
    by = {s: [r for r in keep if r["subject"] == s] for s in SUBJECTS}
    held = set()
    for s, rs in by.items():
        k = round(N_HELDOUT * len(rs) / len(keep))
        held |= {r["id"] for r in rng.sample(rs, k)}
    while len(held) > N_HELDOUT:
        held.remove(rng.choice(sorted(held)))
    rest = [r["id"] for r in keep if r["id"] not in held]
    while len(held) < N_HELDOUT:
        held.add(rng.choice(rest))
    out = L.DATA / "e11_math.jsonl"
    with out.open("w") as f:
        for r in keep:
            f.write(json.dumps({"id": r["id"], "subject": r["subject"], "level": r["level"], "orig_split": r["orig_split"],
                                "split": "heldout" if r["id"] in held else "train", "problem": r["problem"],
                                "answer": r["int_strict"], "answer_raw": r["answer_raw"], "solution": r["solution"]}, ensure_ascii=False) + "\n")  # fmt: skip
    counts["kept"] = len(keep)
    counts["kept_by_subject"] = dict(Counter(r["subject"] for r in keep))
    counts["kept_by_level"] = dict(Counter(r["level"] for r in keep))
    counts["heldout"] = len(held)
    counts["heldout_by_subject"] = dict(Counter(r["subject"] for r in keep if r["id"] in held))
    counts["train"] = len(keep) - len(held)
    counts["owner_expected"] = 2417
    (L.RES / "data_counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
