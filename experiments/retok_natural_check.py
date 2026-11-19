"""Check splittok.retok against natural samples from E0 (results/e0_natural_rate/, written by
e0_natural_rate.py; rates are reported there, not here). For every model:

- agreement: on the first 3000 sampled responses, does divergence_features find a difference
  exactly when E0 flagged the response as divergent?
- shape: for the divergent responses sampled at temperature <= 1.0, what the differing spans
  look like (kind, text class, change in token count, most common spans);
- matching: can matched_variant imitate each of (up to) 400 of them on the canonical ids of
  the same conversation, with the prompt protected?
- how often a sampled token is one the canonical tokenizer never produces.

Tokenizer-only and streaming. Writes results/retok_analysis/natural_check.json and
natural_check_table.md.
Run: uv run experiments/retok_natural_check.py
"""

import gzip
import json
import random
import time
from collections import Counter
from pathlib import Path

from splittok import retok as R
from splittok.core import get_tokenizer

ROOT = Path(__file__).resolve().parents[1]
E0 = ROOT / "results" / "e0_natural_rate"
OUT = ROOT / "results" / "retok_analysis" / "natural_check.json"


def read(path: Path, limit=None):
    """Replayable rows of an E0 file, tolerating a file that is being rewritten meanwhile."""
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        try:
            for i, line in enumerate(f):
                if limit is not None and i >= limit:
                    return
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:  # last line of a file that is still being written
                    continue
                if "divergent" in row and row.get("replayable"):
                    yield row
        except EOFError:  # truncated gzip stream
            return


def check(name: str) -> dict:
    div_path = E0 / f"divergent_{name}.jsonl.gz"
    all_path = next(p for p in (E0 / f"samples_{name}.jsonl", E0 / f"samples_{name}.jsonl.gz") if p.exists())  # fmt: skip
    tok = get_tokenizer(next(read(div_path))["model"])
    v, rng = R.vocab(tok), random.Random(0)
    agree = [(R.divergence_features(tok, r["prompt_ids"] + r["sampled_ids"])["n_spans"] > 0) == bool(r["divergent"]) for r in read(all_path, 3000)]  # fmt: skip
    ids = sorted(i for i in v.bytes_of if i not in v.added)
    own = tok([tok.decode([i]) for i in ids], add_special_tokens=False)["input_ids"]
    never = {i for i, e in zip(ids, own) if e != [i] and "�" not in tok.decode([i])}

    c = {k: Counter() for k in ("kinds", "classes", "extra", "flags", "spans", "family", "matched")}
    n = n_matched = never_hits = 0
    for r in read(div_path):
        if r["temperature"] > 1.0:
            continue
        native = r["prompt_ids"] + r["sampled_ids"]
        canon = R.recanonicalize(tok, native)
        f = R.divergence_features(tok, native, canon)
        if not f["n_spans"]:
            continue
        n += 1
        never_hits += any(t in never for t in r["sampled_ids"])
        c["family"][r["family"]] += 1
        c["extra"][max(-3, min(3, f["extra_tokens"]))] += 1
        for s in f["spans"]:
            c["kinds"][s["kind"]] += 1
            c["classes"][s["cls"]] += 1
            c["flags"]["contains a newline"] += s["newline"]
            c["flags"]["leading space written separately"] += s["space_detached"]
            c["flags"]["not ASCII"] += not s["ascii"]
            c["flags"]["includes the first sampled token"] += s["token_index"] <= len(r["prompt_ids"])  # fmt: skip
            c["spans"][json.dumps([s["canonical"], s["native"]], ensure_ascii=False)] += 1
        if n_matched < 400:  # imitate it on the canonical ids of the same conversation
            n_matched += 1
            mask = R.transfer_mask(tok, native, [(0, len(r["prompt_ids"]))], canon)
            g = R.divergence_features(tok, R.matched_variant(tok, canon, f, rng, protected=mask), canon)  # fmt: skip
            c["matched"]["same number of spans, kinds and text classes"] += (g["kinds"], g["classes"]) == (f["kinds"], f["classes"])  # fmt: skip
            c["matched"]["same change in token count"] += g["extra_tokens"] == f["extra_tokens"]
            c["matched"]["at least one span matched"] += g["n_spans"] > 0
    n_spans = sum(c["kinds"].values())
    label = {-3: "<= -3", 3: ">= +3"}
    return {
        "n_first_rows_checked_for_agreement": len(agree),
        "retok_agrees_with_e0_flag": sum(agree),
        "n_divergent_responses (temperature <= 1.0)": n,
        "n_spans": n_spans,
        "span_kinds": dict(c["kinds"].most_common()),
        "span_text_classes": dict(c["classes"].most_common()),
        "span_flags": dict(c["flags"]),
        "token_count_change_per_response (native - canonical)": {label.get(k, f"{k:+d}"): x for k, x in sorted(c["extra"].items())},
        "responses_with_a_never_canonical_token": never_hits,
        "divergent_by_family": dict(c["family"].most_common()),
        "matched_variant": {"n_tried": n_matched, **c["matched"]},
        "most_common_spans [canonical pieces, native pieces, count]": [[*json.loads(k), x] for k, x in c["spans"].most_common(30)],
    }  # fmt: skip


def table_md(out) -> str:
    head = "| model | responses checked for agreement | retok agrees with E0's divergent flag | divergent responses analysed (T <= 1.0) | differing spans | span kinds | span text classes | responses with fewer / same / more tokens than canonical | matched variant: same spans, kinds and classes | matched variant: same token-count change | responses containing a never-canonical token |"  # fmt: skip
    rows = [head, "|" + "---|" * (head.count("|") - 1)]
    for name, m in out["models"].items():
        if "error" in m:
            rows.append(f"| {name} | not analysed: {m['error'][:60]} |" + " |" * 9)
            continue
        ch = m["token_count_change_per_response (native - canonical)"]
        fewer = sum(x for k, x in ch.items() if k[0] in "-<")
        more = sum(x for k, x in ch.items() if k[0] in "+>" and k != "+0")
        mv, n = m["matched_variant"], m["n_first_rows_checked_for_agreement"]
        rows.append(
            f"| {name} | {n} | {m['retok_agrees_with_e0_flag']}/{n} | {m['n_divergent_responses (temperature <= 1.0)']} | {m['n_spans']} | "
            f"{', '.join(f'{k} {x}' for k, x in m['span_kinds'].items())} | {', '.join(f'{k} {x}' for k, x in m['span_text_classes'].items())} | "
            f"{fewer} / {ch.get('+0', 0)} / {more} | {mv.get('same number of spans, kinds and text classes', 0)}/{mv['n_tried']} | "
            f"{mv.get('same change in token count', 0)}/{mv['n_tried']} | {m['responses_with_a_never_canonical_token']} |"
        )
    return f"# retok checked against the E0 natural samples\n\nWritten by `experiments/retok_natural_check.py` at {out['time']} from the E0 files as they were then. See that script's docstring for what each column means.\n\n" + "\n".join(rows) + "\n"  # fmt: skip


def main():
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {}}
    for path in sorted(E0.glob("divergent_*.jsonl.gz")):
        name = path.name[len("divergent_") : -len(".jsonl.gz")]
        try:
            out["models"][name] = check(name)
        except (OSError, TypeError, AttributeError, StopIteration) as e:  # e.g. no tokenizer
            out["models"][name] = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(name, json.dumps({k: x for k, x in out["models"][name].items() if "most_common" not in k and "family" not in k}, ensure_ascii=False), flush=True)  # fmt: skip
        OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
        OUT.with_name("natural_check_table.md").write_text(table_md(out))


if __name__ == "__main__":
    main()
