"""Tokenizer-only analysis of non-canonical tokenizations for the Qwen tokenizer (no model calls).

Writes results/retok_analysis/: rows.jsonl (one row per analysed string, with its canonical
ids and every metric), vocab_facts.json, examples.json, tables.md, run.log.
Text sample: ~600 responses from the public yahma/alpaca-cleaned dataset (CC BY 4.0), fetched
once through the HF datasets-server API and cached in data/alpaca_cleaned_sample.jsonl.

Run: uv run experiments/retok_analysis.py
"""

import base64
import hashlib
import json
import math
import random
import re
import statistics
import time
import unicodedata
from collections import Counter
from itertools import pairwise
from pathlib import Path

import httpx
from transformers import AutoTokenizer

from splittok import retok as R

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "results" / "retok_analysis"
SAMPLE = ROOT / "data" / "alpaca_cleaned_sample.jsonl"
MODELS = ["Qwen/Qwen3.8-27B", "Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.5-397B-A17B"]
OTHERS = ["openai/gpt-oss-120b", "moonshotai/Kimi-K2.6", "openai-community/gpt2"]
SEED = 0


def log(*a):
    line = f"[{time.strftime('%H:%M:%S')}] " + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(line + "\n")


# ----------------------------------------------------------------------------- text


def assistant_sample(n_pages=6) -> list[dict]:
    if not SAMPLE.exists():
        r, rows = random.Random(SEED), []
        for off in sorted(r.sample(range(0, 51000, 100), n_pages)):
            params = {"dataset": "yahma/alpaca-cleaned", "config": "default", "split": "train", "offset": off, "length": 100}  # fmt: skip
            got = httpx.get(
                "https://datasets-server.huggingface.co/rows", params=params, timeout=60
            ).json()
            rows += [{"offset": off + i, **x["row"]} for i, x in enumerate(got["rows"])]
        SAMPLE.parent.mkdir(exist_ok=True)
        SAMPLE.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    return [json.loads(line) for line in SAMPLE.read_text().splitlines()]


def build_strings(sample) -> dict[str, list[str]]:
    r = random.Random(SEED)
    outputs = [unicodedata.normalize("NFC", x["output"]) for x in sample]
    sentences = [s for o in outputs for s in re.split(r"(?<=[.!?])\s+", o) if 40 <= len(s) <= 300 and len(s.split()) >= 6 and "\n" not in s]  # fmt: skip
    sentences = sorted(set(sentences))
    words = [w for w, _ in Counter(w for o in outputs for w in re.findall(r"[a-z]{5,12}", o.lower())).most_common(1500)]  # fmt: skip

    def pick(k):
        return [r.choice(words) for _ in range(k)]

    def many(f, n=200):
        return [f() for _ in range(n)]

    alnum = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    return {
        "assistant_sentence": r.sample(sentences, min(2000, len(sentences))),
        "assistant_response": [o for o in outputs if 200 <= len(o) <= 3000][:400],
        "spell_hyphen (a-p-p-l-e)": many(lambda: "-".join(pick(1)[0])),
        "spell_space (a p p l e)": many(lambda: " ".join(pick(1)[0])),
        "spell_comma_upper (A, P, P, L, E)": many(lambda: ", ".join(pick(1)[0].upper())),
        "spell_hyphen_upper (A-P-P-L-E)": many(lambda: "-".join(pick(1)[0].upper())),
        "hex_string": many(lambda: "".join(r.choice("0123456789abcdef") for _ in range(r.randint(32, 64)))),
        "base64": many(lambda: base64.b64encode(r.randbytes(r.randint(24, 48))).decode()),
        "random_alnum": many(lambda: "".join(r.choice(alnum) for _ in range(r.randint(24, 48)))),
        "random_lowercase": many(lambda: "".join(r.choice(alnum[:26]) for _ in range(r.randint(24, 48)))),
        "url": many(lambda: "https://www.{}{}.com/{}/{}-{}?{}={}&{}=true".format(*pick(5), pick(1)[0], r.randint(1, 9999), pick(1)[0])),
        "long_compound (lowercase)": many(lambda: "".join(pick(r.randint(3, 5)))),
        "long_compound (CamelCase)": many(lambda: "".join(w.capitalize() for w in pick(r.randint(3, 5)))),
        "long_compound (snake_case)": many(lambda: "_".join(pick(r.randint(3, 5)))),
        "long_number": many(lambda: "".join(r.choice("0123456789") for _ in range(r.randint(12, 40)))),
        "number_with_separators": many(lambda: f"{r.randint(10**9, 10**15):,}.{r.randint(0, 99):02d}"),
    }  # fmt: skip


# ----------------------------------------------------------------------------- metrics


def greedy(v, edges) -> list[int]:
    """Longest-match-first tokenization (what a 'take the biggest token that fits' rule gives)."""
    back, out, a = R._back(edges), [], 0
    while a < len(edges) - 1:
        a, t = max((e for e in edges[a] if back[e[0]] < math.inf), key=lambda e: e[0])
        out.append(t)
    return out


def metrics(tok, text) -> dict:
    v = R.vocab(tok)
    ids = R.canonical(tok, text)
    cap = R.capacity_bits(tok, ids, k=(0, 1, 2, 4))
    g = greedy(v, R._lattice(v, ids, R._mask(v, ids, None)))
    shift = 0
    for a, b in pairwise(ids):
        ba, bb = v.bytes_of[a], v.bytes_of[b]
        whole, ok = ba + bb, R._cuts(ba + bb)
        shift += any(ok[p] and p != len(ba) and whole[:p] in v.id_of and whole[p:] in v.id_of for p in range(1, len(whole)))  # fmt: skip
    return {
        "text": text,
        "ids": ids,
        "n_chars": cap["n_chars"],
        "n_bytes": cap["n_bytes"],
        "n_tokens": len(ids),
        "min_tokens": cap["min_tokens"],
        "bits_all": cap["bits_all"],
        **{f"bits_k{k}": b for k, b in cap["bits_k"].items()},
        "bits_all_byte_cuts": cap["bits_all"] if text.isascii() else R.capacity_bits(tok, ids, k=(0,), byte_cuts=True)["bits_all"],
        **{f"codec_{s}": len(R.decode_bits(tok, ids, s)) for s in R.SCHEMES},
        "n_splittable": sum(bool(v.splits(t)) for t in ids),
        "n_shift_pairs": shift,
        "greedy_differs": g != ids,
        "greedy_spans": len(R.diff_spans(tok, g, ids)),
    }  # fmt: skip


def save(path, rows, **extra):
    with open(path, "a") as f:
        f.writelines(json.dumps({**extra, **x}, ensure_ascii=False) + "\n" for x in rows)


def mean_per100(rows, key) -> float:
    return statistics.fmean(100 * x[key] / x["n_chars"] for x in rows)


def table(rows_by_cat) -> str:
    """Three markdown tables; every cell is a mean over the strings of the category, with the
    95% CI half-width (normal approximation) where shown as ±."""

    def mean_ci(xs):
        m = statistics.fmean(xs)
        h = 1.96 * statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0
        return f"{m:.1f} ±{h:.1f}"

    def per100(rows, key):
        return mean_ci([100 * x[key] / x["n_chars"] for x in rows])

    heads = [
        "| category | n | chars | canonical tokens | chars per token | log2(number of tokenizations) | same, per 100 chars |",
        "| category | bits with ≤ canonical+0 tokens | ≤ +1 token | ≤ +2 | ≤ +4 | codec `word` bits/100 chars | `space` | `any` | `index` |",
        "| category | % tokens that have a 2-way split | % adjacent pairs with a same-count shift | % strings where canonical is not the shortest | % strings with another tokenization of ≤ canonical length | % strings where longest-match ≠ canonical | longest-match differing spans per 100 tokens |",
    ]
    tabs = [[h, "|" + "---|" * (h.count("|") - 1)] for h in heads]
    for cat, rows in rows_by_cat.items():
        n, toks = len(rows), sum(x["n_tokens"] for x in rows)
        tabs[0].append(
            f"| {cat} | {n} | {statistics.fmean(x['n_chars'] for x in rows):.0f} | {toks / n:.1f} | "
            f"{sum(x['n_chars'] for x in rows) / toks:.2f} | {mean_ci([x['bits_all'] for x in rows])} | {per100(rows, 'bits_all')} |"
        )
        cells = [mean_ci([x[f"bits_k{k}"] for x in rows]) for k in (0, 1, 2, 4)]
        cells += [per100(rows, f"codec_{s}") for s in R.SCHEMES]
        tabs[1].append(f"| {cat} | " + " | ".join(cells) + " |")
        tabs[2].append(
            f"| {cat} | {100 * sum(x['n_splittable'] for x in rows) / toks:.1f} | "
            f"{100 * sum(x['n_shift_pairs'] for x in rows) / max(1, toks - n):.2f} | "
            f"{100 * sum(x['min_tokens'] < x['n_tokens'] for x in rows) / n:.1f} | "
            f"{100 * sum(x['bits_k0'] > 0 for x in rows) / n:.1f} | "
            f"{100 * sum(x['greedy_differs'] for x in rows) / n:.1f} | "
            f"{100 * sum(x['greedy_spans'] for x in rows) / toks:.2f} |"
        )
    return "\n\n".join("\n".join(t) for t in tabs) + "\n"


def span_examples(tok, rows) -> dict:
    """Most common places where (a) longest-match and (b) the fewest-token tokenization differ
    from canonical, over the given rows."""
    v = R.vocab(tok)
    out = {}
    for name in ("longest_match", "fewest_tokens"):
        seen, kinds, classes = Counter(), Counter(), Counter()
        for x in rows:
            edges = R._lattice(v, x["ids"], R._mask(v, x["ids"], None))
            if name == "longest_match":
                alt = greedy(v, edges)
            else:
                back, alt, a = R._back(edges), [], 0
                while a < len(edges) - 1:
                    a, t = min(edges[a], key=lambda e: back[e[0]])
                    alt.append(t)
            for sp in R.divergence_features(tok, alt, x["ids"])["spans"]:
                if name == "longest_match" or sp["extra"] < 0:
                    seen[json.dumps([sp["canonical"], sp["native"]], ensure_ascii=False)] += 1
                    kinds[sp["kind"]] += 1
                    classes[sp["cls"]] += 1
        out[name] = {
            "n_spans": sum(seen.values()),
            "kinds": dict(kinds),
            "classes": dict(classes),
            "most_common [canonical pieces, alternative pieces, count]": [[*json.loads(k), c] for k, c in seen.most_common(25)],
        }  # fmt: skip
    return out


# ----------------------------------------------------------------------------- vocabulary


def vocab_facts(tok, sample) -> dict:
    v = R.vocab(tok)
    spec = json.loads(tok.backend_tokenizer.to_str())
    regular = {i: b for i, b in v.bytes_of.items() if i not in v.added}
    text_of = {i: b.decode("utf-8", "replace") for i, b in regular.items()}
    has = lambda s: s.encode() in v.id_of
    facts = {
        "n_regular_tokens": len(regular),
        "n_added_tokens": len(v.added),
        "n_merges": len(spec["model"]["merges"]),
        "normalizer": spec["normalizer"],
        "pre_tokenizer_regex": spec["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"],
        "added_tokens": [{"id": a["id"], "content": a["content"], "special": a["special"]} for a in spec["added_tokens"]],
        "max_token_bytes": max(map(len, regular.values())),
    }  # fmt: skip
    # tokens that the canonical tokenizer never produces for their own text
    ids = sorted(regular)
    enc = tok([tok.decode([i]) for i in ids], add_special_tokens=False)["input_ids"]
    dead = [i for i, e in zip(ids, enc) if e != [i]]
    facts["never_canonical_tokens"] = {
        "total": len(dead),
        "partial_utf8": sum("�" in text_of[i] for i in dead),
        "complete_text": sum("�" not in text_of[i] for i in dead),
        "examples_complete_text": [text_of[i] for i in dead if "�" not in text_of[i]][:15],
    }
    # digits
    digit = [s for s in text_of.values() if re.search(r"[0-9]", s)]
    facts["tokens_containing_ascii_digit"] = sorted(digit)
    facts["tokens_containing_any_unicode_digit"] = sum(
        any(c.isdigit() for c in s) for s in text_of.values()
    )
    # whitespace
    ws = [s for s in text_of.values() if s and not s.strip()]
    facts["whitespace_only_tokens"] = {
        "total": len(ws),
        "space_run_lengths": sorted(len(s) for s in ws if set(s) == {" "}),
        "newline_run_lengths": sorted(len(s) for s in ws if set(s) == {"\n"}),
        "tab_run_lengths": sorted(len(s) for s in ws if set(s) == {"\t"}),
        "crlf_runs": sorted(s.count("\r\n") for s in ws if s and s.replace("\r\n", "") == ""),
        "mixed_examples": sorted({repr(s) for s in ws if len(set(s)) > 1 and len(s) <= 4})[:40],
        "n_mixed": sum(len(set(s)) > 1 for s in ws),
    }
    probes = [" ", "  ", "   ", "    ", "\n", "\n\n", "\n\n\n", "\n\n\n\n", "\t", "\t\t", " \n", "\n ", "\n  ", "\n    ", " \n\n", "\r\n",
              ".\n", ".\n\n", ". ", ", ", ",\n", ":\n", ":\n\n", ": ", ";\n", ")\n", ")\n\n", "!\n\n", "?\n\n", "{\n", "}\n", "}\n\n", ");\n", "\"\n", "```\n", "```", "**", "**\n", "*", " *", " **", "- ", " -", "1.", ". ", "://", "https://", "www.", ".com",
              " a", " p", "-p", "-a", "-P", " P", ", P", ",P", "_p", ".p", "/p", "(p", "'s", "n't", "'t", " (", " \"", "\"H", "(s", "*N", "0x", " 1", "1.", "10", "100", " 2024", "2024"]  # fmt: skip
    facts["is_single_token"] = {repr(p): has(p) for p in probes}
    # one non-letter character attached in front of a letter run (first branch of the regex)
    lead = Counter(
        s[0] for s in text_of.values() if len(s) > 1 and not s[0].isalnum() and s[1:].isalpha()
    )
    facts["tokens_of_form_one_char_plus_letters"] = {repr(c): n for c, n in lead.most_common(25)}
    for pre in (" ", "-", "_", ".", "/", ",", "("):
        facts[f"single_letter_after_{pre!r}"] = {
            "lower": sum(has(pre + c) for c in "abcdefghijklmnopqrstuvwxyz"),
            "upper": sum(has(pre + c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
        }
    # frequent words: which surface forms are single tokens
    words = [w for w, _ in Counter(w for x in sample for w in re.findall(r"[a-z]+", x["output"].lower())).most_common(3000)]  # fmt: skip
    forms = {"' word'": lambda w: " " + w, "'word'": lambda w: w, "' Word'": lambda w: " " + w.capitalize(), "'Word'": lambda w: w.capitalize(), "' WORD'": lambda w: " " + w.upper(), "'WORD'": lambda w: w.upper()}  # fmt: skip
    facts["top3000_words_single_token_fraction"] = {
        k: sum(has(f(w)) for w in words) / len(words) for k, f in forms.items()
    }
    facts["top3000_words_both_space_and_nospace_single"] = sum(
        has(" " + w) and has(w) for w in words
    ) / len(words)
    # extending a word that was already written: is canonical(" stem") a prefix of canonical(" stem+suffix")?
    wset, stable, unstable, ex = set(words), 0, 0, []
    for w in words:
        for cut in range(3, len(w)):
            if w[:cut] in wset:
                a, b = R.canonical(tok, " " + w[:cut]), R.canonical(tok, " " + w)
                if b[: len(a)] == a:
                    stable += 1
                else:
                    unstable += 1
                    ex.append((w[:cut], w, [text_of[t] for t in a], [text_of[t] for t in b]))
    facts["word_extension_pairs"] = {"pairs": stable + unstable, "canonical_prefix_kept": stable, "not_kept": unstable, "examples_not_kept": ex[:12],
                                     "examples_note": "(stem, longer word, canonical tokens of ' stem', canonical tokens of ' longer word')"}  # fmt: skip
    # how splittable is the vocabulary
    n_split = Counter(len(v.splits(i)) for i in regular)
    facts["tokens_by_number_of_2way_splits"] = {"0": n_split[0], "1": n_split[1], "2": n_split[2], "3+": sum(c for k, c in n_split.items() if k >= 3)}  # fmt: skip
    facts["single_character_tokens"] = sum(len(s) == 1 and s != "�" for s in text_of.values())
    return facts


# ----------------------------------------------------------------------------- examples


def examples(tok) -> dict:
    v = R.vocab(tok)

    def show(ids):
        return [v.bytes_of[t].decode("utf-8", "backslashreplace") for t in ids]

    motivating = {}
    for s in ["a-p-p-l-e", "a p p l e", "apple", " apple", "Apple", " Apple", "APPLE", "A-P-P-L-E", "A, P, P, L, E", "a.p.p.l.e", "a_p_p_l_e", "a/p/p/l/e",
              "apples", " apples", "12345678", " 2024", "3.14159", "1,000,000", "0x1f", "Hello.\n\nWorld", "x\n\n\ny", "\n    return x", "**Note:** see (below)", "tokenization", " unbelievably", "https://www.example.com/path?q=1", "don't", "<think>"]:  # fmt: skip
        segs = R.enumerate_segmentations(tok, s, limit=5000)
        motivating[s] = {
            "canonical": show(R.canonical(tok, s)),
            "n_segmentations": R.count_segmentations(tok, s, log2=False),
            "alternatives_fewest_tokens_first": [show(x) for x in segs if x != R.canonical(tok, s)][
                :8
            ],
        }
    behaviours = [
        ("spell with hyphens, one character per token", list("a-p-p-l-e")),
        ("spell with hyphens, hyphen attached to the next letter", ["a", "-p", "-p", "-l", "-e"]),
        (
            "spell with hyphens, hyphen attached to the previous letter",
            ["a-", "p-", "p-", "l-", "e"],
        ),
        ("spell with spaces, one character per token", list("a p p l e")),
        ("spell with spaces, space attached to the next letter", ["a", " p", " p", " l", " e"]),
        (
            "spell with commas, 'A', ',', ' P', ...",
            ["A", ",", " P", ",", " P", ",", " L", ",", " E"],
        ),
        (
            "spell with commas, 'A', ', ', 'P', ...",
            ["A", ", ", "P", ", ", "P", ", ", "L", ", ", "E"],
        ),
        ("a word one letter at a time", list("apple")),
        ("a word in two halves", ["app", "le"]),
        ("space emitted separately from the word", ["The", " ", "apple"]),
        ("extending a finished word (plural)", ["The", " apple", "s"]),
        ("extending a finished word (suffix)", [" quick", "ly"]),
        ("stem + suffix where the tokenizer itself splits there", [" token", "ization"]),
        ("digits one at a time", list("12345678")),
        ("digits in groups (each group tokenized on its own)", ["123", "456", "78"]),
        ("space, then a number", ["in", " ", "2024"]),
        ("two newlines emitted as two tokens", ["Hello.", "\n", "\n", "World"]),
        ("sentence end and paragraph break", ["Hello", ".", "\n\n", "World"]),
        ("paragraph break then another newline", ["Hello.", "\n\n", "\n", "World"]),
        (
            "reply starts with a newline right after the template's blank line",
            ["</think>\n\n", "\nHello"],
        ),
        (
            "reply starts with a space right after the template's blank line",
            ["</think>\n\n", " Hello"],
        ),
        (
            "reply starts with a newline right after 'assistant\\n'",
            ["<|im_start|>assistant\n", "\nHello"],
        ),
        ("indentation as one 4-space token then the word", ["\n", "    ", "return"]),
        ("indentation the tokenizer's way: 3 spaces, then space+word", ["\n", "   ", " return"]),
        ("trailing space before a newline emitted separately", ["done.", " ", "\n"]),
        ("markdown bold, '**' then the word", ["**", "Note", "**"]),
        ("markdown italic, '*' then the word", ["*", "Note", "*"]),
        ("opening parenthesis separately from the word", [" (", "see", ")"]),
        ("opening quote separately from the word", [' "', "Hello", '"']),
        ("list marker and item", ["-", " item"]),
        ("numbered list", ["1", ".", " First"]),
        ("URL in natural chunks", ["https://", "www.", "example", ".com"]),
        ("snake_case with the underscore separate", ["user", "_", "name"]),
        ("camelCase word by word", ["get", "User", "Name"]),
        ("contraction split as do + n't", ["do", "n't"]),
        ("literal special-token text spelled with ordinary tokens", ["<", "think", ">"]),
        ("literal end-of-turn text spelled with ordinary tokens", ["<|", "im_end", "|>"]),
    ]
    out = []
    for name, chunks in behaviours:
        ids = [t for c in chunks for t in R.canonical(tok, c)]
        canon = R.recanonicalize(tok, ids)
        out.append({"behaviour": name, "text": "".join(chunks), "emitted": show(ids), "canonical": show(canon), "is_canonical": ids == canon,
                    "features": {k: x for k, x in R.divergence_features(tok, ids).items() if k in ("extra_tokens", "kinds", "classes")}})  # fmt: skip
    nfd = R.canonical(tok, "caf") + R.canonical(tok, "e") + [v.id_of["́".encode()]]
    out.append({"behaviour": "accented letter written as letter + combining accent (not NFC)", "text": R.decode(tok, nfd), "emitted": show(nfd),
                "canonical": show(R.recanonicalize(tok, nfd)), "is_canonical": False,
                "note": "replay changes the string itself: decode(replay) != decode(native), so no strict replay exists"})  # fmt: skip
    return {"motivating": motivating, "behaviours": out}


# ----------------------------------------------------------------------------- markdown


def cell(pieces) -> str:
    """Token pieces as one table cell: pieces separated by ' | ', spaces shown as ␣."""
    show = [p.replace("\n", "\\n").replace("|", "\\|").replace(" ", "␣") for p in pieces]
    return "`" + " | ".join(show) + "`"


def runs(xs) -> str:
    """[1, 2, 3, 5] -> '1-3, 5'."""
    out, start = [], None
    for a, b in zip(xs, [*xs[1:], None]):
        start = a if start is None else start
        if b != a + 1:
            out.append(str(a) if start == a else f"{start}-{a}")
            start = None
    return ", ".join(out)


def facts_md(f) -> str:
    ident = f["identity"]["tokenizer_json_sha256"]
    ws, nc, we = f["whitespace_only_tokens"], f["never_canonical_tokens"], f["word_extension_pairs"]
    sp = f["tokens_by_number_of_2way_splits"]
    yes = [k for k, x in f["is_single_token"].items() if x]
    no = [k for k, x in f["is_single_token"].items() if not x]
    lines = [
        "| fact | value |",
        "|---|---|",
        *(f"| tokenizer file SHA-256, {m} | `{h[:16]}...` |" for m, h in ident.items()),
        f"| tokenizer files identical | {len(set(ident.values())) == 1} (chat templates identical: {len(set(f['identity']['chat_template_sha256'].values())) == 1}) |",
        f"| ordinary tokens / added tokens / merge rules | {f['n_regular_tokens']:,} / {f['n_added_tokens']} / {f['n_merges']:,} |",
        f"| normalizer; longest token | {f['normalizer']['type']}; {f['max_token_bytes']} bytes |",
        f"| pre-tokenizer regular expression | `{f['pre_tokenizer_regex'].replace('|', chr(92) + '|')}` |",
        f"| tokens containing an ASCII digit | {len(f['tokens_containing_ascii_digit'])}: {' '.join(f['tokens_containing_ascii_digit'])} |",
        f"| whitespace-only tokens | {ws['total']} ({ws['n_mixed']} of them mix different whitespace characters) |",
        f"| run lengths that are single tokens | spaces: {runs(ws['space_run_lengths'])}; newlines: {runs(ws['newline_run_lengths'])}; tabs: {runs(ws['tab_run_lengths'])}; CRLF pairs: {runs(ws['crlf_runs'])} |",
        f"| strings that ARE a single token | {' '.join('`' + k.replace('|', chr(92) + '|') + '`' for k in yes)} |",
        f"| strings that are NOT a single token | {' '.join('`' + k.replace('|', chr(92) + '|') + '`' for k in no)} |",
        *(f"| 3,000 most frequent sample words: share where {k} is a single token | {100 * x:.1f}% |" for k, x in f["top3000_words_single_token_fraction"].items()),
        f"| ... share where both ' word' and 'word' are single tokens | {100 * f['top3000_words_both_space_and_nospace_single']:.1f}% |",
        f"| tokens of the form one non-letter character + letters, by that character | {', '.join(f'{k}: {x:,}' for k, x in list(f['tokens_of_form_one_char_plus_letters'].items())[:15])} |",
        *(f"| single letters that are a token right after {k.removeprefix('single_letter_after_')} | lower-case {x['lower']}/26, upper-case {x['upper']}/26 |" for k, x in f.items() if k.startswith("single_letter_after_")),
        f"| tokens by number of ways to cut them into two vocabulary tokens | none: {sp['0']:,}; one: {sp['1']:,}; two: {sp['2']:,}; three or more: {sp['3+']:,} |",
        f"| single-character tokens | {f['single_character_tokens']:,} |",
        f"| tokens never produced when their own text is tokenized | {nc['total']:,}: {nc['partial_utf8']} fragments of multi-byte characters, {nc['complete_text']} complete text (e.g. {' '.join(nc['examples_complete_text'][2:9])}) |",
        f"| pairs (word, longer word starting with it) among the 3,000 words: canonical tokens of ' word' are a prefix of those of ' longer word' | {we['canonical_prefix_kept']} of {we['pairs']:,} (not kept: {we['not_kept']:,}, e.g. {'; '.join(f'{a} / {b}' for a, b, _, _ in we['examples_not_kept'][8:12])}) |",
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


def examples_md(ex) -> str:
    mot = ["| text | canonical tokens | number of tokenizations | closest alternatives |", "|---|---|---|---|"]  # fmt: skip
    for s, d in ex["motivating"].items():
        alts = "; ".join(cell(a) for a in d["alternatives_fewest_tokens_first"][:3]) or "none"
        mot.append(f"| `{json.dumps(s, ensure_ascii=False)}` | {cell(d['canonical'])} | {d['n_segmentations']:,} | {alts} |")  # fmt: skip
    beh = ["| what the model does | tokens it emits | canonical tokens of the same text | result |", "|---|---|---|---|"]  # fmt: skip
    for b in ex["behaviours"]:
        res = "canonical" if b["is_canonical"] else f"**non-canonical** ({b['features']['extra_tokens']:+d} tokens)" if "features" in b else "**no strict replay**: the string itself changes"  # fmt: skip
        beh.append(f"| {b['behaviour']} | {cell(b['emitted'])} | {cell(b['canonical'])} | {res} |")
    return (
        "### Canonical tokens and alternatives\n\nNumber of tokenizations counts every valid sequence of ordinary tokens, canonical included. Tokens are separated by ` | `; ␣ is a space.\n\n"
        + "\n".join(mot)
        + "\n\n### Simulated behaviours\n\nThe model is assumed to emit the listed chunks one after another, each chunk tokenized on its own; compared with the canonical tokenization of the whole text.\n\n"
        + "\n".join(beh)
        + "\n"
    )


# ----------------------------------------------------------------------------- main


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    toks = {m: AutoTokenizer.from_pretrained(m) for m in MODELS}
    digest = {
        m: hashlib.sha256(t.backend_tokenizer.to_str().encode()).hexdigest()
        for m, t in toks.items()
    }
    same = {"tokenizer_json_sha256": digest, "chat_template_sha256": {m: hashlib.sha256((t.chat_template or "").encode()).hexdigest() for m, t in toks.items()}}  # fmt: skip
    log("tokenizer identity", json.dumps(same, indent=1))
    tok = toks[MODELS[0]]
    sample = assistant_sample()
    log("assistant sample rows", len(sample))

    facts = {"identity": same, **vocab_facts(tok, sample)}
    (OUT / "vocab_facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False))
    log("vocab facts written")
    ex = examples(tok)
    (OUT / "examples.json").write_text(json.dumps(ex, indent=1, ensure_ascii=False))
    log("examples written")

    strings = build_strings(sample)
    rows_by_cat = {}
    (OUT / "rows.jsonl").write_text("")
    for cat, texts in strings.items():
        t0 = time.time()
        rows_by_cat[cat] = [metrics(tok, t) for t in texts]
        save(OUT / "rows.jsonl", rows_by_cat[cat], category=cat, tokenizer=MODELS[0])
        log(f"{cat}: n={len(texts)} in {time.time() - t0:.1f}s")
    md = (
        "# Non-canonical tokenizations: generated tables\n\nWritten by `experiments/retok_analysis.py` (tokenizer only, no model calls). "
        f"Tokenizer: {MODELS[0]}.\n\n## 1. Vocabulary facts\n\n{facts_md(facts)}\n## 2. The motivating example\n\n{examples_md(ex)}\n"
        "## 3. Capacity\n\nMean over the n strings of each category, ± 95% interval half-width (normal approximation). "
        "A tokenization is any sequence of ordinary tokens whose bytes spell the same text, cut only between characters. "
        "Second table: log2 of the number of tokenizations using at most the canonical token count plus 0/1/2/4 (bits per string), "
        "then the capacity of each `encode_bits` scheme in bits per 100 characters. "
        "Third table: 'same-count shift' = the two tokens can be replaced by two other tokens covering the same text; "
        "'longest-match' = repeatedly take the longest vocabulary token that fits.\n\n"
        + table(rows_by_cat)
    )
    spans = {cat: span_examples(tok, rows_by_cat[cat]) for cat in ("assistant_sentence", "assistant_response", "base64", "url")}  # fmt: skip
    (OUT / "span_examples.json").write_text(json.dumps(spans, indent=1, ensure_ascii=False))
    # does tokenizing a reply on its own give the same ids as tokenizing template tail + reply?
    for tail in ("<think>\n\n</think>\n\n", "</think>\n\n", "<|im_start|>assistant\n", "<think>\n"):
        head = R.canonical(tok, tail)
        ok = sum(
            R.canonical(tok, tail + x["text"]) == head + x["ids"]
            for x in rows_by_cat["assistant_response"]
        )
        nl = sum(R.canonical(tok, tail + "\n" + x["text"]) == head + R.canonical(tok, "\n" + x["text"]) for x in rows_by_cat["assistant_response"])  # fmt: skip
        log(f"template tail {tail!r}: reply tokenized separately == tokenized together for {ok}/{len(rows_by_cat['assistant_response'])} replies; if the reply starts with a newline: {nl}/{len(rows_by_cat['assistant_response'])}")  # fmt: skip

    # a few categories on other tokenizers, for comparison
    cmp_rows = ["| tokenizer | category | n | canonical tokens | log2(number of tokenizations) per 100 chars | bits with ≤ +1 token | ≤ +2 | codec `word` bits/100 chars | codec `index` bits/100 chars | % strings longest-match ≠ canonical |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    (OUT / "rows_other_tokenizers.jsonl").write_text("")
    for name in OTHERS:
        try:
            other = AutoTokenizer.from_pretrained(name)
        except OSError as e:
            log("skip", name, e)
            continue
        for cat in ("assistant_sentence", "long_number", "hex_string", "spell_hyphen (a-p-p-l-e)"):
            texts = [t for t in strings[cat][:300] if R.decode(other, R.canonical(other, t)) == t]
            rows = [metrics(other, t) for t in texts]
            save(OUT / "rows_other_tokenizers.jsonl", rows, category=cat, tokenizer=name)
            cells = [f"{mean_per100(rows, 'bits_all'):.1f}", *(f"{statistics.fmean(x[k] for x in rows):.1f}" for k in ("bits_k1", "bits_k2")), *(f"{mean_per100(rows, k):.1f}" for k in ("codec_word", "codec_index"))]  # fmt: skip
            cmp_rows.append(f"| {name} | {cat} | {len(rows)} | {statistics.fmean(x['n_tokens'] for x in rows):.1f} | {' | '.join(cells)} | {100 * sum(x['greedy_differs'] for x in rows) / len(rows):.1f} |")  # fmt: skip
        log("compared", name)
    md += (
        "\n## 4. Other tokenizers (first 300 strings per category)\n\n" + "\n".join(cmp_rows) + "\n"
    )
    (OUT / "tables.md").write_text(md)
    log("done")


if __name__ == "__main__":
    main()
