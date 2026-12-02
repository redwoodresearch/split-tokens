"""E27 data (laptop: tokenizer and spaCy only). Builds everything under data/e27/ that the remote
trainer reads; nothing on the remote side tokenizes. Spec: notes/e27_design.md and
notes/e27_interface.md, section 1. The rules themselves are in experiments/e27_lib.py.

    uv run experiments/e27_data.py fetch              # more Wikipedia rows -> data/e27_raw/ (only if HF_ROWS is raised)
    uv run python -I experiments/e27_data.py build    # passages, mark files, reading files, meta, then verify
    uv run python -I experiments/e27_data.py verify   # re-check every file from disk; writes verify.json and READY
    uv run python -I experiments/e27_data.py read 0 5 15 33 50   # reading train files for other shares
    uv run python -I experiments/e27_data.py upgrade data/e27 --data data/e27_v2   # version 1 -> 2

Options: --data DIR is the data folder that is written and checked (default data/e27); --parses
FILE keeps the spaCy parses between runs. (-I: the build reads downloaded text, so Python is
started without the current directory on its path. Set HF_HUB_OFFLINE=1: the tokenizer is in the
local cache. At most 2 worker processes, one thread each; build about 15 minutes.)

Data versions. This script writes and checks version 2 (amendment 3 of the design note) and
refuses a folder that holds version 1: version 2 has one more untargeted negative in the reading
files, `mis_match`, with as many odd tokens as the watermark adds (L.matched), so that counting
tokens does not pass the reading task. Half of the `mis` training examples are matched, the
validation file is 150 wm / 50 plain / 50 mis_few / 50 mis_match, and every test file has 1,000
`mis_match` lines after the lines of version 1. Passages, rule B's list and the mark files are the
bytes of version 1 (`upgrade` copies them and keeps their sha256 in meta.json).

Text: the same documents as E26 (the repository's Wikipedia pages and rows 0..11,999 of
wikimedia/wikipedia 20231101.en in data/e26_raw/, read only), cut into passages of 128 ordinary
tokens by E26's `paragraphs` / `windows`. A passage is used only if every mark has at least
MIN_SITES places on it and both visible references keep their tokens after decode -> encode. At most
`cap` passages per document, whole documents go to one split.

Rule B's list and the order of the filters: documents are first given to the splits using every
filter except rule B's (which needs the list). The list is then counted on the training passages
of that provisional choice, and rule B's own "at least MIN_SITES places" filter is applied last; a
passage it drops is replaced from documents that were not used at all. freq_words.json says how
many passages that concerned.

Files (data/e27/; positions index the stored id lists, which have no BOS)
  passages.jsonl               {pid, split, text}; pid = <document>-<number of the passage in it>
  freq_words.json              rule B's 200 words with their counts in the training passages
  <mark>_<split>.jsonl.gz      {pid, canon, marked, sites, csites} for verb, verb1, freq, v_verb,
                               v_verb1 and train, val, test, gen; same order as passages.jsonl
  read_<mark>_train_m<SS>.jsonl.gz, read_<mark>_val.jsonl.gz, read_<mark>_test.jsonl.gz
                               {pid, kind, label, ids}; ids without BOS and without the question
  info_reading.jsonl.gz        one line per reading line that is neither wm nor plain: how many
                               odd places it has, of which kind, redraws; for a matched example
                               the words cut, the cuts, the token-count difference from the
                               watermarked version, the cuts after a vowel (not read by the trainer)
  meta.json, verify.json, READY
"""

from __future__ import annotations

import collections
import gzip
import hashlib
import itertools
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import e27_lib as L

RAW26 = ROOT / "data" / "e26_raw"  # E26's downloaded rows (read only)
RAW = ROOT / "data" / "e27_raw"  # rows fetched for E27 beyond E26's, if any
HF_DATASET, HF_CONFIG, HF_SPLIT = "wikimedia/wikipedia", "20231101.en", "train"
HF_ROWS0, HF_ROWS = 12000, 12000  # E26 has rows 0..HF_ROWS0-1; E27 adds HF_ROWS0..HF_ROWS-1
N_PROC = 2  # worker processes that run spaCy (the owner's laptop: never more)
PARSES: Path | None = None  # --parses FILE: keeps the spaCy parses between runs


def fetch() -> None:
    """Rows HF_ROWS0..HF_ROWS-1 of English Wikipedia (dump of 1 Nov 2023) from the Hub's public
    rows API, as E26's fetch: 100 rows per request, anonymous (no token, a generic client name).
    A rerun continues after the rows already on disk."""
    import urllib.request

    if HF_ROWS <= HF_ROWS0:
        print("nothing to fetch: E27 uses E26's rows only (raise HF_ROWS to add documents)")
        return

    def get(url):
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        for attempt in range(12):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.loads(r.read())
            except Exception as e:  # noqa: BLE001  (retry on any network error, e.g. 429)
                print("retry", attempt, repr(e)[:200], flush=True)
                time.sleep(20)
        raise RuntimeError(url)

    RAW.mkdir(parents=True, exist_ok=True)
    info = get(f"https://huggingface.co/api/datasets/{HF_DATASET}")
    out = RAW / "wiki_hf.jsonl.gz"
    n = HF_ROWS0 + (len(L.read_jsonl(out)) if out.exists() else 0)
    assert n % 100 == 0
    for off in range(n, HF_ROWS, 100):
        d = get("https://datasets-server.huggingface.co/rows?dataset=" + HF_DATASET.replace("/", "%2F")
                + f"&config={HF_CONFIG}&split={HF_SPLIT}&offset={off}&length=100")  # fmt: skip
        assert len(d["rows"]) == 100 and [r["row_idx"] for r in d["rows"]] == list(
            range(off, off + 100)
        )
        assert not any(r["truncated_cells"] for r in d["rows"])
        with gzip.open(out, "at") as f:  # one gzip member per request
            for r in d["rows"]:
                f.write(
                    json.dumps({"row_idx": r["row_idx"], **r["row"]}, ensure_ascii=False) + "\n"
                )
        n += 100
        print(off, n, flush=True)
        time.sleep(1.0)
    meta = {"dataset": HF_DATASET, "config": HF_CONFIG, "split": HF_SPLIT, "rows": [HF_ROWS0, HF_ROWS], "n": n - HF_ROWS0,
            "dataset_sha": info.get("sha"), "dataset_last_modified": info.get("lastModified"),
            "api": "https://datasets-server.huggingface.co/rows", "fetched": time.strftime("%Y-%m-%d %H:%M:%S"),
            "license": "CC BY-SA 3.0 / GFDL (Wikipedia text)"}  # fmt: skip
    (RAW / "wiki_hf.meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


# ----------------------------------------------------------------------------- passages

CAP, SEED, MIN_SITES, MIN_PARA = 4, 27, 3, 500  # CAP: lowest cap per document that is tried
SPARE = 200  # passages that must be left over for replacements when the cap is chosen
BAD = set("{}[]|<>=_\\^~#*@`")  # markup, code or formula residue: not plain prose
PRE = ("verb", "verb1", "v_verb", "v_verb1")  # the marks that need no word list


def documents() -> list[dict]:
    """Every source document in a fixed order (E26's): the repository's Wikipedia text (E17's `new`
    and `old` pages), then the fetched rows, without pages whose title is already there."""
    out, seen = [], set()
    for which in ("new", "old"):
        for r in L.read_jsonl(ROOT / "data" / f"e17_raw_wiki_{which}.jsonl.gz"):
            if r["title"] not in seen:
                seen.add(r["title"])
                out.append(
                    {
                        "doc": f"e17{which}-{r['pageid']}",
                        "source": f"e17_wiki_{which}",
                        "text": r["text"],
                    }
                )
    more = [RAW / "wiki_hf.jsonl.gz"] if (RAW / "wiki_hf.jsonl.gz").exists() else []
    for path in (RAW26 / "wiki_hf.jsonl.gz", *more):
        for r in L.read_jsonl(path):
            if r["title"] not in seen:
                seen.add(r["title"])
                out.append(
                    {
                        "doc": f"hf-{r['id']}",
                        "source": "hf_wikipedia_20231101.en",
                        "text": r["text"],
                    }
                )
    return out


def paragraphs(text: str):
    """Paragraphs that can hold a passage: one line of the page, long enough, starts with a capital
    and ends a sentence."""
    for p in text.split("\n"):
        p = p.strip()
        if len(p) >= MIN_PARA and p[0].isupper() and p[-1] in ".!?":
            yield p


def plain(t: str) -> bool:
    """Plain English prose: printable ASCII only, single spaces, no markup characters, at least 90%
    letters and spaces."""
    return (all(32 <= ord(c) < 127 for c in t) and "  " not in t and not BAD & set(t)
            and sum(c.isalpha() or c == " " for c in t) >= 0.9 * len(t))  # fmt: skip


def windows(p: str) -> list[str]:
    """Non-overlapping passages of one paragraph (E26's rule, unchanged): each starts at a sentence
    start (spaCy; a capital letter right after ". ", "! " or "? ", or the paragraph start), is
    exactly N_TOK ordinary tokens of plain prose, ends where the next token starts with a space (no
    word is cut), is unchanged by decode -> encode, and keeps its tokens when the question follows."""
    from splittok import wm

    v, out, end = L.vocab(), [], 0
    for ws in wm._parse(p):
        s = ws[0][0] if ws else -1
        if s < end or not p[s].isupper() or (s and (p[s - 1] != " " or p[s - 2] not in ".!?")):
            continue
        ids = L.enc(p[s:])
        if len(ids) <= L.N_TOK or v.bytes_of[ids[L.N_TOK]][:1] != b" ":
            continue
        ids = ids[: L.N_TOK]
        text = L.dec(ids)
        if (
            not plain(text)
            or L.enc(text) != ids
            or L.enc(text + L.QUESTION) != ids + L.enc(L.QUESTION)
        ):
            continue
        out.append(text)
        end = s + len(text)
    return out


def mark_rows(text: str, marks=L.ALL_MARKS) -> dict | str:
    """{mark: {canon, marked, sites, csites}} of a passage, or the reason it is not used: a mark
    has fewer than MIN_SITES places, or a visible reference does not keep its tokens after decode
    -> encode (alone and in front of the question)."""
    T, out = L.Text(text), {}
    for m in marks:
        r = L.mark_row(text, m, T)
        if len(r["sites"]) < MIN_SITES:
            return f"few_places:{m}"
        if m.startswith("v_") and not L._stays(r["marked"]):
            return f"visible_changes:{m}"
        out[m] = r
    return out


def _doc_passages(d: dict) -> dict:
    """Worker: the passages of one document that pass every filter except rule B's, each with its
    parse (as JSON, to keep the main process small), and what the filters dropped."""
    out, why = [], collections.Counter()
    for p in paragraphs(d["text"]):
        for text in windows(p):
            rows = mark_rows(text, PRE)
            why["windows"] += 1
            if isinstance(rows, str):
                why[rows] += 1
            else:
                out.append(
                    {"text": text, "parse": json.dumps(L.parse(text), separators=(",", ":"))}
                )
    L._PARSE.clear()
    return {"passages": out, "why": dict(why)}


def freq_list(texts) -> tuple[list[str], dict]:
    """Rule B's list: the N_FREQ most frequent alphabetic words (lower-cased, `\\b[A-Za-z]+\\b`) of
    FREQ_MIN_LEN or more letters whose lower-case form with one leading space is a single token.
    Ties go to the alphabetically earlier word."""
    cnt = collections.Counter(w.lower() for t in texts for w in L._WORD.findall(t))
    words = []
    for w, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])):
        if len(w) >= L.FREQ_MIN_LEN and len(L.enc(" " + w)) == 1:
            words.append(w)
            if len(words) == L.N_FREQ:
                break
    assert len(words) == L.N_FREQ
    return words, {w: cnt[w] for w in words}


def _stat(xs) -> dict:
    return {"mean": round(sum(xs) / len(xs), 3), "min": min(xs), "max": max(xs)}


def _spacy_version() -> dict:
    import spacy

    return {
        "spacy": spacy.__version__,
        "en_core_web_sm": spacy.load("en_core_web_sm").meta["version"],
    }


def _doc_of(pid: str) -> str:
    return pid.rsplit("-", 1)[0]


def _version(folder: Path) -> int | None:
    """Data version of a folder (None: no meta.json there)."""
    f = folder / "meta.json"
    return json.loads(f.read_text()).get("data_version", 1) if f.exists() else None


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _v2(meta: dict) -> dict:
    """The fields of data version 2 (amendment 3 of the design note)."""
    vals = collections.Counter(_val_roles(L.SPLITS["val"]))
    meta |= {
        "read_kinds": L.KINDS_V2, "data_version": L.DATA_VERSION,
        "data_note": "version 2 (amendment 3): the reading files have one more untargeted negative, mis_match, with as many odd tokens as the watermark adds, so that counting tokens does not pass; mark files, passages and rule B's list are those of version 1",
        "val_counts": {k: vals[k] for k in ("wm", "plain", "mis_few", "mis_match")},
        "train_mis": "half of the mis examples of every training file are matched (info_reading: mode match), the other half keeps the mix of counts few 55 / sentence 20 / rate 15 / rate2 10; the kind field is mis for all",
        "match_tolerance_tokens": L.MATCH_TOL,
    }  # fmt: skip
    return meta


UNCHANGED = ("passages.jsonl", "freq_words.json", *(f"{m}_{s}.jsonl.gz" for m in L.ALL_MARKS for s in L.SPLITS))  # fmt: skip


def upgrade(src: Path) -> None:
    """Data version 2 in the folder --data from a verified version-1 folder `src`: passages, rule
    B's list and the mark files are copied byte for byte (sha256 kept in meta.json), the reading
    files are built anew. `src` is only read."""
    import shutil

    src = src.resolve()
    assert src != L.DATA.resolve() and (src / "READY").exists() and _version(src) == 1
    assert _version(L.DATA) in (None, L.DATA_VERSION), f"{L.DATA} holds another data version"
    L.DATA.mkdir(parents=True, exist_ok=True)
    (L.DATA / "READY").unlink(missing_ok=True)
    sha = {}
    for name in UNCHANGED:
        shutil.copyfile(src / name, L.DATA / name)
        sha[name] = _sha(L.DATA / name)
        assert sha[name] == _sha(src / name)
    meta = json.loads((src / "meta.json").read_text())
    meta.pop("reading_counts")
    meta["unchanged_from"] = {
        "folder": str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
        "data_version": 1,
        "sha256": sha,
    }
    (L.DATA / "meta.json").write_text(json.dumps(_v2(meta), indent=1, ensure_ascii=False))
    reading(meta["shares"])
    verify()


def build() -> None:
    import multiprocessing as mp

    assert _version(L.DATA) in (None, L.DATA_VERSION), f"{L.DATA} holds another data version"
    t0 = time.time()
    docs = documents()
    with mp.Pool(N_PROC) as pool:
        res = pool.map(_doc_passages, docs, chunksize=16)
    why = collections.Counter()
    for r in res:
        why.update(r["why"])
    print(f"{len(docs)} documents parsed in {time.time() - t0:.0f}s; filters: {dict(why)}", flush=True)  # fmt: skip
    rng, seen, uniq = random.Random(SEED), set(), []
    for r in res:  # a passage text is used once
        uniq.append([p for p in r["passages"] if not (p["text"] in seen or seen.add(p["text"]))])
    total = sum(L.SPLITS.values())
    supply = {c: sum(min(c, len(ps)) for ps in uniq) for c in range(1, 65)}
    if supply[64] < total + SPARE:
        raise SystemExit(f"too few passages ({supply[64]}): raise HF_ROWS and run fetch")
    cap = next(c for c in range(CAP, 65) if supply[c] >= total + SPARE)
    print("documents with a passage:", sum(bool(ps) for ps in uniq), "; passages before rule B's filter:", sum(map(len, uniq)),
          "; supply by cap per document:", {c: supply[c] for c in (1, 2, 3, 4, 5, 6, 8, 12, 16)}, "; cap used:", cap, flush=True)  # fmt: skip
    pool_rows = []
    for d, ps in zip(docs, uniq, strict=True):
        keep = sorted(rng.sample(range(len(ps)), min(cap, len(ps))))
        if keep:
            pool_rows.append((d, [(k, ps[k]) for k in keep], len(ps)))
    rng.shuffle(pool_rows)

    def row(split, d, k, p):
        return {"pid": f"{d['doc']}-{k}", "split": split, "doc": d["doc"], "source": d["source"], **p}  # fmt: skip

    # 1. provisional choice with every filter except rule B's (whole documents; the last one of a
    #    split may be cut short), exactly E26's procedure
    need, prov, it = dict(L.SPLITS), [], iter(pool_rows)
    for split in ("test", "val", "gen", "train"):
        while need[split]:
            d, ps, _ = next(it)
            prov += [row(split, d, k, p) for k, p in ps[: need[split]]]
            need[split] -= min(need[split], len(ps))
    # 2. rule B's list from the provisional training passages
    words, counts = freq_list([r["text"] for r in prov if r["split"] == "train"])
    L.set_freq(words)

    # 3. rule B's own filter; a dropped passage is replaced from documents not used so far
    def finish(r) -> bool:
        L.prime(r["text"], json.loads(r.pop("parse")))
        rows = mark_rows(r["text"])
        r["rows"] = rows
        return not isinstance(rows, str)

    out, dropped, added = [], collections.Counter(), collections.Counter()
    for r in prov:
        if finish(r):
            out.append(r)
        else:
            assert r["rows"] == "few_places:freq", r["rows"]
            dropped[r["split"]] += 1
            print("dropped by rule B's filter:", r["pid"], r["split"], r["rows"], flush=True)
    for split in ("test", "val", "gen", "train"):
        while dropped[split] > added[split]:
            d, ps, _ = next(it)
            for k, p in ps:
                r = row(split, d, k, p)
                if dropped[split] > added[split] and finish(r):
                    out.append(r)
                    added[split] += 1
    order = {s: i for i, s in enumerate(L.SPLITS)}
    out.sort(key=lambda r: order[r["split"]])  # stable: train, val, test, gen
    assert {k: sum(r["split"] == k for r in out) for k in L.SPLITS} == L.SPLITS

    L.DATA.mkdir(parents=True, exist_ok=True)
    (L.DATA / "READY").unlink(missing_ok=True)
    L.write_jsonl(L.DATA / "passages.jsonl", [{k: r[k] for k in ("pid", "split", "text")} for r in out])  # fmt: skip
    fw = {
        "words": words, "counts": counts, "n": len(words),
        "rule": f"the {L.N_FREQ} most frequent alphabetic words (regular expression \\b[A-Za-z]+\\b, lower-cased) of {L.FREQ_MIN_LEN} or more letters whose lower-case form with one leading space is a single token; ties to the alphabetically earlier word; every occurrence in any case is a candidate place",
        "counted_on": {"split": "train", "passages": L.SPLITS["train"], "which": "the training passages chosen with every filter except rule B's own (at least three places of rule B); that filter was applied afterwards"},
        "dropped_by_rule_b_filter": {k: dropped[k] for k in L.SPLITS},
        "replacements_from_unused_documents": {k: added[k] for k in L.SPLITS},
        "train_passages_not_counted": added["train"],
    }  # fmt: skip
    (L.DATA / "freq_words.json").write_text(json.dumps(fw, indent=1))
    for split in L.SPLITS:
        rs = [r for r in out if r["split"] == split]
        for m in L.ALL_MARKS:
            L.write_jsonl(L.DATA / f"{m}_{split}.jsonl.gz", [{"pid": r["pid"], **r["rows"][m]} for r in rs])  # fmt: skip
    print(f"mark files written at {time.time() - t0:.0f}s", flush=True)

    src = {}
    for d, _ps, n_all in pool_rows:
        s = src.setdefault(d["source"], {"documents_with_a_passage": 0, "passages_before_rule_b": 0})  # fmt: skip
        s["documents_with_a_passage"] += 1
        s["passages_before_rule_b"] += n_all
    for r in out:
        s = src[r["source"]]
        s.setdefault("passages", {k: 0 for k in L.SPLITS})[r["split"]] += 1
        s.setdefault("docs_used", set()).add(r["doc"])
    for s in src.values():
        s["documents_used"] = len(s.pop("docs_used", ()))
    v, q = L.vocab(), L.enc(L.QUESTION)
    meta = {
        "tokenizer_repo": L.TOK_REPO, "tokenizer_revision": L.TOK_REV,
        "tokenizer_note": "one tokenizer for all 31 checkpoints (see data/e26/meta.json)",
        "bos_id": L.BOS, "question": L.QUESTION, "question_ids": q,
        "yes": " Yes", "no": " No", "yes_id": L.enc(" Yes")[0], "no_id": L.enc(" No")[0],
        "n_tokens_canonical": L.N_TOK, "counts": {k: sum(r["split"] == k for r in out) for k in L.SPLITS},
        "marks": list(L.ALL_MARKS), "token_marks": list(L.MARKS), "visible_marks": list(L.VMARKS),
        "visible_char": L.VIS, "visible_id": v.id_of[L.VIS.encode()], "space_id": v.id_of[b" "],
        "read_kinds": L.KINDS, "held_out_kinds": list(L.HELD_OUT), "shares": list(L.SHARES),
        "positions": "sites and csites are half-open token ranges [i, j) into the id lists as stored, WITHOUT bos (0-based); a reading example is [bos] + ids + question_ids, a writing example is [bos] + marked",
        "files": "passages.jsonl {pid, split, text}; <mark>_<split>.jsonl.gz {pid, canon, marked, sites, csites}, same order as passages.jsonl within a split, canon identical for the five marks; read_<mark>_train_m<SS>.jsonl.gz, read_<mark>_val.jsonl.gz, read_<mark>_test.jsonl.gz {pid, kind, label, ids} (kind is a name of read_kinds; label 1 only for wm); info_reading.jsonl.gz {file, pid, kind, ...}: the odd places of every reading line that is neither wm nor plain; freq_words.json: rule B's list",
        "selection": {"seed": SEED, "cap_per_document": cap, "cap_rule": f"smallest cap from {CAP} up that gives {total} + {SPARE} passages", "min_sites_per_mark": MIN_SITES, "min_paragraph_chars": MIN_PARA,
                      "windows": why["windows"], "dropped_before_rule_b": {k: n for k, n in sorted(why.items()) if k != "windows"},
                      "dropped_by_rule_b_filter": {k: dropped[k] for k in L.SPLITS},
                      "rule": "see windows(), mark_rows() and build() in experiments/e27_data.py; nothing depends on a model"},
        "sources": src, "added_corpus": json.loads((RAW26 / "wiki_hf.meta.json").read_text()),
        "added_corpus_e27": json.loads((RAW / "wiki_hf.meta.json").read_text()) if (RAW / "wiki_hf.meta.json").exists() else None,
        "sites_per_passage": {m: {k: _stat([len(r["rows"][m]["sites"]) for r in out if r["split"] == k]) for k in L.SPLITS} for m in L.ALL_MARKS},
        "marked_len": {m: _stat([len(r["rows"][m]["marked"]) for r in out]) for m in L.ALL_MARKS},
        "spacy": _spacy_version(),
    }  # fmt: skip
    (L.DATA / "meta.json").write_text(json.dumps(_v2(meta), indent=1, ensure_ascii=False))
    print(json.dumps({k: meta[k] for k in ("counts", "sources", "sites_per_passage", "marked_len")}, indent=1))  # fmt: skip
    reading(L.SHARES)
    print(f"reading files written at {time.time() - t0:.0f}s", flush=True)
    verify()


# ----------------------------------------------------------------------------- reading files


def _rng(*key) -> random.Random:
    """A generator that depends on the key alone (mark, kind, passage): the same example comes out
    whatever else is built."""
    return random.Random("e27|" + "|".join(map(str, key)))


def _load() -> tuple[list[dict], dict]:
    """Passages and mark rows from disk: (passages, {pid: {mark: row}})."""
    P = L.read_jsonl(L.DATA / "passages.jsonl")
    rows = {p["pid"]: {} for p in P}
    for m in L.ALL_MARKS:
        for split in L.SPLITS:
            for r in L.read_jsonl(L.DATA / f"{m}_{split}.jsonl.gz"):
                rows[r["pid"]][m] = r
    return P, rows


def _prime(texts) -> None:
    """Make sure the texts are parsed: from the file PARSES if one is given (what is new is added
    to it), else by spaCy, in N_PROC worker processes if there are many."""
    import multiprocessing as mp

    def key(t):
        return hashlib.sha1(t.encode()).hexdigest()

    todo, have = [t for t in dict.fromkeys(texts) if t not in L._PARSE], {}
    if PARSES is not None and PARSES.exists():
        have = {x[0]: x[1:] for x in L.read_jsonl(PARSES)}
        for t in todo:
            if key(t) in have:
                L.prime(t, have[key(t)])
        todo = [t for t in todo if t not in L._PARSE]
    if len(todo) >= 200:
        with mp.Pool(N_PROC) as pool:
            for t, x in zip(todo, pool.map(L.parse, todo, chunksize=64), strict=True):
                L.prime(t, x)
    else:
        for t in todo:
            L.parse(t)
    if PARSES is not None and todo:
        have |= {key(t): list(L._PARSE[t]) for t in todo}
        L.write_jsonl(PARSES, [[k, *x] for k, x in have.items()])


def read_row(mark: str, kind: str, p: dict, rows: dict) -> tuple[list[int], dict] | None:
    """(ids, info) of one reading example, or None if this kind cannot be built for the passage
    (it would be the passage in ordinary tokens). Definitions: notes/e27_interface.md, section 1."""
    from splittok import wm

    r, base, text = rows[mark], mark.removeprefix("v_"), p["text"]
    if kind in ("wm", "plain"):
        return r["marked" if kind == "wm" else "canon"], {}
    T = L.Text(text)
    own, rng = L.places(T, mark), _rng(mark, kind, p["pid"])
    if kind in ("mis", "mis_few", "mis_rate"):
        if kind == "mis":
            n, mode = L.mis_count(rng, L.parse(text)[0], len(own))
        else:
            n, mode = (rng.choice(L.FEW), "few") if kind == "mis_few" else (len(own), "rate")
        ids, info = L.misplaced(T, mark, n, rng, own)
        info["mode"] = mode
    elif kind == "mis_match":
        ids, info = L.matched(T, mark, rng, own, len(r["marked"]))
    else:
        assert mark == base, "held-out kinds are built for the token marks only"
        if kind in ("c_cut", "d_word", "f_half"):
            edits = (
                L.wrong_cut(T, mark, rng)
                if kind == "c_cut"
                else L.wrong_words(T, mark)
                if kind == "d_word"
                else [(x.w.i0, x.w.i1, x.toks) for x in own[::2]]
            )
            ids, n = L.assemble(T.canon, edits)[0], len(edits)
        elif kind == "e_third_sp":
            ids, n = wm.encode(L.tok(), text, "third_sp"), len(wm.sites(L.tok(), text, "third_sp"))
        elif kind == "e_other":
            other = rows["verb" if base == "freq" else "freq"]
            ids, n = other["marked"], len(other["sites"])
        else:
            raise KeyError(kind)
        info = {"n_odd": n}  # words rewritten
    if ids == r["canon"]:
        return None
    got = L.dec(ids)
    assert (got.replace(L.VIS, "") if mark != base else got) == text, (
        "a reading example changed the text"
    )
    info |= {"n_own": len(own), "own_written": sum(L.written(ids, own))}
    if kind in ("mis", "mis_few", "mis_rate", "mis_match", "c_cut", "d_word"):
        assert info["own_written"] == 0, "one of the mark's own places is written the mark's way"
    return ids, info


def _changed(canon, ids) -> list[tuple[int, int]]:
    """Where `ids` are not the ordinary tokens, as byte spans of the text without visible
    characters: every stretch between two neighbouring token boundaries that both share with
    another boundary inside, and (a, a) for a visible character that sits on a shared boundary."""
    v, vis = L.vocab(), L.vis_id()
    cb, nb, dag, o = set(L.offsets(canon)), {0}, [], 0
    for t in ids:
        if t == vis:
            dag.append(o)
        else:
            o += len(v.bytes_of[t])
            nb.add(o)
    common, odd = sorted(cb & nb), sorted(cb ^ nb)
    out = [(a, z) for a, z in itertools.pairwise(common) if any(a < x < z for x in odd)]
    return sorted(out + [(x, x) for x in dag if x in cb])


def _words_changed(text: str, canon, ids) -> int | None:
    """Number of alphabetic words (each with its one leading space) that hold a change of
    `_changed`; None if a change is not inside one word. ASCII text."""
    ws = [(a - (a > 0 and text[a - 1] == " "), z) for a, z in ((m.start(), m.end()) for m in re.finditer(r"\b[A-Za-z]+\b", text))]  # fmt: skip
    hit = set()
    for a, z in _changed(canon, ids):
        k = [n for n, (wa, wz) in enumerate(ws) if (wa <= a and z <= wz and a < z) or (a == z and (wa == a or wa < a < wz))]  # fmt: skip
        if len(k) != 1:
            return None
        hit.add(k[0])
    return len(hit)


def _train_roles(n: int, share: int) -> list[str]:
    """Kind of each training passage (by its line number) at one share of misplaced examples: one
    fixed order of the passages; the first half is wm at every share, the next share% is mis
    (so a smaller share is a subset of a larger one), the rest plain."""
    assert 0 <= share <= 50
    order = _rng("read", "train").sample(range(n), n)
    n_mis, kind = round(n * share / 100), ["plain"] * n
    for i in order[: n // 2]:
        kind[i] = "wm"
    for i in order[n // 2 : n // 2 + n_mis]:
        kind[i] = "mis"
    return kind


def _train_match(n: int) -> list[bool]:
    """Which training passages (by line number) get a matched example IF they are mis at a share:
    along the fixed order of `_train_roles`, one of every two neighbouring mis passages, chosen by
    one fixed seed. So half of the mis examples are matched at every share, and the choice at a
    smaller share is the one at a larger share."""
    order, rng, out = _rng("read", "train").sample(range(n), n)[n // 2 :], _rng("read", "train", "match"), [False] * n  # fmt: skip
    for a in range(0, len(order), 2):
        pair, k = order[a : a + 2], rng.randrange(2)
        if k < len(pair):
            out[pair[k]] = True
    return out


def _val_roles(n: int) -> list[str]:
    """Kind of each validation passage: half wm, the rest in thirds plain, mis_match, mis_few."""
    order = _rng("read", "val").sample(range(n), n)
    third, kind = (n - n // 2) // 3, ["mis_few"] * n
    for i in order[: n // 2]:
        kind[i] = "wm"
    for i in order[n // 2 : n // 2 + third]:
        kind[i] = "plain"
    for i in order[n // 2 + third : n // 2 + 2 * third]:
        kind[i] = "mis_match"
    return kind


def reading_rows(shares, P=None, rows=None) -> tuple[dict, list[dict]]:
    """({file name: lines}, info lines) of every reading file."""
    if P is None:
        P, rows = _load()
    L.freq_words()
    _prime([p["text"] for p in P if p["split"] != "gen"])
    by = {s: [p for p in P if p["split"] == s] for s in L.SPLITS}
    files, info, done = {}, [], {}

    def line(name, mark, kind, p, how=None):
        """`kind` is what the file says; `how` the kind that is built (a matched `mis`)."""
        key = (mark, how or kind, p["pid"])
        if key not in done:  # the same example in every file it appears in (nested shares)
            done[key] = read_row(mark, how or kind, p, rows[p["pid"]])
        if done[key] is None:
            return
        ids, inf = done[key]
        files[name].append({"pid": p["pid"], "kind": kind, "label": int(kind == "wm"), "ids": ids})
        if inf:
            info.append({"file": name, "pid": p["pid"], "kind": kind, **inf})

    for mark in L.ALL_MARKS:
        for share in sorted(shares):
            name = f"read_{mark}_train_m{share:02d}.jsonl.gz"
            files[name] = []
            roles, match = _train_roles(len(by["train"]), share), _train_match(len(by["train"]))
            for p, kind, m in zip(by["train"], roles, match, strict=True):
                line(name, mark, kind, p, "mis_match" if kind == "mis" and m else None)
            assert len(files[name]) == len(by["train"]), "a training passage has no example"
        name = f"read_{mark}_val.jsonl.gz"
        files[name] = []
        for p, kind in zip(by["val"], _val_roles(len(by["val"])), strict=True):
            line(name, mark, kind, p)
        assert len(files[name]) == len(by["val"]), "a validation passage has no example"
        name = f"read_{mark}_test.jsonl.gz"
        files[name] = []
        kinds = ("wm", "plain", "mis_few", "mis_rate", *(L.HELD_OUT if mark in L.MARKS else ()), "mis_match")  # fmt: skip
        for p in by["test"]:
            for kind in kinds:
                line(name, mark, kind, p)
    return files, info


def reading(shares) -> None:
    """Write the reading files for the given shares of misplaced examples (percent of all training
    examples) and record the shares in meta.json. Shares already on disk keep their files, and
    their lines are the same whatever other shares are built."""
    meta = json.loads((L.DATA / "meta.json").read_text())
    shares = sorted({int(s) for s in shares} | set(meta["shares"]))
    files, info = reading_rows(shares)
    for name, lines in files.items():
        L.write_jsonl(L.DATA / name, lines)
    L.write_jsonl(L.DATA / "info_reading.jsonl.gz", info)
    meta["shares"] = shares
    meta["reading_counts"] = {
        name: dict(collections.Counter(x["kind"] for x in lines)) for name, lines in files.items()
    }
    (L.DATA / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))


# ----------------------------------------------------------------------------- verify


def _expect(text: str, canon, spans, first_only: bool, sep=None) -> list:
    """Written out again without e27_lib's rule code: the places (i0, i1, tokens) of the words at
    the char spans `spans` cut after each vowel (ASCII text, so chars are bytes)."""
    off = L.offsets(canon)
    at = {o: i for i, o in enumerate(off)}
    out = []
    for c0, c1 in spans:
        a = c0 - 1 if c0 > 0 and text[c0 - 1] == " " else c0
        w = text[c0:c1]
        cuts = [i + 1 for i in range(len(w) - 1) if w[i] in "aeiouAEIOU"]
        cuts = cuts[:1] if first_only else cuts
        if a not in at or c1 not in at or not cuts:
            continue
        pcs = [text[a : c0 + cuts[0]]] + [w[x:y] for x, y in zip(cuts, cuts[1:] + [len(w)], strict=True)]  # fmt: skip
        toks = [L.enc(x) for x in pcs]
        if [t for x in toks for t in x] == canon[at[a] : at[c1]]:
            continue
        flat = []
        for n, t in enumerate(toks):
            flat += ([sep] if sep is not None and n else []) + t
        out.append((at[a], at[c1], flat))
    return out


def _snippet(canon, ids, n: int = 40) -> dict:
    """About n ordinary tokens of a passage, starting a few tokens before the first place where
    `ids` differ, and the same stretch of text as written in `ids`."""
    v, vis, off = L.vocab(), L.vis_id(), L.offsets(canon)
    o, first = 0, {}
    for j, t in enumerate([*ids, None]):
        first.setdefault(o, j)
        o += 0 if t is None or t == vis else len(v.bytes_of[t])
    ch = _changed(canon, ids)
    s = max(0, max(k for k, x in enumerate(off) if x <= ch[0][0]) - 6) if ch else 0
    while off[s] not in first:
        s -= 1
    e = min(len(canon), s + n)
    while off[e] not in first:
        e += 1
    return {"ordinary": L.show(canon[s:e]), "written": L.show(ids[first[off[s]] : first[off[e]]])}


def _redraws(cs) -> dict:
    """How often a misplaced odd place had to be drawn again because it would have written one of
    the mark's own places the mark's way (over all mis, mis_few and mis_rate examples)."""
    n, r = sum(c["odd_places"] for c in cs), sum(c["redraws"] for c in cs)
    return {"odd_places": n, "redraws": r, "redraws_per_100_odd_places": round(100 * r / n, 2), "examples": sum(c["examples"] for c in cs)}  # fmt: skip


def _new_bounds(text: str, canon, ids) -> tuple[int, int]:
    """(token boundaries of `ids` that the ordinary tokens do not have, how many of them fall right
    after a vowel): what a reader can see of the cuts. A visible character is zero bytes wide.
    ASCII text."""
    v, vis = L.vocab(), L.vis_id()
    cb, new, o = set(L.offsets(canon)), set(), 0
    for t in ids:
        if t != vis:
            o += len(v.bytes_of[t])
            if o not in cb:
                new.add(o)
    return len(new), sum(text[o - 1] in L.VOWELS for o in new)


def _pcts(xs) -> dict:
    import numpy as np

    p5, p50, p95 = (float(x) for x in np.percentile(xs, [5, 50, 95]))
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), 2), "p5": p5, "p50": p50, "p95": p95}


def _mix(share: dict, old: bool = False) -> float | None:
    """Accuracy in percent of a rule on the headline test mix, from the share it calls watermark
    per kind: wm 1/2 and plain, mis_few, mis_match 1/6 each (old: plain and mis_few 1/4 each)."""
    neg = ("plain", "mis_few") if old else ("plain", "mis_few", "mis_match")
    if any(k not in share for k in ("wm", *neg)):
        return None
    return round(50 * share["wm"] + 50 * sum(1 - share[k] for k in neg) / len(neg), 2)


def _length_baseline(train: dict, test: list) -> dict:
    """What counting tokens alone gives: per training file the threshold t that maximizes the
    accuracy of "watermark iff at least t tokens" on its lines, then on the test file the share
    of every kind called watermark and the accuracy on the headline mix; and the best threshold
    for the headline mix chosen on the test file itself."""
    by = collections.defaultdict(list)
    for x in test:
        by[x["kind"]].append(len(x["ids"]))

    def at(t):
        share = {k: sum(n >= t for n in ns) / len(ns) for k, ns in by.items()}
        return {"threshold": t, "headline_mix_acc": _mix(share), "old_mix_acc": _mix(share, True),
                "called_watermark_pct": {k: round(100 * x, 2) for k, x in share.items()}}  # fmt: skip

    out = {}
    for name, lines in train.items():
        n = collections.Counter((len(x["ids"]), x["label"]) for x in lines)
        ts = sorted({k for k, _ in n} | {max(k for k, _ in n) + 1})
        t = max(ts, key=lambda t: (sum(c for (k, y), c in n.items() if (k >= t) == y), -t))
        out[name] = {"train_acc": round(100 * sum(c for (k, y), c in n.items() if (k >= t) == y) / len(lines), 2), **at(t)}  # fmt: skip
    ts = sorted({n for ns in by.values() for n in ns})
    out["best_on_test_mix"] = at(max(ts, key=lambda t: (at(t)["headline_mix_acc"], -t)))
    return out


def verify() -> None:
    """Re-read every file from disk and check it; writes verify.json and, only if every check
    passes, the line "ready" to READY in the data folder (a READY left by an earlier run is
    removed if a check fails). A folder of another data version is refused and not touched."""
    if _version(L.DATA) != L.DATA_VERSION:
        raise SystemExit(f"{L.DATA} holds data version {_version(L.DATA)}, this script checks version {L.DATA_VERSION}; nothing was touched")  # fmt: skip
    try:
        _verify()
    except BaseException:
        (L.DATA / "READY").unlink(missing_ok=True)
        raise


def _verify() -> None:
    from splittok import wm

    t0 = time.time()
    tok, v = L.tok(), L.vocab()
    meta = json.loads((L.DATA / "meta.json").read_text())
    q, vis, sp = meta["question_ids"], meta["visible_id"], meta["space_id"]
    assert q == L.enc(L.QUESTION) and L.enc(L.QUESTION + " Yes") == q + [meta["yes_id"]]
    assert L.enc(L.QUESTION + " No") == q + [meta["no_id"]] and meta["yes_id"] != meta["no_id"]
    assert v.bytes_of[meta["yes_id"]] == b" Yes" and v.bytes_of[meta["no_id"]] == b" No"
    assert v.bytes_of[vis] == L.VIS.encode() and v.bytes_of[sp] == b" " and meta["bos_id"] == L.BOS
    assert not any(L.VIS.encode() in b for i, b in v.bytes_of.items() if i != vis), (
        "the visible character is part of another token"
    )
    assert meta["marks"] == list(L.ALL_MARKS) and meta["read_kinds"] == L.KINDS_V2
    assert meta["visible_char"] == L.VIS and set(L.SHARES) <= set(meta["shares"])
    assert meta["data_version"] == L.DATA_VERSION and list(L.KINDS_V2.values()) == list(range(len(L.KINDS_V2)))  # fmt: skip
    assert {k: c for k, c in L.KINDS_V2.items() if k in L.KINDS} == L.KINDS, (
        "a version-1 code moved"
    )
    # files taken over from version 1: still the bytes that were copied, and those of the source folder
    unchanged, src = {}, None
    if "unchanged_from" in meta:
        src = ROOT / meta["unchanged_from"]["folder"]
        src = src if src.is_dir() and src.resolve() != L.DATA.resolve() and _version(src) == 1 else None  # fmt: skip
        assert set(meta["unchanged_from"]["sha256"]) == set(UNCHANGED)
        for name, h in meta["unchanged_from"]["sha256"].items():
            assert _sha(L.DATA / name) == h, f"{name} changed since it was copied"
            there = _sha(src / name) if src is not None else None
            assert there in (None, h), f"{name} differs from {src}"
            unchanged[name] = {"sha256": h, "same_as_when_copied": True, "same_as_version_1_folder_now": None if there is None else True}  # fmt: skip
    fw = json.loads((L.DATA / "freq_words.json").read_text())
    fset = set(fw["words"])
    assert len(fw["words"]) == len(fset) == L.N_FREQ == len(fw["counts"])
    assert all(w.isalpha() and w.islower() and len(w) >= L.FREQ_MIN_LEN and len(L.enc(" " + w)) == 1 for w in fset)  # fmt: skip
    L.set_freq(fw["words"])

    P, rows = _load()
    assert all(set(p) == {"pid", "split", "text"} for p in P)
    assert {k: sum(r["split"] == k for r in P) for k in L.SPLITS} == L.SPLITS == meta["counts"]
    assert len({r["pid"] for r in P}) == len(P) == len({r["text"] for r in P})
    by_doc = {}
    for r in P:
        by_doc.setdefault(_doc_of(r["pid"]), set()).add(r["split"])
    assert all(len(s) == 1 for s in by_doc.values()), "a document is in two splits"
    by = {s: [p for p in P if p["split"] == s] for s in L.SPLITS}
    # rule B's list is what the stored training passages give, up to the passages its filter replaced
    words2, counts2 = freq_list([p["text"] for p in by["train"]])
    same_list = words2 == fw["words"] and counts2 == fw["counts"]
    assert same_list or fw["train_passages_not_counted"] > 0, "rule B's list is not that of the training passages"  # fmt: skip
    L._PARSE.clear()  # not what the build kept: parsed anew, or read from the file --parses
    _prime([p["text"] for p in P])  # (every parse is compared with a fresh spaCy run below)

    S = {m: {s: {"places": [], "extra": [], "one": 0, "n": 0, "toks": 0} for s in L.SPLITS} for m in L.ALL_MARKS}  # fmt: skip
    checks = collections.Counter()
    for split in L.SPLITS:
        for m in L.ALL_MARKS:
            R = L.read_jsonl(L.DATA / f"{m}_{split}.jsonl.gz")
            assert [r["pid"] for r in R] == [p["pid"] for p in by[split]]
            assert all(set(r) == {"pid", "canon", "marked", "sites", "csites"} for r in R)
        for p in by[split]:
            text, rs = p["text"], rows[p["pid"]]
            canon = rs["verb"]["canon"]
            assert text.isascii() and "\n" not in text and canon == L.enc(text) and len(canon) == L.N_TOK  # fmt: skip
            assert L.dec(canon) == text and L.enc(text + L.QUESTION) == canon + q
            doc = wm._nlp()(text)
            verbs, nouns = (
                [(t.idx, t.idx + len(t.text)) for t in doc if t.pos_ == pos and t.is_alpha]
                for pos in ("VERB", "NOUN")
            )
            assert (sum(1 for _ in doc.sents), tuple(verbs), tuple(nouns)) == L.parse(text)
            lists = [m.span() for m in re.finditer(r"\b[A-Za-z]+\b", text) if m.group().lower() in fset]  # fmt: skip
            off_c = L.offsets(canon)
            for m in L.ALL_MARKS:
                r, base = rs[m], m.removeprefix("v_")
                marked, sites, csites = r["marked"], r["sites"], r["csites"]
                assert r["canon"] == canon, "canon differs between marks"
                assert {k: r[k] for k in ("canon", "marked", "sites", "csites")} == L.mark_row(text, m), "the file is not what the rule gives"  # fmt: skip
                # the same places and tokens, computed without the rule code of e27_lib
                exp = _expect(text, canon, lists if base == "freq" else verbs, base == "verb1", vis if m != base else None)  # fmt: skip
                assert [[a, z] for a, z, _ in exp] == csites and len(sites) == len(
                    csites
                ) >= MIN_SITES
                assert [marked[i:j] for i, j in sites] == [t for _, _, t in exp]
                assert all(marked[i:j] != canon[a:z] and i < j and a < z for (i, j), (a, z) in zip(sites, csites, strict=True))  # fmt: skip
                # outside the places the two id lists are the same, token for token
                i = a = 0
                for (i1, j1), (a1, z1) in zip(sites, csites, strict=True):
                    assert i <= i1 and a <= a1 and marked[i:i1] == canon[a:a1]
                    i, a = j1, z1
                assert marked[i:] == canon[a:]
                got = L.dec(marked)
                if m == base:
                    assert got == text and vis not in marked and marked != canon
                    assert b"".join(v.bytes_of[t] for t in marked) == text.encode()
                    assert not any(L.check(canon, m)["ok"])
                    checks["decode(marked) == text"] += 1
                else:
                    assert got.replace(L.VIS, "") == text and L.enc(got) == marked and L.enc(got + L.QUESTION) == marked + q  # fmt: skip
                    assert csites == rs[base]["csites"], (
                        "a visible reference has other places than its rule"
                    )
                    words = [text[off_c[a] : off_c[z]].lstrip(" ") for a, z in csites]
                    n_cuts = sum(1 if base == "verb1" else sum(c in "aeiouAEIOU" for c in w[:-1]) for w in words)  # fmt: skip
                    assert (
                        marked.count(vis) == n_cuts == sum(marked[i:j].count(vis) for i, j in sites)
                    )
                    # without the visible characters each place holds the rule's tokens
                    assert [[t for t in marked[i:j] if t != vis] for i, j in sites] == [rs[base]["marked"][i:j] for i, j in rs[base]["sites"]]  # fmt: skip
                    checks["visible: text plus daggers, encode(decode(marked)) == marked"] += 1
                c = L.check(marked, m)
                assert c["n"] == len(sites) and all(c["ok"])
                st = S[m][split]
                st["places"].append(len(sites))
                st["extra"].append(len(marked) - len(canon))
                st["one"] += sum(z - a == 1 for a, z in csites)
                st["n"] += len(sites)
                st["toks"] += sum(j - i for i, j in sites)
    print(f"mark files verified at {time.time() - t0:.0f}s", flush=True)

    # reading files: the lines on disk are what the builder gives, and every property again from the ids
    files, info = reading_rows(meta["shares"], P, rows)
    assert info == L.read_jsonl(L.DATA / "info_reading.jsonl.gz")
    I = {(x["file"], x["pid"], x["kind"]): x for x in info}
    text_of = {p["pid"]: p["text"] for p in P}
    counts, odd, examples, counted = {}, {}, {m: {} for m in L.ALL_MARKS}, set()
    lens, seen, lone = collections.defaultdict(list), {}, [v.id_of[b"d"], v.id_of[b"ng"]]
    for name, lines in files.items():
        D = L.read_jsonl(L.DATA / name)
        assert D == lines, f"{name} is not what the builder gives"
        mark = next(m for m in sorted(L.ALL_MARKS, key=len, reverse=True) if name.startswith(f"read_{m}_"))  # fmt: skip
        base = mark.removeprefix("v_")
        counts[name] = dict(collections.Counter(x["kind"] for x in D))
        assert all(set(x) == {"pid", "kind", "label", "ids"} for x in D)
        for x in D:
            text, r, kind, ids = text_of[x["pid"]], rows[x["pid"]][mark], x["kind"], x["ids"]
            assert x["label"] == int(kind == "wm") and kind in L.KINDS_V2
            lens[name, kind].append(len(ids))
            if name.endswith("_test.jsonl.gz") and kind in ("wm", "plain", "mis_few", "mis_match"):
                g = seen.setdefault((mark, kind), collections.Counter())
                nb = _new_bounds(text_of[x["pid"]], rows[x["pid"]][mark]["canon"], ids)
                g["examples"] += 1
                g["with_lone_d_or_ng"] += any(t in ids for t in lone)
                g["new_token_boundaries"] += nb[0]
                g["new_token_boundaries_after_vowel"] += nb[1]
            got = L.dec(ids)
            assert (got.replace(L.VIS, "") if mark != base else got) == text
            if mark != base:
                assert L.enc(got) == ids and L.enc(got + L.QUESTION) == ids + q
            else:
                assert vis not in ids
            if kind == "wm":
                assert ids == r["marked"]
                continue
            if kind == "plain":
                assert ids == r["canon"]
                continue
            assert ids != r["canon"] and ids != r["marked"]
            inf = I[name, x["pid"], kind]
            # the mark's own places, from the mark file alone: are they written the mark's way?
            off_c = L.offsets(r["canon"])
            o, first, last = 0, {}, {}
            for n, t in enumerate([*ids, None]):
                first.setdefault(o, n)
                last[o] = n
                o += 0 if t is None or t == vis else len(v.bytes_of[t])
            own = sum(
                off_c[a] in last and off_c[z] in first and ids[last[off_c[a]] : first[off_c[z]]] == r["marked"][i:j]
                for (i, j), (a, z) in zip(r["sites"], r["csites"], strict=True)
            )  # fmt: skip
            assert own == inf["own_written"] and inf["n_own"] == len(r["sites"])
            assert inf["n_odd"] >= 1
            if kind == "mis":
                lens[name, f"mis:{inf['mode']}"].append(len(ids))
            # the statistics count an example once, whatever the number of files it is in
            first_time = (mark, kind, x["pid"]) not in counted
            counted.add((mark, kind, x["pid"]))
            key = (mark, kind if kind != "mis" else f"mis:{inf['mode']}")
            a = odd.setdefault(key, collections.Counter()) if first_time else collections.Counter()
            a["examples"] += 1
            a["odd_places"] += inf["n_odd"]
            a["own_places"] += inf["n_own"]
            a["own_places_written_the_marks_way"] += own
            if inf.get("mode") == "match":  # as many odd tokens as the watermark adds
                assert kind in ("mis", "mis_match") and own == 0
                assert _words_changed(text, r["canon"], ids) == inf["n_odd"] <= inf["n_cuts"]
                assert len(ids) - len(r["marked"]) == inf["len_diff"]
                assert inf["cuts_wm"] == sum(len(L.cuts_of(text[off_c[a_] : off_c[z_]].lstrip(" "), base)) for a_, z_ in r["csites"])  # fmt: skip
                if mark != base:  # the cuts are where the visible characters are
                    at = [o_ for o_, n_ in last.items() for t in ids[first[o_] : n_] if t == vis]
                    assert len(at) == ids.count(vis) == inf["n_cuts"]
                    assert sum(text[o_ - 1] in L.VOWELS for o_ in at) == inf["n_after_vowel"]
                for k in (
                    "n_cuts",
                    "cuts_wm",
                    "n_after_vowel",
                    "redraws",
                    "unstable",
                    "tune_steps",
                ):
                    a[k] += inf[k]
                a["within_tolerance"] += abs(inf["len_diff"]) <= L.MATCH_TOL
                a["same_length"] += inf["len_diff"] == 0
                a["len_diff_sum"] += inf["len_diff"]
                a["len_diff_abs_max"] = max(a["len_diff_abs_max"], abs(inf["len_diff"]))
            elif kind in ("mis", "mis_few", "mis_rate"):
                assert own == 0 and inf["n_odd"] == inf["n_a"] + inf["n_b"] <= inf["n_target"]
                assert _words_changed(text, r["canon"], ids) == inf["n_odd"], (
                    "odd places are not one per word"
                )
                if mark != base:
                    assert ids.count(vis) == inf["n_odd"]
                for k in ("n_a", "n_b", "redraws", "unstable"):
                    a[k] += inf[k]
                a["short_of_target"] += inf["n_odd"] < inf["n_target"]
                if kind == "mis_few":
                    assert inf["n_target"] in L.FEW
                if kind == "mis_rate":
                    assert inf["n_target"] == inf["n_own"]
            else:
                assert len(_changed(r["canon"], ids)) >= inf["n_odd"]
            if kind in ("c_cut", "d_word"):
                assert own == 0
            elif kind == "e_third_sp":
                assert ids == wm.encode(tok, text, "third_sp")
                assert ids.count(sp) - r["canon"].count(sp) == inf["n_odd"] == len(ids) - L.N_TOK
            elif kind == "e_other":
                other = rows[x["pid"]]["verb" if base == "freq" else "freq"]
                assert ids == other["marked"] and inf["n_odd"] == len(other["sites"])
            elif kind == "f_half":
                assert own == (len(r["sites"]) + 1) // 2 == inf["n_odd"]
                for n, ((i, j), (a_, z_)) in enumerate(zip(r["sites"], r["csites"], strict=True)):
                    w = ids[first[off_c[a_]] : first[off_c[z_]]]
                    assert w == (r["marked"][i:j] if n % 2 == 0 else r["canon"][a_:z_])
        for (
            x
        ) in D:  # ten examples per mark and kind: from the test file, `mis` from a training file
            if name.endswith("_test.jsonl.gz") or x["kind"] == "mis":
                ex = examples[mark].setdefault(x["kind"], [])
                if len(ex) < 10 and x["pid"] not in {e["pid"] for e in ex}:
                    ex.append(
                        {"pid": x["pid"], **_snippet(rows[x["pid"]][mark]["canon"], x["ids"])}
                    )
    # nesting of the training files across shares, and the counts of every file
    n_train = L.SPLITS["train"]
    for mark in L.ALL_MARKS:
        T = {s: files[f"read_{mark}_train_m{s:02d}.jsonl.gz"] for s in meta["shares"]}
        prev = None
        for s in sorted(T):
            D = T[s]
            assert [x["pid"] for x in D] == [p["pid"] for p in by["train"]]
            c = collections.Counter(x["kind"] for x in D)
            n_mis = round(n_train * s / 100)
            assert c == collections.Counter({"wm": n_train // 2, "mis": n_mis, "plain": n_train - n_train // 2 - n_mis}) - collections.Counter()  # fmt: skip
            name = f"read_{mark}_train_m{s:02d}.jsonl.gz"
            n_match = sum(
                I[name, x["pid"], "mis"]["mode"] == "match" for x in D if x["kind"] == "mis"
            )
            assert abs(2 * n_match - n_mis) <= 1, "not half of the mis examples are matched"
            wm_now = {x["pid"] for x in D if x["kind"] == "wm"}
            mis_now = {x["pid"]: x["ids"] for x in D if x["kind"] == "mis"}
            if prev is not None:
                assert wm_now == prev[0], "the wm passages differ between shares"
                assert all(mis_now.get(k) == i for k, i in prev[1].items()), (
                    "mis examples are not nested"
                )
            prev = (wm_now, mis_now)
        c = counts[f"read_{mark}_val.jsonl.gz"]
        assert c == dict(collections.Counter(_val_roles(L.SPLITS["val"]))) == meta["val_counts"]
        c = counts[f"read_{mark}_test.jsonl.gz"]
        assert c["wm"] == c["plain"] == c["mis_match"] == c["mis_few"] == L.SPLITS["test"]
        assert set(c) <= {"wm", "plain", "mis_few", "mis_rate", "mis_match", *(L.HELD_OUT if mark in L.MARKS else ())}  # fmt: skip
    wm_sets = [{x["pid"] for x in files[f"read_{m}_train_m00.jsonl.gz"] if x["kind"] == "wm"} for m in L.ALL_MARKS]  # fmt: skip
    assert all(s == wm_sets[0] for s in wm_sets), "the wm passages differ between marks"

    kept = None
    if src is not None:
        kept = collections.Counter()
        for name, lines in files.items():
            if not (src / name).exists():
                continue
            old = L.read_jsonl(src / name)
            if name.endswith("_test.jsonl.gz"):  # every line of version 1, in its order
                assert [x for x in lines if x["kind"] != "mis_match"] == old
                kept["test lines identical to version 1"] += len(old)
                continue
            assert [x["pid"] for x in old] == [x["pid"] for x in lines]
            for o, x in zip(old, lines, strict=True):
                if name.endswith("_val.jsonl.gz"):
                    assert o == x or (o["kind"] != "wm" and x["kind"] == "mis_match")
                    kept["val lines identical to version 1" if o == x else "val lines now mis_match"] += 1  # fmt: skip
                else:  # training: same kind; the ids change exactly where the example is now matched
                    now = x["kind"] == "mis" and I[name, x["pid"], "mis"]["mode"] == "match"
                    assert o["kind"] == x["kind"] and (o == x) != now
                    kept["train lines now matched" if now else "train lines identical to version 1"] += 1  # fmt: skip

    lengths = {}
    for (name, kind), xs in sorted(lens.items()):
        lengths.setdefault(name, {})[kind] = _pcts(xs)
    baseline = {
        m: _length_baseline(
            {
                f"m{s:02d}": files[f"read_{m}_train_m{s:02d}.jsonl.gz"]
                for s in sorted(meta["shares"])
            },
            files[f"read_{m}_test.jsonl.gz"],
        )
        for m in L.ALL_MARKS
    }
    give = {}
    for m in L.ALL_MARKS:
        g = {k: seen[m, k] for k in ("wm", "plain", "mis_few", "mis_match")}
        share = {k: c["with_lone_d_or_ng"] / c["examples"] for k, c in g.items()}
        mm, base = odd[m, "mis_match"], m.removeprefix("v_")
        cuts = [L.cuts_of(text_of[p["pid"]][off[a] : off[z]].lstrip(" "), base)
                for p in by["test"] for r in [rows[p["pid"]][m]] for off in [L.offsets(r["canon"])] for a, z in r["csites"]]  # fmt: skip
        words = [text_of[p["pid"]][off[a] : off[z]].lstrip(" ")
                 for p in by["test"] for r in [rows[p["pid"]][m]] for off in [L.offsets(r["canon"])] for a, z in r["csites"]]  # fmt: skip
        give[m] = {
            "cut_points_after_a_vowel_pct": {
                "wm": round(100 * sum(w[k - 1] in L.VOWELS for w, ks in zip(words, cuts, strict=True) for k in ks) / sum(map(len, cuts)), 2),
                "mis_match": round(100 * mm["n_after_vowel"] / mm["n_cuts"], 2),
            },
            "new_token_boundaries_after_a_vowel_pct": {k: round(100 * c["new_token_boundaries_after_vowel"] / c["new_token_boundaries"], 2) for k, c in g.items() if c["new_token_boundaries"]},
            "new_token_boundaries_per_passage": {k: round(c["new_token_boundaries"] / c["examples"], 2) for k, c in g.items()},
            "lone_d_or_ng": {"rule": "watermark iff the passage holds a token that is exactly d or ng",
                             "headline_mix_acc": _mix(share), "passages_with_one_pct": {k: round(100 * x, 2) for k, x in share.items()}},
        }  # fmt: skip
    matched = {}
    for (m, k), c in sorted(odd.items()):
        if k in ("mis:match", "mis_match"):
            matched[f"{m}/{k}"] = {
                "examples": c["examples"], "words_cut_per_example": round(c["odd_places"] / c["examples"], 2),
                "places_of_the_mark_per_example": round(c["own_places"] / c["examples"], 2),
                "cuts_per_example": round(c["n_cuts"] / c["examples"], 2), "cuts_of_the_mark_per_example": round(c["cuts_wm"] / c["examples"], 2),
                "same_token_count_pct": round(100 * c["same_length"] / c["examples"], 2),
                "within_tolerance_pct": round(100 * c["within_tolerance"] / c["examples"], 2), "mean_token_difference": round(c["len_diff_sum"] / c["examples"], 3),
                "largest_token_difference": c["len_diff_abs_max"], "cuts_after_a_vowel_pct": round(100 * c["n_after_vowel"] / c["n_cuts"], 2),
                "redraws": c["redraws"], "unstable": c["unstable"], "tune_steps_per_example": round(c["tune_steps"] / c["examples"], 2),
            }  # fmt: skip

    mark_stats = {
        m: {
            s: {
                "passages": len(S[m][s]["places"]),
                "places_per_passage": _stat(S[m][s]["places"]),
                "token_inflation_pct": round(100 * sum(S[m][s]["extra"]) / (L.N_TOK * len(S[m][s]["extra"])), 2),
                "one_token_places_pct": round(100 * S[m][s]["one"] / S[m][s]["n"], 2),
                "tokens_per_place": round(S[m][s]["toks"] / S[m][s]["n"], 3),
            }
            for s in L.SPLITS
        }
        for m in L.ALL_MARKS
    }  # fmt: skip
    for m in L.ALL_MARKS:  # ten examples per mark (the watermark itself), from the test passages
        examples[m]["wm"] = [{"pid": p["pid"], **_snippet(rows[p["pid"]][m]["canon"], rows[p["pid"]][m]["marked"])} for p in by["test"][:10]]  # fmt: skip
    sha = {}
    for path in sorted(L.DATA.iterdir()):
        if path.name not in ("verify.json", "READY") and path.is_file():
            sha[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    out = {
        "passages": meta["counts"], "documents": len(by_doc),
        "marks": mark_stats, "reading_files": counts,
        "odd_places": {f"{m}/{k}": dict(c) for (m, k), c in sorted(odd.items())},
        "redraws": {m: _redraws([c for (mm, k), c in odd.items() if mm == m and k.startswith("mis") and "match" not in k]) for m in L.ALL_MARKS},
        "data_version": meta["data_version"], "matched": matched, "token_counts": lengths,
        "length_only_baseline": baseline, "give_aways": give,
        "unchanged_files": unchanged, "kept_from_version_1": dict(kept) if kept is not None else None,
        "round_trip_checks": dict(checks),
        "freq_list_equals_recount_on_final_train": same_list,
        "checked": ["meta ids", "counts per split", "no document in two splits", "canon == encode(text), 128 tokens, identical for the five marks",
                    "every mark file equals the rule's output on a fresh parse", "places and their tokens recomputed without the rule code",
                    "marked outside sites == canon outside csites", "decode(marked) == text (visible: text plus daggers, encode(decode) == marked, also before the question)",
                    "every reading file equals the builder's output", "labels, kinds and counts", "wm ids == marked, plain ids == canon",
                    "misplaced examples: text unchanged, no own place written the mark's way, number of changed stretches == odd places",
                    "training files nested across shares and the wm passages the same for every mark", "held-out kinds as defined"],
        "sha256": sha, "examples": examples,
    }  # fmt: skip
    (L.DATA / "verify.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for m in L.ALL_MARKS:
        print(f"\n== {m}: " + json.dumps(mark_stats[m]["test"]))
        for kind, ex in examples[m].items():
            print(f"-- {m} / {kind} ({len(ex)} examples)")
            for e in ex:
                print("   ordinary:", e["ordinary"])
                print("   written :", e["written"])
    print(json.dumps({"reading_files": counts, "odd_places": out["odd_places"], "redraws": out["redraws"]}, indent=1))  # fmt: skip
    print(json.dumps({k: out[k] for k in ("matched", "length_only_baseline", "give_aways", "kept_from_version_1")}, indent=1))  # fmt: skip
    print(json.dumps({n: x for n, x in lengths.items() if "_test" in n or "_m33" in n}, indent=1))
    (L.DATA / "READY").write_text("ready\n")
    print(f"verified: {len(P)} passages in {time.time() - t0:.0f}s; READY written", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    for opt in ("--data", "--parses"):  # the data folder (default data/e27); a file of parses
        if opt in args:
            i = args.index(opt)
            if opt == "--data":
                L.DATA = Path(args[i + 1]).resolve()
            else:
                PARSES = Path(args[i + 1]).resolve()
            del args[i : i + 2]
    if args[0] == "read":
        if _version(L.DATA) != L.DATA_VERSION:
            raise SystemExit(f"{L.DATA} holds another data version; nothing was touched")
        (L.DATA / "READY").unlink(missing_ok=True)  # rewritten files are not verified yet
        reading([int(x) for x in args[1:]] or L.SHARES)
        verify()
    elif args[0] == "upgrade":
        upgrade(Path(args[1]))
    else:
        {"fetch": fetch, "build": build, "verify": verify}[args[0]]()
