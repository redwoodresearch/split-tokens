"""E26 data (laptop: tokenizer and spaCy only). Builds everything under data/e26/ that the remote
trainer reads; nothing on the remote side tokenizes. Spec: notes/e26_design.md.

    uv run experiments/e26_data.py fetch              # extra Wikipedia rows -> data/e26_raw/ (public, no login)
    uv run python -I experiments/e26_data.py build    # passages, mark files, visible reference, meta, READY
    uv run python -I experiments/e26_data.py verify   # re-check every file from disk (also run by build)

(-I: the build reads downloaded text, so Python is started without the current directory on its
path. Set HF_HUB_OFFLINE=1 once the tokenizer is in the local cache. build uses 4 processes, ~5 min.)

Text: the repository's Wikipedia pages (data/e17_raw_wiki_{new,old}.jsonl.gz) give only about 560
usable passages, so rows 0..11,999 of the Hub dataset wikimedia/wikipedia, config 20231101.en, are
added (data/e26_raw/wiki_hf.meta.json records the dataset commit). Passages are chosen from the
text and the tokenizer alone (`windows`, `mark_rows`), at most `cap` per document (the smallest
cap from CAP up that gives enough), and whole documents go to one split.

Files (data/e26/; positions index the stored id lists, which have no BOS)
  passages.jsonl               {pid, split, text, doc, source}
  <mark>_<split>.jsonl.gz      {pid, canon, marked, sites, after} for third, third_sp, tword_af:
                               `marked` is `splittok.wm.encode` of the text, `sites` the mark's own
                               token (first piece of the split word / the lone space), `after` the
                               token that follows it.
  v_<mark>_<split>.jsonl.gz    visible reference: the same places, with the character L.VIS added to
                               the text right before the space in front of the marked word; `marked`
                               is the canonical tokenization of that text, `sites` the character.
  alts_test.jsonl.gz           per test sequence and position, the non-canonical starts (e26_lib).
  meta.json, READY             ids of bos / question / answers, counts, sources; READY = verified.

The visible character is the dagger: it is one token (84362) and no other token of the vocabulary
contains it, so it can never merge with a neighbour, and it does not occur in the (ASCII) passages.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import e26_lib as L

RAW = ROOT / "data" / "e26_raw"  # downloaded rows only, no code
HF_DATASET, HF_CONFIG, HF_SPLIT = "wikimedia/wikipedia", "20231101.en", "train"
HF_ROWS = 12000  # rows 0 .. HF_ROWS-1 of the split, in the dataset's own order


def fetch() -> None:
    """Rows 0..HF_ROWS-1 of English Wikipedia (dump of 1 Nov 2023) from the Hub's public rows API,
    100 rows per request, anonymous (no token, a generic client name). Saved as they come; a rerun
    continues after the rows already on disk."""
    import urllib.request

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
    n = len(L.read_jsonl(out)) if out.exists() else 0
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
    meta = {"dataset": HF_DATASET, "config": HF_CONFIG, "split": HF_SPLIT, "rows": [0, HF_ROWS], "n": n,
            "dataset_sha": info.get("sha"), "dataset_last_modified": info.get("lastModified"),
            "api": "https://datasets-server.huggingface.co/rows", "fetched": time.strftime("%Y-%m-%d %H:%M:%S"),
            "license": "CC BY-SA 3.0 / GFDL (Wikipedia text)"}  # fmt: skip
    (RAW / "wiki_hf.meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


# ----------------------------------------------------------------------------- passages

CAP, SEED, MIN_SITES, MIN_PARA = 4, 26, 3, 500  # CAP: lowest cap per document that is tried
BAD = set("{}[]|<>=_\\^~#*@`")  # markup, code or formula residue: not plain prose


def documents() -> list[dict]:
    """Every source document in a fixed order: the repository's Wikipedia text (E17's `new` and
    `old` pages), then the fetched rows, without pages whose title is already there."""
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
    for r in L.read_jsonl(RAW / "wiki_hf.jsonl.gz"):
        if r["title"] not in seen:
            seen.add(r["title"])
            out.append(
                {"doc": f"hf-{r['id']}", "source": "hf_wikipedia_20231101.en", "text": r["text"]}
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
    """Non-overlapping passages of one paragraph: each starts at a sentence start (spaCy, the same
    pipeline the rules use; a capital letter right after ". ", "! " or "? ", or the paragraph
    start), is exactly N_TOK canonical tokens of plain prose, ends where the next token starts with
    a space (no word is cut), is unchanged by decode -> encode, and stays canonical when the
    question follows."""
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


def mark_rows(text: str) -> dict | None:
    """{file prefix: {canon, marked, sites, after}} for the three candidates and their visible
    references, or None if the passage is not used: a rule has fewer than MIN_SITES places, a place
    does not start with a space (the visible character goes after a word and before a space), the
    first piece of a split word is also the canonical token there (the place would not show at the
    position of the mark), or the visible character would not stay a token of its own."""
    from splittok import retok, wm

    tok, v = L.tok(), L.vocab()
    canon, vis = L.enc(text), v.id_of[L.VIS.encode()]
    at = {off: i for i, off in enumerate(retok._bounds(v, canon))}
    out = {}
    for m in L.MARKS:
        ss = wm.sites(tok, text, m)
        if len(ss) < MIN_SITES or any(
            s["text"][0] != " " or s["pieces"][0] == canon[at[s["start"]]] for s in ss
        ):
            return None
        marked = wm.encode(tok, text, m)
        assert all(s["j"] - s["i"] == 2 and marked[s["i"] : s["j"]] == s["pieces"] for s in ss)
        out[m] = {
            "canon": canon,
            "marked": marked,
            "sites": [s["i"] for s in ss],
            "after": [s["i"] + 1 for s in ss],
        }
        starts, vm, vs = {at[s["start"]] for s in ss}, [], []
        for i, t in enumerate(canon):
            if i in starts:
                vs.append(len(vm))
                vm.append(vis)
            vm.append(t)
        if L.enc(L.dec(vm)) != vm:
            return None
        out["v_" + m] = {"canon": canon, "marked": vm, "sites": vs, "after": [x + 1 for x in vs]}
    return out


def _doc_passages(d: dict) -> list[dict]:
    out = []
    for p in paragraphs(d["text"]):
        for text in windows(p):
            rows = mark_rows(text)
            if rows:
                out.append({"text": text, "rows": rows})
    return out


def build() -> None:
    import multiprocessing as mp
    import random

    t0 = time.time()
    docs = documents()
    with mp.Pool(4) as pool:
        per_doc = pool.map(_doc_passages, docs, chunksize=16)
    print(f"{len(docs)} documents parsed in {time.time() - t0:.0f}s", flush=True)
    rng, seen, uniq = random.Random(SEED), set(), []
    for ps in per_doc:  # a passage text is used once
        uniq.append([p for p in ps if not (p["text"] in seen or seen.add(p["text"]))])
    total = sum(L.SPLITS.values())
    supply = {c: sum(min(c, len(ps)) for ps in uniq) for c in range(1, 65)}
    cap = next(
        c for c in range(CAP, 65) if supply[c] >= total
    )  # the smallest cap that gives enough passages
    print("documents with a passage:", sum(bool(ps) for ps in uniq), "; eligible passages:", sum(map(len, uniq)),
          "; supply by cap per document:", {c: supply[c] for c in (1, 2, 3, 4, 5, 6, 8, 12, 16)}, "; cap used:", cap, flush=True)  # fmt: skip
    pool_rows = []
    for d, ps in zip(docs, uniq, strict=True):
        keep = sorted(rng.sample(range(len(ps)), min(cap, len(ps))))
        if keep:
            pool_rows.append((d, [(k, ps[k]) for k in keep], len(ps)))
    rng.shuffle(pool_rows)
    need, out, it = dict(L.SPLITS), [], iter(pool_rows)
    for split in (
        "test",
        "val",
        "gen",
        "train",
    ):  # whole documents; the last one of a split may be cut short
        while need[split]:
            d, ps, _ = next(it)
            for k, p in ps[: need[split]]:
                out.append(
                    {
                        "pid": f"{d['doc']}-{k}",
                        "split": split,
                        "doc": d["doc"],
                        "source": d["source"],
                        **p,
                    }
                )
            need[split] -= min(need[split], len(ps))
    order = {s: i for i, s in enumerate(L.SPLITS)}
    out.sort(key=lambda r: order[r["split"]])  # stable: train, val, test, gen
    L.DATA.mkdir(parents=True, exist_ok=True)
    (L.DATA / "READY").unlink(missing_ok=True)
    L.write_jsonl(
        L.DATA / "passages.jsonl",
        [{k: r[k] for k in ("pid", "split", "text", "doc", "source")} for r in out],
    )
    for split in L.SPLITS:
        rs = [r for r in out if r["split"] == split]
        for m in (*L.MARKS, *("v_" + m for m in L.MARKS)):
            L.write_jsonl(
                L.DATA / f"{m}_{split}.jsonl.gz", [{"pid": r["pid"], **r["rows"][m]} for r in rs]
            )
        if split == "test":  # the only split on which predictions are scored
            names = ("canon", *L.MARKS, *("v_" + m for m in L.MARKS))
            L.write_jsonl(L.DATA / "alts_test.jsonl.gz", [
                {"pid": r["pid"], **{n: L.alt_starts(r["rows"][L.MARKS[0]]["canon"] if n == "canon" else r["rows"][n]["marked"]) for n in names}}
                for r in rs])  # fmt: skip
    src = {}
    for d, ps, n_all in pool_rows:
        s = src.setdefault(d["source"], {"documents_with_a_passage": 0, "eligible_passages": 0})
        s["documents_with_a_passage"] += 1
        s["eligible_passages"] += n_all
    for r in out:
        s = src[r["source"]]
        s.setdefault("passages", {k: 0 for k in L.SPLITS})[r["split"]] += 1
        s.setdefault("docs_used", set()).add(r["doc"])
    for s in src.values():
        s["documents_used"] = len(s.pop("docs_used", ()))
    v, q = L.vocab(), L.enc(L.QUESTION)
    hf = json.loads((RAW / "wiki_hf.meta.json").read_text())
    meta = {
        "tokenizer_repo": L.TOK_REPO, "tokenizer_revision": L.TOK_REV,
        "tokenizer_note": "one tokenizer for all 31 checkpoints: the two tokenizer.json files in results/e26_icft_olmo/checkpoints.json (blobs 5fe17212, 8fb6a1b5) have identical vocabulary, merges, added tokens, normalizer, pre-tokenizer and decoder; they differ only in how the merges are written",
        "bos_id": L.BOS, "question": L.QUESTION, "question_ids": q,
        "yes": " Yes", "no": " No", "yes_id": L.enc(" Yes")[0], "no_id": L.enc(" No")[0],
        "n_tokens_canonical": L.N_TOK, "counts": {k: sum(r["split"] == k for r in out) for k in L.SPLITS},
        "marks": list(L.MARKS), "visible_marks": ["v_" + m for m in L.MARKS],
        "visible_char": L.VIS, "visible_id": v.id_of[L.VIS.encode()], "space_id": v.id_of[b" "],
        "positions": "sites and after index the id lists as stored, WITHOUT bos (0-based); a reading example is [bos] + (marked | canon) + question_ids, a writing example is [bos] + marked",
        "files": "passages.jsonl {pid, split, text, doc, source}; <mark>_<split>.jsonl.gz and v_<mark>_<split>.jsonl.gz {pid, canon, marked, sites, after}, same order as passages.jsonl within a split; alts_test.jsonl.gz {pid, canon, <mark>..., v_<mark>...}: per position the other ordinary tokens that fit the coming text (non-canonical starts)",
        "selection": {"seed": SEED, "cap_per_document": cap, "cap_rule": f"smallest cap from {CAP} up that gives {total} passages", "min_sites_per_rule": MIN_SITES, "min_paragraph_chars": MIN_PARA,
                      "rule": "see windows() and mark_rows() in experiments/e26_data.py; nothing depends on a model"},
        "sources": src, "added_corpus": hf,
        "sites_per_passage": {m: {k: _stat([len(r["rows"][m]["sites"]) for r in out if r["split"] == k]) for k in L.SPLITS} for m in L.MARKS},
        "marked_len": {m: _stat([len(r["rows"][m]["marked"]) for r in out]) for m in (*L.MARKS, *("v_" + m for m in L.MARKS))},
        "spacy": _spacy_version(), "built": time.strftime("%Y-%m-%d %H:%M:%S"),
    }  # fmt: skip
    (L.DATA / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(
        json.dumps(
            {k: meta[k] for k in ("counts", "sources", "sites_per_passage", "marked_len")}, indent=1
        )
    )
    verify()


def _stat(xs) -> dict:
    return {"mean": round(sum(xs) / len(xs), 3), "min": min(xs), "max": max(xs)}


def _spacy_version() -> dict:
    import spacy

    return {
        "spacy": spacy.__version__,
        "en_core_web_sm": spacy.load("en_core_web_sm").meta["version"],
    }


def verify() -> None:
    """Re-read every file from disk and check it; writes data/e26/READY only if all checks pass."""
    from splittok import wm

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
    P = L.read_jsonl(L.DATA / "passages.jsonl")
    assert {k: sum(r["split"] == k for r in P) for k in L.SPLITS} == L.SPLITS == meta["counts"]
    assert len({r["pid"] for r in P}) == len(P) == len({r["text"] for r in P})
    by_doc = {}
    for r in P:
        by_doc.setdefault(r["doc"], set()).add(r["split"])
        assert r["pid"].rsplit("-", 1)[0] == r["doc"]
    assert all(len(s) == 1 for s in by_doc.values()), "a document is in two splits"
    n = {m: 0 for m in L.MARKS}
    for split in L.SPLITS:
        ps = [r for r in P if r["split"] == split]
        for m in L.MARKS:
            R, V = (
                L.read_jsonl(L.DATA / f"{m}_{split}.jsonl.gz"),
                L.read_jsonl(L.DATA / f"v_{m}_{split}.jsonl.gz"),
            )
            assert [r["pid"] for r in R] == [r["pid"] for r in V] == [p["pid"] for p in ps]
            for p, r, w in zip(ps, R, V, strict=True):
                text, canon, marked = p["text"], r["canon"], r["marked"]
                assert (
                    text.isascii()
                    and "\n" not in text
                    and canon == w["canon"] == L.enc(text)
                    and len(canon) == L.N_TOK
                )
                assert (
                    L.dec(canon) == text == L.dec(marked) and L.enc(text + L.QUESTION) == canon + q
                )
                assert marked == wm.encode(tok, text, m) and marked != canon
                c = wm.check(tok, marked, m)
                assert (
                    c["all"]
                    and c["exact"]
                    and c["n_ok"] == c["n_sites"] == len(r["sites"]) >= MIN_SITES
                    and c["n_off"] == 0
                )
                assert not wm.check(tok, canon, m)["any"] and r["after"] == [
                    i + 1 for i in r["sites"]
                ]
                assert r["sites"] == sorted(set(r["sites"])) and not set(r["sites"]) & set(
                    r["after"]
                )
                # the mark's own token starts where a canonical token starts and is not that token
                off_m, at_c = L.offsets(marked), {o: t for o, t in zip(L.offsets(canon), canon)}
                assert all(
                    off_m[i] in at_c and marked[i] != at_c[off_m[i]] and text[off_m[i]] == " "
                    for i in r["sites"]
                )
                if (
                    m != "third"
                ):  # the lone space, then the rest of the canonical token: nothing else changes
                    assert all(marked[i] == sp for i in r["sites"]) and len(marked) == len(
                        canon
                    ) + len(r["sites"])
                    assert [t for i, t in enumerate(marked) if i not in set(r["sites"]) | set(r["after"])] == [
                        t for o, t in zip(L.offsets(canon), canon) if o not in {off_m[i] for i in r["sites"]}]  # fmt: skip
                # visible reference: the same places, the character before the space, ordinary tokens
                vm, vs = w["marked"], w["sites"]
                assert (
                    len(vs) == len(r["sites"])
                    and all(vm[i] == vis for i in vs)
                    and vm.count(vis) == len(vs)
                )
                assert [t for i, t in enumerate(vm) if i not in set(vs)] == canon and L.enc(
                    L.dec(vm)
                ) == vm
                assert L.dec(vm).replace(L.VIS, "") == text and w["after"] == [i + 1 for i in vs]
                assert all(v.bytes_of[vm[i + 1]][:1] == b" " for i in vs) and all(
                    i and v.bytes_of[vm[i - 1]][-1:] != b" " for i in vs
                )
                assert L.enc(L.dec(vm) + L.QUESTION) == vm + q
                # the visible character sits at the byte where the mark's own token starts
                off_v = L.offsets(vm)
                assert [off_m[i] for i in r["sites"]] == [
                    off_v[i] - 3 * k for k, i in enumerate(vs)
                ]
                n[m] += len(r["sites"])
    A = L.read_jsonl(L.DATA / "alts_test.jsonl.gz")
    T = {
        m: L.read_jsonl(L.DATA / f"{m}_test.jsonl.gz")
        for m in (*L.MARKS, *("v_" + m for m in L.MARKS))
    }
    for k, a in enumerate(A):
        assert (
            a["canon"] == L.alt_starts(T["third"][k]["canon"]) and a["pid"] == T["third"][k]["pid"]
        )
        assert all(a[m] == L.alt_starts(T[m][k]["marked"]) for m in T)
    (L.DATA / "READY").write_text("")
    print("verified:", len(P), "passages;", "places", n, "; READY written", flush=True)


if __name__ == "__main__":
    {"fetch": fetch, "build": build, "verify": verify}[sys.argv[1]]()
