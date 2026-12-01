"""E21 prompt sets: the fixed prompts every checkpoint of every chain is sampled on.

    uv run experiments/e21_prompts.py            # data/e21_prompts.jsonl, data/e21_prompts.meta.json
    uv run experiments/e21_prompts.py --wiki     # also go on downloading Wikipedia pages (slow)
    uv run experiments/e21_prompts.py --refetch  # ignore the cache and download everything again

Without a flag the Wikipedia texts come from the cache alone (nothing is asked of Wikipedia), so
the wiki part can be PARTIAL: Wikipedia allows a client with a generic User-Agent 10 requests a
minute, and the download was stopped before every language was done. The counts per language and
the PARTIAL marks are in data/e21_prompts.meta.json and in the summary this script prints.

One JSON object per line: {pid, set, family, lang, source, user | text}. Four sets:

  e0    936  `splittok.tasks.build_prompts()` in its order (chat; also keeps `item`, `length`).
  rl    240  the kind of prompt RL with verifiable rewards trains on, from public held-out test
             sets (chat): 60 GSM8K test, 60 MATH-500, 30 HumanEval + 30 MBPP (sanitized, test),
             60 IFEval.
  long   60  prompts that force answers of 1,500+ words (chat): 20 stories, 20 explanations,
             20 reports (the 12 topics of `tasks.STORIES / EXPLAIN / LISTS` plus 8 new ones each).
  raw   400  document texts for plain continuation, all written after December 2024:
             wiki   100 en + 25 each of zh ja ko ru ar hi de es: Wikipedia articles CREATED in the
                    recent-changes window (about the last 30 days). Candidates are the new pages
                    of at least WIKI_BYTES[0] bytes at creation, in seeded random order; a page
                    is kept if it is still an article, its plain-text extract has MIN_WIKI+
                    characters and the kept text is prose (at most 30% of its non-empty lines
                    shorter than 40 characters; this drops lists, tables and formula debris).
                    text = the first MAX_CHARS characters, cut back to the last whitespace or
                    sentence end, without section headings left empty at the end. If a wiki runs out of candidates the byte threshold is lowered
                    step by step, and if that is not enough a looser prose test is used (both
                    reported in the summary).
             arxiv  50 of the most recent arXiv math abstracts that contain LaTeX and are 1,200+
                    characters long with the title; text = title, blank line, abstract.
             code   50 chunks of this repository's own, unpublished Python source (at most 2 per
                    file, each starting at a top-level `def` / `class` or at the top of the file).

Everything random uses `random.Random(21)`, a fresh one per sampling step, so no step depends on
another. Downloads are cached in data/e21_prompts_raw/ and a rerun rebuilds the identical file from
the cache alone; the selected code chunks are cached there as well, so later edits of the source
files do not change the prompt set. Only public, unauthenticated endpoints are used, with a generic
User-Agent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from splittok import tasks

RAW = ROOT / "data" / "e21_prompts_raw"
OUT = ROOT / "data" / "e21_prompts.jsonl"
SEED = 21
UA = {"User-Agent": "research-script/1.0"}
MAX_CHARS, MIN_WIKI, MIN_ARXIV, MIN_CODE = 6000, 2500, 1200, 2500
N_SET = {"e0": 936, "rl": 240, "long": 60, "raw": 400}

# ---------------------------------------------------------------------------------- network


# Seconds between requests to one host (default 0.2). Wikimedia allows a client that does not
# identify itself with contact details 10 requests a minute over all its wikis together.
GAP = {"wikipedia.org": 6.5, "export.arxiv.org": 3.0}
_next: dict[str, float] = {}


def get(url: str, tries: int = 8) -> bytes:
    """GET with a per-host rate limit (all Wikipedias count as one host) and backoff on 429/5xx."""
    host = urllib.parse.urlsplit(url).netloc
    host = "wikipedia.org" if host.endswith(".wikipedia.org") else host
    for k in range(tries):
        time.sleep(max(0.0, _next.get(host, 0.0) - time.monotonic()))
        _next[host] = time.monotonic() + GAP.get(host, 0.2)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            code = getattr(e, "code", None)  # set on an HTTP error status
            if (code is not None and code != 429 and code < 500) or k == tries - 1:
                raise
            wait = (e.headers.get("Retry-After") or "") if code else ""
            pause = min(300, int(wait) + 1) if wait.isdigit() else 5 * 2**k
            log(f"  {host}: {e!r}; next try in {pause}s")
            _next[host] = time.monotonic() + pause
    raise RuntimeError(url)


def dump(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def cached(name: str, fetch, refetch: bool):
    path = RAW / name
    if path.exists() and not refetch:
        return json.loads(path.read_text(encoding="utf-8"))
    obj = fetch()
    dump(path, obj)
    return obj


def log(*a) -> None:
    print(*a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------- e0, long


def e0_lang(fam: str) -> str:
    if fam.startswith("cjk_") or fam == "repeat_cjk":
        return "cjk"
    if fam in ("mixed_script", "unicode", "emoji"):
        return "mixed"
    return "code" if fam in ("code_python", "code_other", "repeat_code") else "en"


def e0_set() -> list[dict]:
    return [
        {
            "pid": f"e0-{i:04d}",
            "set": "e0",
            "family": p["family"],
            "lang": e0_lang(p["family"]),
            "source": f"splittok/tasks.py build_prompts()[{i}]",
            "user": p["prompt"],
            "item": p["item"],
            "length": p["length"],
        }
        for i, p in enumerate(tasks.build_prompts())
    ]


MORE_STORIES = [
    "a clockmaker asked to repair a clock that runs backwards",
    "a ferry captain on her final crossing",
    "twin sisters who swap places for a week",
    "a librarian who finds a book that is still being written",
    "a mountain village waiting for the first snow",
    "a retired magician asked to perform one last trick",
    "a letter delivered forty years late",
    "a night-shift nurse and the stray cat she feeds",
]
MORE_EXPLAIN = [
    "how the tides work",
    "how a transistor works",
    "how the human heart pumps blood",
    "why earthquakes happen",
    "how satellite navigation finds your position",
    "how antibiotics work and why resistance develops",
    "what a black hole is",
    "how proportional representation turns votes into seats",
]
MORE_LISTS = [
    "30 different trees",
    "30 kitchen tools",
    "25 planets, moons and other bodies of the solar system",
    "30 common birds",
    "25 important inventions with their inventors",
    "30 kinds of weather and other natural phenomena",
    "30 board games and card games",
    "25 famous mountains with their countries",
]
LONG = {  # family -> (template, name of the 12-topic list in tasks.py, the 8 new topics)
    "long_story": (
        "Write a detailed short story of at least 1,500 words about {}.",
        "STORIES",
        MORE_STORIES,
    ),
    "long_explain": (
        "Write a thorough explanation of at least 1,500 words of {}, with examples.",
        "EXPLAIN",
        MORE_EXPLAIN,
    ),
    "long_report": (
        "Write a detailed report of at least 1,500 words that covers {}, with a paragraph on each.",
        "LISTS",
        MORE_LISTS,
    ),
}


def long_set() -> list[dict]:
    out = []
    for fam, (tmpl, name, more) in LONG.items():
        old = [(f"splittok/tasks.py {name}[{i}]", t) for i, t in enumerate(getattr(tasks, name))]
        new = [(f"experiments/e21_prompts.py MORE_{name}[{i}]", t) for i, t in enumerate(more)]
        assert len(old) == 12 and len(new) == 8, fam
        for src, topic in old + new:
            out.append({"pid": f"long-{len(out):02d}", "set": "long", "family": fam, "lang": "en", "source": src, "user": tmpl.format(topic)})  # fmt: skip
    return out


# ---------------------------------------------------------------------------------- rl

HF = {  # key -> (dataset, config, split)
    "gsm8k": ("openai/gsm8k", "main", "test"),
    "math": ("HuggingFaceH4/MATH-500", "default", "test"),
    "humaneval": ("openai/openai_humaneval", "openai_humaneval", "test"),
    "mbpp": ("google-research-datasets/mbpp", "sanitized", "test"),
    "ifeval": ("google/IFEval", "default", "train"),  # its only split
}
MATH_FALLBACK = "EleutherAI/hendrycks_math"  # the full test set, one config per subject
MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]  # fmt: skip


def fetch_hf(dataset: str, config: str, split: str) -> dict:
    """Every row of one split through the datasets-server API (100 rows per request)."""
    rows, total = [], None
    while total is None or len(rows) < total:
        q = {"dataset": dataset, "config": config, "split": split, "offset": len(rows), "length": 100}  # fmt: skip
        page = json.loads(get("https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(q)))  # fmt: skip
        total = page["num_rows_total"]
        assert [r["row_idx"] for r in page["rows"]] == list(range(len(rows), len(rows) + len(page["rows"])))  # fmt: skip
        assert page["rows"], (dataset, len(rows), total)
        rows += [r["row"] for r in page["rows"]]
    return {"dataset": dataset, "config": config, "split": split, "rows": rows}


def fetch_math() -> dict:
    try:
        return fetch_hf(*HF["math"])
    except (urllib.error.URLError, AssertionError, KeyError, ValueError) as e:
        log(f"MATH-500 unavailable ({e!r}); falling back to {MATH_FALLBACK}")
        parts = [fetch_hf(MATH_FALLBACK, c, "test") for c in MATH_SUBJECTS]
        rows = [{**r, "config": p["config"]} for p in parts for r in p["rows"]]
        return {"dataset": MATH_FALLBACK, "config": "all", "split": "test", "rows": rows}


def rl_set(refetch: bool, notes: list[str]) -> list[dict]:
    hf = {k: cached(f"hf_{k}.json", fetch_math if k == "math" else lambda k=k: fetch_hf(*HF[k]), refetch) for k in HF}  # fmt: skip
    if hf["math"]["dataset"] != HF["math"][0]:
        notes.append(f"rl/math: fell back to {hf['math']['dataset']} (MATH-500 unavailable)")

    def pick(key: str, n: int) -> list[tuple[str, dict]]:
        d = hf[key]
        idx = sorted(random.Random(SEED).sample(range(len(d["rows"])), n))
        return [(f"{d['dataset']} {d['config']}/{d['split']} row {i}", d["rows"][i]) for i in idx]

    humaneval = "Complete the following Python function.\n\n```python\n{}```"
    mbpp = "{}\nYour code should pass this test:\n{}"
    fams = {
        "gsm8k": [(s, r["question"]) for s, r in pick("gsm8k", 60)],
        "math": [(s, r["problem"]) for s, r in pick("math", 60)],
        "code": [(s, humaneval.format(r["prompt"])) for s, r in pick("humaneval", 30)]
        + [(s, mbpp.format(r["prompt"], r["test_list"][0])) for s, r in pick("mbpp", 30)],
        "ifeval": [(s, r["prompt"]) for s, r in pick("ifeval", 60)],
    }
    out = []
    for fam, items in fams.items():
        lang = "code" if fam == "code" else "en"
        for i, (src, user) in enumerate(items):
            out.append({"pid": f"rl-{fam}-{i:03d}", "set": "rl", "family": fam, "lang": lang, "source": src, "user": user})  # fmt: skip
    return out


# ---------------------------------------------------------------------------------- raw: wiki

WIKI = {"en": 100, "zh": 25, "ja": 25, "ko": 25, "ru": 25, "ar": 25, "hi": 25, "de": 25, "es": 25}
WIKI_BYTES = [8000, 6000, 5000, 4000, 3000, 2500]  # size at creation; lowered only when needed
SENT_END = ".!?。！？｡．।॥؟۔…"
LINE_BREAKS = dict.fromkeys(map(ord, "\r\x85\u2028\u2029"), "\n")  # so a text never breaks a jsonl


def wiki_api(lang: str, **params) -> dict:
    q = urllib.parse.urlencode({"action": "query", "format": "json", **params})
    return json.loads(get(f"https://{lang}.wikipedia.org/w/api.php?{q}"))


def fetch_new_pages(lang: str) -> list[dict]:
    """Every article creation still in the recent-changes table (no page under MIN_WIKI bytes)."""
    rows, cont = {}, {}
    while cont is not None:
        j = wiki_api(lang, list="recentchanges", rctype="new", rcnamespace=0, rcshow="!redirect", rclimit=500, rcprop="title|ids|sizes|timestamp", **cont)  # fmt: skip
        for r in j["query"]["recentchanges"]:
            if r.get("newlen", 0) >= MIN_WIKI and r.get("pageid"):
                rows[r["pageid"]] = {k: r[k] for k in ("pageid", "title", "newlen", "timestamp")}
        cont = j.get("continue")
    return list(rows.values())


def fetch_extract(lang: str, pageid: int) -> dict | None:
    """Current plain text of one page (None if it has been deleted)."""
    j = wiki_api(lang, prop="extracts", explaintext=1, exsectionformat="plain", pageids=pageid)
    page = j.get("query", {}).get("pages", {}).get(str(pageid), {})
    if "missing" in page or "title" not in page:
        return None
    return {"title": page["title"], "ns": page.get("ns"), "extract": page.get("extract", "")}


def fetch_wikitext(lang: str, pageids: list[int]) -> dict[str, str | None]:
    """Current wikitext of up to 50 pages in one request (None: no longer an article)."""
    out: dict[str, str | None] = dict.fromkeys(map(str, pageids))
    cont = {}
    while cont is not None:  # a reply that would get too big is continued
        j = wiki_api(lang, prop="revisions", rvprop="content", rvslots="main", pageids="|".join(out), **cont)  # fmt: skip
        for key, page in j.get("query", {}).get("pages", {}).items():
            for rev in page.get("revisions", []) if page.get("ns") == 0 else []:
                out[key] = rev["slots"]["main"].get("*")
        cont = j.get("continue")
    return out


def wikitext_plain(src: str) -> str:
    """Rough plain text of a wikitext: references, templates, tables, files and markup removed."""
    s = re.sub(r"(?is)<!--.*?-->|<ref[^>]*/>|<ref.*?</ref>|<(gallery|math|timeline)\b.*?</\1>", "", src)  # fmt: skip
    for _ in range(8):  # templates and tables, innermost first
        s = re.sub(r"\{\{[^{}]*\}\}|\{\|[^{}]*\|\}", "", s)
    for _ in range(2):  # twice: a file caption may hold links
        s = re.sub(r"\[\[[^\[\]|:]*:[^\[\]]*\]\]", "", s)  # files, categories, interwiki links
        s = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]", r"\1", s)  # [[target|label]] -> label
    s = re.sub(r"\[https?://\S+\s*([^\]]*)\]", r"\1", s)
    s = re.sub(r"<[^>]+>|'{2,}|__[A-Z]+__", "", s)
    return re.sub(r"(?m)^(=+)\s*(.*?)\s*\1\s*$|^[*#:;]+\s*", r"\2", s)


def cut(text: str, n: int = MAX_CHARS) -> str:
    """The first n characters, cut back to the last whitespace or sentence end."""
    if len(text) <= n or text[n].isspace():
        return text[:n].rstrip()
    k = max((i for i in range(n) if text[i].isspace() or text[i] in SENT_END), default=None)
    if k is None:  # one unbroken run: at least do not split a base character from its marks
        k = n - 1
        while k > 0 and unicodedata.category(text[k + 1]).startswith("M"):
            k -= 1
    return text[: k + 1].rstrip()


GONE = "deleted or moved out of the article namespace"
NOT_FETCHED = "not downloaded (run with --wiki)"
# headings at the very end with nothing under them ("References", "External links", or the one
# the cut fell on): in a plain extract a heading follows two blank lines
EMPTY_SECTIONS = re.compile(r"(?:\n{3,}[^\n]{1,39})+\Z")


def wiki_text(page: dict | None, fallback: bool = False) -> tuple[str | None, str]:
    """(text, 'ok') for a page that qualifies, else (None, reason).

    Prose test: at most 30% of the non-empty lines of the text are shorter than 40 characters.
    Section headings are lines of their own, so this also turns away prose with many sections;
    `fallback` is the looser test for a wiki that runs out of candidates: the short lines hold at
    most 10% of the characters (headings pass, lists do not).
    """
    if page is None or page["ns"] != 0:
        return None, GONE
    extract = page["extract"].translate(LINE_BREAKS).strip()
    if len(extract) < MIN_WIKI:
        return None, f"extract under {MIN_WIKI} characters"
    text = cut(extract)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    short = [ln for ln in lines if len(ln) < 40]
    if sum(map(len, short)) > 0.1 * len(text) if fallback else len(short) > 0.3 * len(lines):
        return None, "over 30% short lines"
    return EMPTY_SECTIONS.sub("", text), "ok"


def wiki_lang(lang: str, need: int, refetch: bool, online: bool) -> dict:
    """`need` qualifying new articles of one wiki, in seeded random order of the candidates.

    Full extracts come one page a request and requests are scarce (see GAP), so the wikitext of
    the candidates is fetched first, 50 pages a request, and a page whose roughly cleaned wikitext
    fails the tests of `wiki_text` is skipped without asking for its extract. Every page that is
    kept has passed the tests on its real extract.
    """
    if not online and not (RAW / f"wiki_{lang}_new_pages.json").exists():
        return {"lang": lang, "keep": [], "bytes": WIKI_BYTES[0], "why": {NOT_FETCHED: 1}, "window": ("?", "?"), "n_new": 0}  # fmt: skip
    new = cached(f"wiki_{lang}_new_pages.json", lambda: fetch_new_pages(lang), refetch)
    p_src, p_ext = RAW / f"wiki_{lang}_wikitext.json", RAW / f"wiki_{lang}_extracts.json"
    src, ext = (json.loads(p.read_text(encoding="utf-8")) if p.exists() and not refetch else {} for p in (p_src, p_ext))  # fmt: skip
    keep, why, lowest = {}, Counter(), WIKI_BYTES[0]

    def look(r: dict, fallback: bool) -> tuple[str | None, str]:
        key = str(r["pageid"])
        if lang == "en" and re.match(r"Lists? of |.*\(disambiguation\)$", r["title"]):
            return None, "list or disambiguation title"
        if key not in src:
            return None, NOT_FETCHED
        if src[key] is None:
            return None, GONE
        if not wiki_text({"ns": 0, "extract": wikitext_plain(src[key])}, fallback)[0]:
            return None, "wikitext does not look like prose (extract not fetched)"
        if key not in ext and online:
            ext[key] = fetch_extract(lang, r["pageid"])
            dump(p_ext, ext)
        return wiki_text(ext[key], fallback) if key in ext else (None, NOT_FETCHED)

    for fallback in (False, True):  # the second round only if every size band has been used up
        for lo, hi in zip(WIKI_BYTES, [float("inf")] + WIKI_BYTES):  # one size band at a time
            band = sorted((r for r in new if lo <= r["newlen"] < hi), key=lambda r: r["pageid"])
            random.Random(SEED).shuffle(band)
            for i in range(0, len(band), 50):
                if len(keep) == need:
                    break
                miss = [r["pageid"] for r in band[i : i + 50] if str(r["pageid"]) not in src]
                if miss and online:
                    src.update(fetch_wikitext(lang, miss))
                    dump(p_src, src)
                for r in band[i : i + 50]:
                    key = str(r["pageid"])
                    if len(keep) == need:
                        break
                    if key in keep:
                        continue
                    text, reason = look(r, fallback)
                    if reason != NOT_FETCHED:
                        lowest = min(lowest, lo)
                    if not fallback or text:  # (the second round sees every candidate again)
                        why["ok by the fallback prose test" if fallback else reason] += 1
                    if text:
                        title = urllib.parse.quote(ext[key]["title"].replace(" ", "_"), safe="/:(),")  # fmt: skip
                        keep[key] = {"text": text, "source": f"https://{lang}.wikipedia.org/wiki/{title} (pageid {key}, created {r['timestamp']})"}  # fmt: skip
                if online:
                    log(f"  wiki {lang}: {len(keep)}/{need} kept, {sum(why.values())} seen")
    days = sorted(r["timestamp"][:10] for r in new)
    return {"lang": lang, "keep": list(keep.values()), "bytes": lowest, "why": dict(why), "window": (days[0], days[-1]), "n_new": len(new)}  # fmt: skip


# ---------------------------------------------------------------------------------- raw: arxiv

ARXIV = "https://export.arxiv.org/api/query?search_query=cat:math.*&sortBy=submittedDate&sortOrder=descending&start={}&max_results=300"  # fmt: skip
ATOM = "{http://www.w3.org/2005/Atom}"


def arxiv_text(e: dict) -> str | None:
    title, abstract = " ".join(e["title"].split()), " ".join(e["summary"].split())
    text = f"{title}\n\n{abstract}".translate(LINE_BREAKS)
    has_latex = "$" in abstract or "\\" in abstract
    return text if has_latex and MIN_ARXIV <= len(text) <= MAX_CHARS else None


def fetch_arxiv(need: int) -> list[dict]:
    """Newest math submissions, 300 a request, until `need` of them qualify."""
    entries: dict[str, dict] = {}
    for start in range(0, 3000, 300):
        for _ in range(4):  # the API now and then answers with an empty page
            page = ET.fromstring(get(ARXIV.format(start))).findall(ATOM + "entry")
            if page:
                break
        for x in page:
            e = {k: x.findtext(ATOM + k) or "" for k in ("id", "published", "title", "summary")}
            e["id"] = e["id"].rsplit("/abs/", 1)[-1]
            e["categories"] = [c.get("term") for c in x.findall(ATOM + "category")]
            entries.setdefault(e["id"], e)
        log(f"  arxiv: {len(entries)} entries, {sum(arxiv_text(e) is not None for e in entries.values())} qualify")  # fmt: skip
        if not page or sum(arxiv_text(e) is not None for e in entries.values()) >= need:
            break
    return list(entries.values())


# ---------------------------------------------------------------------------------- raw: code

CODE_GLOBS = ["experiments/e1[0-9]_*.py", "experiments/e[0-9]_*.py", "splittok/*.py", "validation/*.py"]  # fmt: skip
# files not to quote: anything that looks like a key, or that names a home directory
SECRET = re.compile(r"API_KEY=|(?:sk-|hf_)[A-Za-z0-9]{20,}|/Users/[A-Za-z]")


def code_chunks(need: int) -> dict:
    """At most 2 non-overlapping chunks per file, then `need` of the pool."""
    files = sorted({p for g in CODE_GLOBS for p in ROOT.glob(g)})
    rng, pool, skipped = random.Random(SEED), [], []
    for p in files:
        rel, src = p.relative_to(ROOT).as_posix(), p.read_text(encoding="utf-8")
        if SECRET.search(src):
            skipped.append(rel)
            continue
        lines = src.splitlines(keepends=True)
        offs = [0]
        for ln in lines:
            offs.append(offs[-1] + len(ln))
        starts = [i for i, ln in enumerate(lines) if i == 0 or ln.startswith(("def ", "class "))]
        rng.shuffle(starts)
        taken: list[tuple[int, str]] = []
        for i in starts:
            body = src[offs[i] :]
            if len(body) > MAX_CHARS:  # whole lines only
                body = body[: body.rfind("\n", 0, MAX_CHARS + 1)]
            body = body.rstrip()
            a, b = offs[i], offs[i] + len(body)
            clash = any(a < offs[j] + len(t) and offs[j] < b for j, t in taken)
            if len(body) >= MIN_CODE and not clash:
                taken.append((i, body))
            if len(taken) == 2:
                break
        pool += [{"source": f"{rel}:{i + 1}", "text": t} for i, t in sorted(taken)]
    idx = sorted(rng.sample(range(len(pool)), need))
    return {"n_files": len(files), "n_pool": len(pool), "skipped": skipped, "chunks": [pool[i] for i in idx]}  # fmt: skip


# ---------------------------------------------------------------------------------- raw


def raw_set(refetch: bool, online: bool, notes: list[str]) -> list[dict]:
    out = []

    def add(lang: str, family: str, items: list[dict], width: int) -> None:
        out.extend({"pid": f"raw-{lang}-{i:0{width}d}", "set": "raw", "family": family, "lang": lang, "source": x["source"], "text": x["text"]} for i, x in enumerate(items))  # fmt: skip

    arxiv = cached("arxiv_math.json", lambda: fetch_arxiv(50), refetch)
    code = cached("code_chunks.json", lambda: code_chunks(50), refetch)

    for w in [wiki_lang(lang, need, refetch, online) for lang, need in WIKI.items()]:
        add(w["lang"], "wiki", w["keep"], 3)
        why = ", ".join(f"{n} {k}" for k, n in sorted(w["why"].items(), key=lambda kv: -kv[1]))
        short = "" if len(w["keep"]) == WIKI[w["lang"]] else f" PARTIAL: {len(w['keep'])}/{WIKI[w['lang']]}"  # fmt: skip
        low = "" if w["bytes"] == WIKI_BYTES[0] else f" THRESHOLD LOWERED from {WIKI_BYTES[0]}"
        if n := w["why"].get("ok by the fallback prose test"):
            low += f" and {n} TEXTS KEPT BY THE FALLBACK PROSE TEST (short lines hold at most 10% of the characters)"  # fmt: skip
        notes.append(f"wiki {w['lang']}: pages created {w['window'][0]} .. {w['window'][1]}, {w['n_new']} of {MIN_WIKI}+ bytes; creation-size threshold {w['bytes']} bytes{low}; candidates looked at: {why}{short}")  # fmt: skip

    ok = [(e, t) for e in arxiv if (t := arxiv_text(e))]
    idx = sorted(random.Random(SEED).sample(range(len(ok)), min(50, len(ok))))
    add("math", "arxiv", [{"source": f"arXiv:{ok[i][0]['id']} (published {ok[i][0]['published']})", "text": ok[i][1]} for i in idx], 2)  # fmt: skip
    days = sorted(e["published"][:10] for e in arxiv)
    notes.append(f"arxiv: {len(arxiv)} newest math entries (published {days[0]} .. {days[-1]}), {len(ok)} with LaTeX and {MIN_ARXIV}+ characters, 50 sampled")  # fmt: skip

    add("code", "code", code["chunks"], 2)
    notes.append(f"code: {code['n_files']} files, pool of {code['n_pool']} chunks, 50 sampled; files skipped by the secret / home-path guard: {', '.join(code['skipped']) or 'none'}")  # fmt: skip
    return out


# ---------------------------------------------------------------------------------- main


def table(head: tuple, rows: list[tuple]) -> None:
    width = [max(len(str(r[i])) for r in [head, *rows]) for i in range(len(head))]
    for r in [head, *rows]:
        print("  ".join(str(c).ljust(width[i]) for i, c in enumerate(r)).rstrip())
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build data/e21_prompts.jsonl")
    ap.add_argument("--wiki", action="store_true", help="go on downloading Wikipedia pages")
    ap.add_argument("--refetch", action="store_true", help="ignore the cache, download again")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []
    recs = e0_set() + rl_set(args.refetch, notes) + long_set()
    recs += raw_set(args.refetch, args.wiki or args.refetch, notes)

    assert len({r["pid"] for r in recs}) == len(recs), "duplicate pid"
    assert all(r["text" if r["set"] == "raw" else "user"].strip() for r in recs), "empty prompt"
    assert all(("text" in r) != ("user" in r) for r in recs)
    assert all(MIN_ARXIV <= len(r["text"]) <= MAX_CHARS for r in recs if r["set"] == "raw")
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs).encode("utf-8")
    assert len(data.decode("utf-8").splitlines()) == len(recs), "a text holds a line separator"
    OUT.write_bytes(data)

    n_set = Counter(r["set"] for r in recs)
    assert all(n_set[s] == N_SET[s] for s in ("e0", "rl", "long")), n_set
    table(("set", "n", "target"), [(s, n_set[s], N_SET[s]) for s in N_SET])
    n_e0 = Counter(r["family"] for r in recs if r["set"] == "e0")
    by_lang: dict[str, list[str]] = {}
    for r in recs:
        if r["set"] == "e0" and r["family"] not in by_lang.setdefault(r["lang"], []):
            by_lang[r["lang"]].append(r["family"])
    print(f"e0: {len(n_e0)} families x {set(n_e0.values())} prompts")
    table(("set", "lang", "n", "families"), [("e0", k, sum(n_e0[f] for f in v), " ".join(v)) for k, v in by_lang.items()])  # fmt: skip
    rest = Counter((r["set"], r["family"], r["lang"]) for r in recs if r["set"] != "e0")
    table(("set", "family", "lang", "n"), [(*k, n) for k, n in rest.items()])

    size = {lang: [len(r["text"]) for r in recs if r["set"] == "raw" and r["lang"] == lang] for lang in [*WIKI, "math", "code"]}  # fmt: skip
    target = {**WIKI, "math": 50, "code": 50}
    raw = {k: {"n": len(v), "target": target[k], "status": "complete" if len(v) == target[k] else "PARTIAL"} for k, v in size.items()}  # fmt: skip
    print("raw: texts per language and characters per text")
    table(("lang", "n", "target", "status", "min", "median", "max"), [(k, x["n"], x["target"], x["status"], *((min(size[k]), int(statistics.median(size[k])), max(size[k])) if size[k] else ("-",) * 3)) for k, x in raw.items()])  # fmt: skip
    for n in notes:
        print("- " + n)
    partial = [k for k, x in raw.items() if x["status"] == "PARTIAL"]
    status = f"PARTIAL: raw set has {n_set['raw']} of {N_SET['raw']} texts; Wikipedia languages short of target: {' '.join(partial)}" if partial else "complete"  # fmt: skip
    md5 = hashlib.md5(data).hexdigest()
    meta = {"file": OUT.relative_to(ROOT).as_posix(), "md5": md5, "n": len(recs), "status": status, "sets": {s: {"n": n_set[s], "target": N_SET[s]} for s in N_SET}, "raw": raw, "notes": notes}  # fmt: skip
    OUT.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print(f"\n{meta['file']}: {len(recs)} prompts, md5 {md5}\nstatus: {status}")


if __name__ == "__main__":
    main()
