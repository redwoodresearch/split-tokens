"""E17 corpora: plausibly held-out evaluation text (and older reference text of the same kinds).

    uv run experiments/e17_corpus.py arxiv new|old     # data/e17_raw_arxiv_<new|old>.jsonl
    uv run experiments/e17_corpus.py wiki  new|old     # data/e17_raw_wiki_<new|old>.jsonl
    uv run experiments/e17_corpus.py code  new|old     # data/e17_raw_code_<new|old>.jsonl
    uv run experiments/e17_corpus.py finalize          # data/e17_corpus.jsonl.gz + manifest

Three kinds of document, each in a NEW window (first published 2026-10-15 .. 2026-11-22, after
the release of both Qwen models: weights dated 2026-04-15 and 2026-08-13) and an OLD window of the
same kind that the models have very probably seen:

  arxiv  title + abstract + introduction of arXiv papers under CC BY / CC BY-SA / CC0. Date = the
         `published` field of the arXiv API (submission time of version 1), and the identifier
         must carry the same year and month (the `created` field of the OAI-PMH metadata is NOT
         used: for revised papers it holds the date of a later version). Licence from the OAI-PMH
         record; text from arXiv's own HTML rendering of version 1 (arxiv.org/html/<id>v1).
         OLD: version 1 submitted 2024-01-15 .. 2024-02-29.
  wiki   English Wikipedia articles created in the window (main namespace, not redirects, not
         lists); prose of the current revision, converted from wikitext (CC BY-SA 4.0). Date = the
         page's first revision: a recent-changes "new page" entry (2026-10-26 onwards), else a
         creation-log entry whose revision has no parent. OLD: created 2023-10-15 .. 2023-11-22.
  code   one source file per public GitHub repository CREATED in the window (GitHub `created_at`),
         not a fork, permissive licence, 30+ stars, whose OLDEST commit is also in the window;
         vendored / generated / minified / test files skipped. OLD: repositories created
         2021-10-15 .. 2021-11-22 with no push since 2024-06-01.

Every document is NFC-normalised and cut to its first MAX_BYTES bytes (at a character boundary);
documents shorter than MIN_BYTES are dropped. Only public pages are fetched; requests carry a
generic User-Agent and nothing about this project. Raw candidate files are caches: reruns resume.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
import subprocess
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA, RES = ROOT / "data", ROOT / "results" / "e17_bpb"
UA = {"User-Agent": "heldout-corpus-builder/0.1 (research script)"}
MAX_BYTES, MIN_BYTES = 4096, 3000
WINDOW = {
    ("arxiv", "new"): ("2026-10-15", "2026-11-22"),
    ("arxiv", "old"): ("2024-01-15", "2024-02-29"),
    ("wiki", "new"): ("2026-10-15", "2026-11-22"),
    ("wiki", "old"): ("2023-10-15", "2023-11-22"),
    ("code", "new"): ("2026-10-15", "2026-11-22"),
    ("code", "old"): ("2021-10-15", "2021-11-22"),
}
TARGET = {"new": 250, "old": 120}  # documents per corpus after filtering


def get(url: str, pause: float = 0.0, tries: int = 6) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                out = r.read()
            time.sleep(pause)
            return out
        except Exception as e:
            code = getattr(e, "code", None)
            if code in (403, 404, 410):
                raise
            if k == tries - 1:
                raise
            if code == 429:  # asked to slow down: honour Retry-After, else back off for minutes
                wait = getattr(e, "headers", None) and e.headers.get("Retry-After")
                time.sleep(min(600, int(wait)) if wait and wait.isdigit() else 60 * (k + 1))
            else:
                time.sleep(5 * (k + 1))
    raise RuntimeError


def days(lo: str, hi: str) -> list[str]:
    a, b = date.fromisoformat(lo), date.fromisoformat(hi)
    return [(a + timedelta(n)).isoformat() for n in range((b - a).days + 1)]


def append(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.open()] if path.exists() else []


def clip(text: str) -> str:
    """NFC text cut to at most MAX_BYTES bytes at a character boundary."""
    b = unicodedata.normalize("NFC", text).encode()[:MAX_BYTES]
    return b.decode("utf-8", errors="ignore")


# ----------------------------------------------------------------------------- arXiv

NS = {"o": "http://www.openarchives.org/OAI/2.0/", "a": "http://arxiv.org/OAI/arXiv/"}
OPEN = ("creativecommons.org/licenses/by/4.0", "creativecommons.org/licenses/by-sa/4.0", "creativecommons.org/publicdomain/zero/1.0")  # fmt: skip
PREFIX = {
    "new": ("2610", "2611"),
    "old": ("2401", "2402"),
}  # identifier = year, month of submission
ATOM = "{http://www.w3.org/2005/Atom}"
SETS = {"cs": 60, "math": 40, "physics": 70, "stat": 20, "eess": 20, "q-bio": 20, "econ": 10, "q-fin": 10}  # fmt: skip


class Intro(HTMLParser):
    """Abstract and Introduction of an arXiv (LaTeXML) HTML page as plain text. Maths is written as
    its LaTeX source between dollar signs; figures, tables, footnotes are skipped."""

    SKIP = frozenset({"figure", "table", "annotation", "annotation-xml", "math", "svg", "button", "nav"})  # fmt: skip

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.note = []  # span depth counters of open footnote spans
        self.sec_depth = 0  # depth of open <section> elements
        self.where = None  # "abstract" | "intro" | None
        self.where_depth = 0
        self.in_h = False
        self.h_text = ""
        self.buf: dict[str, list[str]] = {"abstract": [], "intro": []}
        self.done_intro = False
        self.span_depth = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class") or ""
        if tag == "span":
            self.span_depth += 1
            if "ltx_note" in cls.split() or "ltx_tag" in cls.split():
                self.note.append(self.span_depth)
        if tag == "math" and self.where and not self.skip and not self.note and not self.in_h:
            alt = (a.get("alttext") or "").strip()
            if alt:
                self.buf[self.where].append(f"${alt}$")
        if tag in self.SKIP:
            self.skip += 1
        if tag == "div" and "ltx_abstract" in cls.split() and self.where is None:
            self.where, self.where_depth = "abstract", -1
            self.div_depth = 0
        if tag == "div" and self.where == "abstract":
            self.div_depth += 1
        if tag == "section":
            self.sec_depth += 1
            if self.where == "abstract":
                self.where = None
        if tag in ("h2", "h3", "h4", "h6"):
            self.in_h, self.h_text, self.h_tag = True, "", tag
        if tag == "br" and self.where and not self.skip:
            self.buf[self.where].append(" ")

    def handle_endtag(self, tag):
        if tag == "span":
            if self.note and self.note[-1] == self.span_depth:
                self.note.pop()
            self.span_depth -= 1
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        if tag == "div" and self.where == "abstract":
            self.div_depth -= 1
            if self.div_depth == 0:
                self.where = None
        if tag in ("h2", "h3", "h4", "h6") and self.in_h:
            self.in_h = False
            t = " ".join(self.h_text.split())
            if tag == "h2" and self.where is None and not self.done_intro and self.sec_depth >= 1:
                if re.search(r"\bintroduction\b", t, re.IGNORECASE) and len(t) < 40:
                    self.where, self.where_depth = "intro", self.sec_depth
            elif self.where == "intro" and tag in ("h3", "h4"):
                self.buf["intro"].append("\n\n" + re.sub(r"^[\d.]+\s*", "", t) + "\n\n")
        if tag == "section":
            if self.where == "intro" and self.sec_depth == self.where_depth:
                self.where, self.done_intro = None, True
            self.sec_depth -= 1
        if tag == "p" and self.where:
            self.buf[self.where].append("\n\n")

    def handle_data(self, data):
        if self.in_h:
            if not self.note:
                self.h_text += data
            return
        if self.where and not self.skip and not self.note:
            self.buf[self.where].append(data)

    def text(self, key: str) -> str:
        paras = [" ".join(p.split()) for p in "".join(self.buf[key]).split("\n\n")]
        return "\n\n".join(p for p in paras if p)


def arxiv_published(ids: list[str]) -> dict[str, str]:
    """arXiv id -> submission time of version 1, from the arXiv API (`published`)."""
    out = {}
    for i in range(0, len(ids), 40):
        url = "https://export.arxiv.org/api/query?max_results=100&id_list=" + ",".join(ids[i : i + 40])  # fmt: skip
        root = ET.fromstring(get(url, pause=3.5))
        for e in root.iterfind(ATOM + "entry"):
            m = re.search(r"abs/([\d.]+)v\d+$", e.findtext(ATOM + "id", ""))
            if m:
                out[m.group(1)] = e.findtext(ATOM + "published", "")
    return out


def arxiv(which: str) -> None:
    lo, hi = WINDOW["arxiv", which]
    out = DATA / f"e17_raw_arxiv_{which}.jsonl"
    have = read(out)
    seen = {r["id"] for r in have}
    got = {s: sum(r["set"] == s and r.get("ok", False) for r in have) for s in SETS}
    scale = TARGET[which] / 250 * 1.25  # 25% spare for de-duplication and length filters
    rng = random.Random(0)
    # OAI datestamps are modification dates; a paper created in the window is listed on its
    # creation day (and again on later revisions), so harvesting window days finds them.
    ds = days(lo, hi)
    rng.shuffle(ds)
    for day in ds:
        for s, quota in SETS.items():
            need = round(quota * scale)
            if got[s] >= need:
                continue
            url = f"https://oaipmh.arxiv.org/oai?verb=ListRecords&metadataPrefix=arXiv&from={day}&until={day}&set={s}"
            try:
                root = ET.fromstring(get(url, pause=4))
            except Exception as e:  # noqa: BLE001
                print("oai failed", day, s, repr(e)[:100], flush=True)
                continue
            recs = []
            for rec in root.iterfind(".//o:record", NS):
                m = rec.find(".//a:arXiv", NS)
                if m is None:
                    continue
                f = {k: (m.findtext(f"a:{k}", "", NS) or "").strip() for k in ("id", "created", "license", "title", "abstract", "categories")}  # fmt: skip
                if f["id"][:4] in PREFIX[which] and any(x in f["license"] for x in OPEN):
                    recs.append(f)
            rng.shuffle(recs)
            recs = [f for f in recs if f["id"] not in seen][: 3 * (need - got[s]) + 5]
            try:
                pub = arxiv_published([f["id"] for f in recs])
            except Exception as e:  # noqa: BLE001
                print("api failed", day, s, repr(e)[:100], flush=True)
                continue
            for f in recs:
                f["oai_created"], f["created"] = f["created"], pub.get(f["id"], "")
            recs = [f for f in recs if lo <= f["created"][:10] <= hi]
            print(day, s, "open-licence papers with version 1 in window:", len(recs), flush=True)
            for f in recs:
                if got[s] >= need:
                    break
                if f["id"] in seen:
                    continue
                seen.add(f["id"])
                row = {**f, "set": s, "url": f"https://arxiv.org/abs/{f['id']}v1", "html_url": f"https://arxiv.org/html/{f['id']}v1", "ok": False}  # fmt: skip
                try:
                    p = Intro()
                    p.feed(get(row["html_url"], pause=1.5).decode("utf-8", "replace"))
                    row["intro"], row["abstract_html"] = p.text("intro"), p.text("abstract")
                    row["ok"] = len(row["intro"]) > 1500
                    row["why"] = "" if row["ok"] else "no or short introduction in HTML"
                except Exception as e:  # noqa: BLE001
                    row["why"] = f"html fetch failed: {repr(e)[:80]}"
                append(out, row)
                got[s] += row["ok"]
        print("progress", got, flush=True)
        if all(got[s] >= round(q * scale) for s, q in SETS.items()):
            break


def arxiv_doc(r: dict) -> str:
    title = " ".join(r["title"].split())
    abstract = " ".join(r["abstract"].split())
    return f"{title}\n\nAbstract\n\n{abstract}\n\n1 Introduction\n\n{r['intro']}"


# ----------------------------------------------------------------------------- Wikipedia

WAPI = "https://en.wikipedia.org/w/api.php?format=json&formatversion=2&"


def wapi(**kw) -> dict:
    return json.loads(get(WAPI + urllib.parse.urlencode(kw), pause=2.0))


END_SECTIONS = re.compile(r"^(References|See also|External links|Notes|Footnotes|Further reading|Bibliography|Sources|Citations|Works cited)$", re.MULTILINE)  # fmt: skip


def wikitext_to_text(wt: str) -> str:
    """Plain prose of an article's wikitext (mwparserfromhell): references, templates, tables,
    galleries, file and category links removed; headings kept as their own lines; cut at the
    first end-matter heading (References, See also, ...)."""
    import mwparserfromhell as mw

    wt = re.sub(r"<!--.*?-->", "", wt, flags=re.DOTALL)
    wt = re.sub(r"<ref[^>]*?/>", "", wt)
    wt = re.sub(r"<ref[^>]*?>.*?</ref>", "", wt, flags=re.DOTALL | re.IGNORECASE)
    code = mw.parse(wt)
    for n in code.filter_tags(recursive=True):
        if str(n.tag).lower() in ("table", "gallery", "imagemap", "timeline", "score", "syntaxhighlight", "references"):  # fmt: skip
            try:
                code.remove(n)
            except ValueError:
                pass
    for n in code.filter_wikilinks(recursive=True):
        if re.match(r"\s*(File|Image|Category|Media)\s*:", str(n.title), re.IGNORECASE):
            try:
                code.remove(n)
            except ValueError:
                pass
    text = code.strip_code(normalize=True, collapse=True)
    text = "\n".join(line.strip() for line in text.split("\n"))
    m = END_SECTIONS.search(text)
    text = text[: m.start()] if m else text
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def wiki(which: str) -> None:
    """Wikipedia throttles clients that do not identify an operator (HTTP 429 after a dozen or so
    requests a minute), so this uses as few requests as possible: one listing per day, then the
    wikitext of 20 pages per request, converted to plain text locally. `get` waits as long as the
    server asks. Run with `uv run --with mwparserfromhell`."""
    lo, hi = WINDOW["wiki", which]
    out = DATA / f"e17_raw_wiki_{which}.jsonl"
    have = read(out)
    seen = {r["pageid"] for r in have}
    n_ok = sum(r.get("ok", False) for r in have)
    need = round(TARGET[which] * 1.15)
    rng = random.Random(2)
    ds = days(lo, hi)
    rng.shuffle(ds)
    per_day = max(6, -(-need // len(ds)) + 6)
    rc_from = (date.today() - timedelta(28)).isoformat()  # recent-changes table: last 30 days
    for day in ds:
        if n_ok >= need:
            break
        hour = rng.randrange(1, 24)
        if day >= rc_from:
            # new-page entries (a page's FIRST revision, no redirects) with the size at creation
            ev = wapi(action="query", list="recentchanges", rctype="new", rcnamespace=0, rcshow="!redirect", rclimit=500,
                      rcprop="title|ids|sizes|timestamp", rcstart=f"{day}T{hour:02d}:00:00Z", rcend=f"{day}T00:00:00Z")["query"]["recentchanges"]  # fmt: skip
            cands = [{"pageid": e["pageid"], "created": e["timestamp"], "first_revision": e["timestamp"], "date_check": "recent-changes new-page entry"}
                     for e in ev if e.get("pageid") and e["pageid"] not in seen and e.get("newlen", 0) >= 9000 and not e["title"].startswith("List of")]  # fmt: skip
        else:
            # that day's creation log; keep entries whose logged revision has NO parent revision
            ev = wapi(action="query", list="logevents", letype="create", lenamespace=0, lelimit=500,
                      lestart=f"{day}T{hour:02d}:00:00Z", leend=f"{day}T00:00:00Z")["query"]["logevents"]  # fmt: skip
            ev = [e for e in ev if e.get("pageid") and e["pageid"] not in seen and e.get("revid") and not e["title"].startswith("List of")
                  and "redirect" not in (e.get("comment") or "").lower()]  # fmt: skip
            rng.shuffle(ev)
            by = {e["pageid"]: e for e in ev[:150]}
            cands = []
            ids = list(by)
            for i in range(0, len(ids), 50):
                q = wapi(action="query", prop="info|pageprops", pageids="|".join(map(str, ids[i : i + 50])), ppprop="disambiguation")  # fmt: skip
                for p in q["query"]["pages"]:
                    if p.get("missing") or p.get("redirect") or "disambiguation" in p.get("pageprops", {}):  # fmt: skip
                        continue
                    if p.get("ns") == 0 and p.get("length", 0) >= 9000:
                        cands.append({"pageid": p["pageid"], "created": by[p["pageid"]]["timestamp"], "revid": by[p["pageid"]]["revid"]})  # fmt: skip
            cands = cands[: per_day + 6]
            if cands:
                q = wapi(action="query", prop="revisions", rvprop="ids|timestamp", revids="|".join(str(c["revid"]) for c in cands))  # fmt: skip
                first = {
                    r["revid"]: r
                    for p in q["query"].get("pages", [])
                    for r in p.get("revisions", [])
                }
                for c in cands:
                    r = first.get(c["revid"])
                    c["first_revision"] = r["timestamp"] if r and r.get("parentid") == 0 else ""
                    c["date_check"] = "creation-log revision has no parent revision"
                cands = [c for c in cands if c["first_revision"]]
        rng.shuffle(cands)
        cands = cands[: per_day + 4]
        took = 0
        for i in range(0, len(cands), 20):
            chunk = {c["pageid"]: c for c in cands[i : i + 20]}
            kw = {"action": "query", "prop": "revisions|info", "rvprop": "content|ids|timestamp", "rvslots": "main", "pageids": "|".join(map(str, chunk))}  # fmt: skip
            pages, cont = {}, {}
            for _ in range(6):  # the API returns a large batch in several parts
                q = wapi(**kw, **cont)
                for pg in q["query"]["pages"]:
                    if pg.get("revisions"):
                        pages[pg["pageid"]] = pg
                cont = q.get("continue") or {}
                if not cont:
                    break
            for pid, c in chunk.items():
                seen.add(pid)
                pg = pages.get(pid)
                if not pg or pg.get("redirect"):
                    continue
                rev = pg["revisions"][0]
                text = wikitext_to_text(rev["slots"]["main"]["content"])
                row = {
                    "pageid": pid, "title": pg["title"], "created": c["created"], "first_revision": c["first_revision"], "date_check": c["date_check"],
                    "wikitext_bytes": pg.get("length"), "revision": rev["revid"], "revision_time": rev["timestamp"],
                    "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(pg["title"].replace(" ", "_")),
                    "permalink": f"https://en.wikipedia.org/w/index.php?oldid={rev['revid']}",
                    "text": text[: 4 * MAX_BYTES],
                }  # fmt: skip
                row["ok"] = len(text.encode()) >= MAX_BYTES and lo <= c["first_revision"][:10] <= hi and took < per_day  # fmt: skip
                append(out, row)
                n_ok += row["ok"]
                took += row["ok"]
        print(day, "entries", len(ev), "candidates", len(cands), "kept so far", n_ok, flush=True)


def wiki_doc(r: dict) -> str:
    return f"{r['title']}\n\n{r['text'].strip()}"


# ----------------------------------------------------------------------------- GitHub code

LANGS = {"Python": [".py"], "TypeScript": [".ts"], "JavaScript": [".js"], "Go": [".go"], "Rust": [".rs"],
         "C": [".c"], "C++": [".cpp", ".cc"], "Java": [".java"]}  # fmt: skip
LICENCES = ("mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "0bsd", "cc0-1.0")  # fmt: skip
BAD_PATH = re.compile(
    r"(^|/)(vendor|vendored|node_modules|third_party|thirdparty|3rdparty|dist|build|out|target|deps|external|extern|"
    r"generated|gen|migrations|fixtures|testdata|snapshots?|__pycache__|\.[^/]+|tests?|__tests__|spec|specs|examples?|"
    r"docs?|benchmarks?|assets|static|public|locales?|i18n|data|proto|stubs|typings)(/|$)|"
    r"(\.min\.|_pb2|\.pb\.|\.generated\.|\.gen\.|bundle|\.d\.ts$|_test\.|\.test\.|\.spec\.|(^|/)test_|conftest|"
    r"setup\.py$|__init__\.py$|\.config\.|(^|/)mod\.rs$|package-info\.java$)",
    re.IGNORECASE,
)
GENERATED = re.compile(r"generated by|do not edit|auto-?generated|automatically generated|@generated", re.IGNORECASE)  # fmt: skip


def gh(path: str, headers: bool = False):
    """One read-only GitHub REST call through the `gh` CLI (public data only)."""
    for k in range(4):
        r = subprocess.run(["gh", "api", *(["-i"] if headers else []), path], capture_output=True, text=True, check=False)  # fmt: skip
        if r.returncode == 0:
            time.sleep(0.15)
            if headers:
                head, _, body = r.stdout.partition("\n\n") if "\r\n\r\n" not in r.stdout else r.stdout.partition("\r\n\r\n")  # fmt: skip
                return head, json.loads(body)
            return json.loads(r.stdout)
        if "rate limit" in (r.stderr + r.stdout).lower():
            time.sleep(60 * (k + 1))
            continue
        raise RuntimeError((r.stderr or r.stdout)[:200])
    raise RuntimeError("rate limited")


def code_ok(text: str) -> str:
    """'' if the first MAX_BYTES of a file look like hand-written source, else the reason."""
    head = text[:MAX_BYTES]
    lines = head.split("\n")
    if GENERATED.search(text[:1500]):
        return "generated-file marker"
    if max(map(len, lines)) > 300 or len(lines) < 40:
        return "long lines or too few lines"
    if sum(ord(c) > 127 for c in head) > 0.03 * len(head):
        return "mostly non-ASCII"
    if sum(c.isdigit() for c in head) > 0.2 * len(head):
        return "mostly digits (data)"
    return ""


def code(which: str) -> None:
    lo, hi = WINDOW["code", which]
    out = DATA / f"e17_raw_code_{which}.jsonl"
    have = read(out)
    seen = {r["repo"] for r in have}
    per_lang = -(-round(TARGET[which] * 1.3) // len(LANGS))
    got = {lang: sum(r["language"] == lang and r.get("ok", False) for r in have) for lang in LANGS}
    extra = " pushed:<2024-06-01" if which == "old" else ""
    for lang, exts in LANGS.items():
        page = 1
        while got[lang] < per_lang and page <= 4:
            q = f"created:{lo}..{hi} stars:>=30 fork:false language:{lang}{extra}"
            res = gh("search/repositories?" + urllib.parse.urlencode({"q": q, "sort": "stars", "order": "desc", "per_page": 100, "page": page}))  # fmt: skip
            time.sleep(2.5)  # search API: 30 requests a minute
            page += 1
            if not res.get("items"):
                break
            for repo in res["items"]:
                if got[lang] >= per_lang:
                    break
                name = repo["full_name"]
                lic = (repo.get("license") or {}).get("key")
                if name in seen or lic not in LICENCES or repo.get("fork") or repo.get("archived") and which == "new":  # fmt: skip
                    continue
                seen.add(name)
                row = {"repo": name, "language": lang, "licence": lic, "created": repo["created_at"],
                       "pushed": repo["pushed_at"], "stars": repo["stargazers_count"], "ok": False}  # fmt: skip
                try:
                    head, commits = gh(f"repos/{name}/commits?per_page=1", headers=True)
                    m = re.search(r'[?&]page=(\d+)>; rel="last"', head)
                    n = int(m.group(1)) if m else 1
                    oldest = gh(f"repos/{name}/commits?per_page=1&page={n}")[0] if n > 1 else commits[0]  # fmt: skip
                    row["n_commits"] = n
                    row["oldest_commit"] = min(oldest["commit"]["author"]["date"], oldest["commit"]["committer"]["date"])  # fmt: skip
                    row["head_sha"] = commits[0]["sha"]
                    # the repository's history must start in the window (7 days of slack)
                    start = (date.fromisoformat(lo) - timedelta(7)).isoformat()
                    if not (start <= row["oldest_commit"][:10] <= hi):
                        row["why"] = "oldest commit outside the window (imported history)"
                        append(out, row)
                        continue
                    tree = gh(f"repos/{name}/git/trees/{row['head_sha']}?recursive=1")
                    files = [t for t in tree.get("tree", []) if t["type"] == "blob" and t["path"].endswith(tuple(exts))
                             and 6000 <= t.get("size", 0) <= 60000 and not BAD_PATH.search(t["path"])]  # fmt: skip
                    random.Random(name).shuffle(files)
                    for t in files[:4]:
                        url = f"https://raw.githubusercontent.com/{name}/{row['head_sha']}/{urllib.parse.quote(t['path'])}"
                        try:
                            text = get(url, pause=0.2).decode("utf-8")
                        except Exception as e:  # noqa: BLE001
                            row["why"] = f"file fetch failed: {repr(e)[:60]}"
                            continue
                        why = code_ok(text)
                        if not why:
                            row.update(ok=True, path=t["path"], raw_url=url, text=text[: 3 * MAX_BYTES], file_bytes=t["size"],
                                       url=f"https://github.com/{name}/blob/{row['head_sha']}/{t['path']}")  # fmt: skip
                            break
                        row["why"] = why
                    else:
                        row.setdefault("why", "no eligible source file")
                except Exception as e:  # noqa: BLE001
                    row["why"] = f"api error: {repr(e)[:100]}"
                append(out, row)
                got[lang] += row["ok"]
            print(lang, "page", page - 1, got, flush=True)


# ----------------------------------------------------------------------------- finalize


def shingles(text: str, k: int = 8) -> set:
    w = text.split()
    return {hash(" ".join(w[i : i + k])) for i in range(0, max(1, len(w) - k + 1), 2)}


def finalize() -> None:
    sys.path.insert(0, str(ROOT))
    from splittok import core

    tok = core.get_tokenizer("Qwen/Qwen3.6-35B-A3B")
    docs, report = [], {}
    for kind, mk, lic_of, date_of, id_of in (
        ("arxiv", arxiv_doc, lambda r: r["license"], lambda r: r["created"], lambda r: r["id"]),
        ("wiki", wiki_doc, lambda r: "CC BY-SA 4.0 (Wikipedia text)", lambda r: r["created"], lambda r: str(r["pageid"])),
        ("code", lambda r: r["text"], lambda r: r["licence"], lambda r: r["created"], lambda r: r["repo"] + ":" + r["path"]),
    ):  # fmt: skip
        for which in ("new", "old"):
            rows = read(DATA / f"e17_raw_{kind}_{which}.jsonl")
            ok = [r for r in rows if r.get("ok")]
            rep = {"candidates": len(rows), "passed_source_filters": len(ok), "dropped": {}}
            keep, sh, hashes = [], [], set()
            lo, hi = WINDOW[kind, which]
            # balance: arXiv by subject group, code by language, wiki by nothing (round-robin)
            key = (lambda r: r["set"]) if kind == "arxiv" else (lambda r: r["language"]) if kind == "code" else (lambda r: "")  # fmt: skip
            groups: dict[str, list[dict]] = {}
            for r in ok:
                groups.setdefault(key(r), []).append(r)
            order = []
            while any(groups.values()):
                for g in sorted(groups):
                    if groups[g]:
                        order.append(groups[g].pop(0))

            def drop(why, rep=rep):
                rep["dropped"][why] = rep["dropped"].get(why, 0) + 1

            for r in order:
                if len(keep) >= TARGET[which]:
                    break
                text = clip(mk(r))
                b = text.encode()
                if len(b) < MIN_BYTES:
                    drop("shorter than MIN_BYTES")
                    continue
                if not (lo <= date_of(r)[:10] <= hi):
                    drop("date outside window")
                    continue
                if (kind, which) == ("code", "old") and r["pushed"][:10] >= "2024-06-01":
                    drop("old repository pushed to after 2024-06-01")
                    continue
                ids = tok.encode(text, add_special_tokens=False)
                if tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:  # fmt: skip
                    drop("text does not survive encode/decode")
                    continue
                if any(i in tok.added_tokens_decoder for i in ids):
                    drop("contains a special-token string")
                    continue
                h = hashlib.sha256(b).hexdigest()
                s = shingles(text)
                if h in hashes or any(len(s & t) > 0.3 * min(len(s), len(t)) for t in sh):
                    drop("duplicate or near-duplicate (30%+ shared 8-word shingles)")
                    continue
                hashes.add(h)
                sh.append(s)
                keep.append({
                    "corpus": f"{kind}_{which}", "kind": kind, "window": which, "doc": f"{kind}_{which}_{len(keep):03d}",
                    "source_id": id_of(r), "url": r["url"], "licence": lic_of(r), "created": date_of(r),
                    "date_source": {"arxiv": "arXiv API <published> (submission of version 1); identifier year-month agrees", "wiki": "Wikipedia first revision (new-page entry, or creation-log revision without a parent)", "code": "GitHub repository created_at, oldest commit checked"}[kind],
                    "group": key(r), "title": r.get("title") or r.get("path"), "sha256": h, "n_bytes": len(b),
                    "n_tokens_canonical": len(ids), "text": text,
                    **({"oldest_commit": r["oldest_commit"], "stars": r["stars"], "pushed": r["pushed"]} if kind == "code" else {}),
                    **({"first_revision": r["first_revision"], "permalink": r["permalink"], "date_check": r["date_check"], "revision_time": r["revision_time"]} if kind == "wiki" else {}),
                    **({"categories": r["categories"]} if kind == "arxiv" else {}),
                })  # fmt: skip
            rep["kept"] = len(keep)
            if not keep:
                continue
            rep["bytes"] = sum(d["n_bytes"] for d in keep)
            rep["tokens_canonical"] = sum(d["n_tokens_canonical"] for d in keep)
            rep["created_min"], rep["created_max"] = min(d["created"] for d in keep)[:10], max(d["created"] for d in keep)[:10]  # fmt: skip
            rep["groups"] = {g: sum(d["group"] == g for d in keep) for g in sorted({d["group"] for d in keep})}  # fmt: skip
            rep["licences"] = {g: sum(d["licence"] == g for d in keep) for g in sorted({d["licence"] for d in keep})}  # fmt: skip
            report[f"{kind}_{which}"] = rep
            docs += keep
            print(f"{kind}_{which}", json.dumps(rep), flush=True)
    assert len({d["sha256"] for d in docs}) == len(docs)
    with gzip.open(DATA / "e17_corpus.jsonl.gz", "wt") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    RES.mkdir(parents=True, exist_ok=True)
    with (RES / "corpus_manifest.jsonl").open("w") as f:
        for d in docs:
            f.write(json.dumps({k: v for k, v in d.items() if k != "text"}, ensure_ascii=False) + "\n")  # fmt: skip
    (RES / "corpus_report.json").write_text(json.dumps({"max_bytes": MAX_BYTES, "min_bytes": MIN_BYTES, "windows": {f"{k}_{w}": v for (k, w), v in WINDOW.items()}, "corpora": report}, indent=1))  # fmt: skip


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "finalize":
        finalize()
    else:
        {"arxiv": arxiv, "wiki": wiki, "code": code}[cmd](sys.argv[2])
