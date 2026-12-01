"""E21: multilingual raw-continuation texts, second source (the first, the Wikipedia Action API,
allows a generic client 10 requests a minute and was stopped at en 100 / zh 6).

    uv run --with pyarrow --with fsspec --with aiohttp experiments/e21_prompts_extra.py

Source: the Hugging Face dataset `omarkamali/wikipedia-monthly`, snapshot 2026-10-01, cleaned
article text per language. Only the END of the last parquet shard is read (HTTP range requests):
MediaWiki page ids are assigned in creation order and the snapshot is written in id order, so the
last rows are the most recently created pages.
Cut-off evidence, per language: every kept page has an id above the id of the first article
created on or after 2025-03-01 (one `list=logevents&letype=create` request per wiki, 8 requests in
all), i.e. it did not exist in December 2024 (the Olmo 3 data cut-off; OLMo 2's is earlier).
Writes data/e21_prompts_extra.jsonl (same keys as data/e21_prompts.jsonl; set = "rawx").
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "e21_prompts_raw"
LANGS = ["zh", "ja", "ko", "ru", "ar", "hi", "de", "es"]
SNAP, PER_LANG, MIN_CHARS, MAX_CHARS = "20261001", 36, 2500, 6000
UA = {"User-Agent": "research-script/1.0"}


def get(url: str) -> dict:
    for k in range(5):
        try:
            return json.load(
                urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60)
            )
        except Exception as e:  # noqa: BLE001
            print("retry", url[:90], repr(e)[:80], flush=True)
            time.sleep(8 * (k + 1))
    raise RuntimeError(url)


def threshold(lang: str) -> dict:
    """Id and timestamp of the first main-namespace page created on or after 2025-03-01."""
    f = RAW / f"extra_threshold_{lang}.json"
    if f.exists():
        return json.loads(f.read_text())
    q = urllib.parse.urlencode({
        "action": "query", "list": "logevents", "letype": "create", "lenamespace": 0, "ledir": "newer",
        "lestart": "2025-03-01T00:00:00Z", "lelimit": 5, "leprop": "ids|timestamp|title", "format": "json",
    })  # fmt: skip
    ev = get(f"https://{lang}.wikipedia.org/w/api.php?{q}")["query"]["logevents"]
    out = {"lang": lang, "pageid": max(e["pageid"] for e in ev), "timestamp": ev[0]["timestamp"]}
    f.write_text(json.dumps(out))
    time.sleep(7)
    return out


def newest(lang: str, thr: int) -> list[dict]:
    f = RAW / f"extra_rows_{lang}.json"
    if f.exists():
        return json.loads(f.read_text())
    import fsspec
    import pyarrow.parquet as pq

    tree = get(
        f"https://huggingface.co/api/datasets/omarkamali/wikipedia-monthly/tree/main/{SNAP}/{lang}/train"
    )
    parts = sorted(x["path"] for x in tree if x["path"].endswith(".parquet"))
    rows = []
    for part in parts[::-1]:  # last shard first, last row group first
        url = f"https://huggingface.co/datasets/omarkamali/wikipedia-monthly/resolve/main/{part}"
        with fsspec.open(url, "rb", headers=UA, block_size=2**22).open() as fh:
            pf = pq.ParquetFile(fh)
            for g in range(pf.num_row_groups - 1, -1, -1):
                t = pf.read_row_group(g).to_pylist()
                rows += [r for r in t if int(r["id"]) > thr and len(r["text"]) >= MIN_CHARS]
                print(lang, part.split("/")[-1], "row group", g, len(t), "rows, ids", t[0]["id"], "..", t[-1]["id"],
                      "kept so far", len(rows), flush=True)  # fmt: skip
                if len(rows) >= 4 * PER_LANG or int(t[0]["id"]) <= thr:
                    break
        if len(rows) >= 4 * PER_LANG or int(t[0]["id"]) <= thr:
            break
    rows = [{k: r[k] for k in ("id", "url", "title", "text")} for r in rows]
    f.write_text(json.dumps(rows, ensure_ascii=False))
    return rows


def clean(text: str) -> str | None:
    lines = text.split("\n")
    body = [ln for ln in lines if ln.strip()]
    if not body or sum(len(ln) < 25 for ln in body) > 0.5 * len(
        body
    ):  # lists, tables, stubs of headings
        return None
    cut = text[:MAX_CHARS]
    k = max(cut.rfind("\n"), cut.rfind("。"), cut.rfind(". "), cut.rfind("।"), cut.rfind(" "))
    return cut[: k + 1].rstrip() if len(text) > MAX_CHARS and k > MIN_CHARS else cut.rstrip()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    out, meta = [], {}
    for lang in LANGS:
        thr = threshold(lang)
        rows = sorted(newest(lang, thr["pageid"]), key=lambda r: -int(r["id"]))
        kept = []
        for r in rows:
            text = clean(r["text"])
            if text and len(text) >= MIN_CHARS:
                kept.append((r, text))
            if len(kept) == PER_LANG:
                break
        for k, (r, text) in enumerate(kept):
            out.append({
                "pid": f"rawx-{lang}-{k:03d}", "set": "rawx", "family": "wiki", "lang": lang, "text": text,
                "source": f"omarkamali/wikipedia-monthly {SNAP} {r['url']} page id {r['id']} > {thr['pageid']} "
                          f"(first article created on or after 2025-03-01, {thr['timestamp']})",
            })  # fmt: skip
        meta[lang] = {"n": len(kept), "threshold": thr, "candidates": len(rows),
                      "min_id": min((int(r["id"]) for r, _ in kept), default=None)}  # fmt: skip
        print(lang, meta[lang], flush=True)
    with (ROOT / "data" / "e21_prompts_extra.jsonl").open("w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (ROOT / "data" / "e21_prompts_extra.meta.json").write_text(json.dumps(meta, indent=1))
    print("wrote", len(out), "texts")


if __name__ == "__main__":
    main()
