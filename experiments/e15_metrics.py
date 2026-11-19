"""E15: metrics of every collected run -> results/e15_rewire/metrics.json (cached by file size).

    uv run experiments/e15_metrics.py            # compute what is missing
    uv run experiments/e15_metrics.py --show     # ... and print one line per run

For each run directory results/e15_rewire/runs/<name>/ and each eval_<set>.jsonl.gz in it:
E2's metrics with 95% bootstrap CIs over items (e15_common.metrics), for all records and for the
strata used in the summary (token-count difference, held-out wording, held-out task family).
"""

import argparse
import json

from e15_common import DATA, RES, metrics, read_jsonl

FRAMES = json.loads((DATA / "e15_frames.json").read_text())
OUT = RES / "metrics.json"


def strata(recs: list[dict]) -> dict:
    out = {"all": recs}
    if any("token_count_diff" in r["meta"] for r in recs):
        d = lambda r: r["meta"].get("token_count_diff", 0)
        out.update(more=[r for r in recs if d(r) > 0], equal=[r for r in recs if d(r) == 0], fewer=[r for r in recs if d(r) < 0])  # fmt: skip
    out["trained_q"] = [r for r in recs if not FRAMES[r["fr"]]["held_out"]]
    out["heldout_q"] = [r for r in recs if FRAMES[r["fr"]]["held_out"]]
    if any("div_held_out_family" in r["meta"] for r in recs):
        out["seen_family"] = [r for r in recs if r["meta"].get("div_seen_family")]
        out["heldout_family"] = [r for r in recs if r["meta"].get("div_held_out_family")]
    return out


def run_metrics(d, cache: dict) -> dict:
    out = cache.get(d.name, {})
    for p in sorted(d.glob("eval_*.jsonl.gz")):
        key, size = p.name[5:-9], p.stat().st_size
        if out.get(key, {}).get("_size") == size:
            continue
        recs = read_jsonl(p)
        full = not key.startswith("fit_")
        m = {"_size": size}
        for k, sub in (strata(recs) if full else {"all": recs}).items():
            m[k] = metrics(sub, 2000 if k == "all" else 1000)
        extra = sorted({k for r in recs for k in r["s"]} - {"pos", "neg"})
        for v in extra:  # E7's other versions of the same text: how often each is called "live"
            m[f"say0_{v}"] = metrics(recs, 500, a=v, b="neg")
        out[key] = m
    return out


def load() -> dict:
    return json.loads(OUT.read_text()) if OUT.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    cache = load()
    for d in sorted((RES / "runs").iterdir()):
        if d.is_dir() and any(d.glob("eval_*.jsonl.gz")):
            cache[d.name] = run_metrics(d, cache)
    OUT.write_text(json.dumps(cache))
    if a.show:
        for name, m in cache.items():
            done = RES / "runs" / name / "done.json"
            n = json.loads(done.read_text()).get("n_units") if done.exists() else None
            line = [f"{k}: {100 * v['all']['acc'][0]:.1f}/{100 * (v['all']['paired'][0] or 0):.1f}" for k, v in m.items() if v.get("all")]  # fmt: skip
            print(f"{name} units={n} | " + " | ".join(line))


if __name__ == "__main__":
    main()
