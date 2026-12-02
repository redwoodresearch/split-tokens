"""E24: which pretraining checkpoints are scored (single source of truth).

    uv run experiments/e24_ckpts.py     # pick + resolve, write results/e24_pretrain/checkpoints.{json,md}

Rule (fixed before any result): per run, the stage-1 branches `stage1-step<N>[-tokens<T>B]` with
N > 0 are the candidates; tokens seen = N x tokens per optimiser step (batch x 4,096-token
sequences; checked against the token count in the last branch name / the paper's total). Ten
targets are log-spaced from the earliest candidate to the end of stage 1 and each takes the nearest
candidate in log tokens. Secondary (sizes): the end of stage 1 of OLMo 2 1B and 32B.
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "e24_pretrain"
N_PER_RUN = 10
# run -> (label, repo, tokens per step, nominal parameters, GPU function, primary?)
RUNS = {
    "o2-7b": ("OLMo 2 7B", "allenai/OLMo-2-1124-7B", 1024 * 4096, 7.3e9, "work_a100", True),
    "o2-13b": ("OLMo 2 13B", "allenai/OLMo-2-1124-13B", 2048 * 4096, 13.7e9, "work_a100", True),
    "o3-7b": ("Olmo 3 7B", "allenai/Olmo-3-1025-7B", 1024 * 4096, 7.3e9, "work_a100", True),
    "o2-1b": ("OLMo 2 1B", "allenai/OLMo-2-0425-1B", 512 * 4096, 1.5e9, "work_a100", False),
    "o2-32b": ("OLMo 2 32B", "allenai/OLMo-2-0325-32B", 2048 * 4096, 32.2e9, "work_h200", False),
}
# E21 keys of checkpoints that E21 already scored on the same 288 documents (reproduction check)
E21_SAME = {("o3-7b", 1413814): "o3-7b-pre", ("o2-13b", 596057): "o2-13b-pre"}
PAT = re.compile(r"^stage1-step(\d+)(?:-tokens(\d+)B)?$")


def _get(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def candidates(repo: str, tps: int) -> list[dict]:
    out = []
    for b in _get(f"https://huggingface.co/api/models/{repo}/refs")["branches"]:
        m = PAT.match(b["name"])
        if not m or int(m.group(1)) == 0:
            continue
        step = int(m.group(1))
        if m.group(2):  # the name's own count (rounded up to a billion) must agree
            assert abs(step * tps / 1e9 - int(m.group(2))) <= 1.5, b["name"]
        out.append(
            {"revision": b["name"], "step": step, "tokens": step * tps, "sha": b["targetCommit"]}
        )
    return sorted(out, key=lambda c: c["step"])  # fmt: skip


def pick(cands: list[dict], n: int) -> list[dict]:
    lo, hi = math.log(cands[0]["tokens"]), math.log(cands[-1]["tokens"])
    out = []
    for k in range(n):
        t = lo + (hi - lo) * k / (n - 1)
        c = min(cands, key=lambda c: abs(math.log(c["tokens"]) - t))
        if c not in out:
            out.append(c)
    return out


def resolve() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    rows = []
    for run, (label, repo, tps, n_nom, fn, primary) in RUNS.items():
        cands = candidates(repo, tps)
        chosen = pick(cands, N_PER_RUN) if primary else cands[-1:]
        for c in chosen:
            d = _get(
                f"https://huggingface.co/api/models/{repo}/revision/{c['revision']}?blobs=true"
            )
            assert d["sha"] == c["sha"]
            files = {s["rfilename"]: s for s in d["siblings"]}
            w = [s for f, s in files.items() if f.endswith(".safetensors")]
            assert w and "tokenizer.json" in files and "config.json" in files, (repo, c["revision"])
            rows.append({
                "key": f"{run}-s{c['step']}", "run": run, "label": label, "primary": primary, "repo": repo,
                "revision": c["revision"], "sha": c["sha"], "step": c["step"], "tokens": c["tokens"],
                "end_of_stage1": c is cands[-1], "n_params_nominal": n_nom, "fn": fn,
                "weights_gb": round(sum(s["size"] for s in w) / 1e9, 1), "weights_format": "safetensors",
                "tokenizer_blob": files["tokenizer.json"].get("blobId"),
                "e21_key": E21_SAME.get((run, c["step"])), "n_candidates": len(cands),
            })  # fmt: skip
            print(rows[-1]["key"], c["revision"], c["sha"][:10], f"{c['tokens'] / 1e9:.1f}B", rows[-1]["weights_gb"], rows[-1]["tokenizer_blob"][:8], flush=True)  # fmt: skip
    (RES / "checkpoints.json").write_text(json.dumps(rows, indent=1))
    md = ["# E24 checkpoints", "",
          ("Resolved against the Hugging Face API by `experiments/e24_ckpts.py` (rule in its docstring). "
          "Tokens seen = optimiser step x tokens per step. `E21` = the same weights were scored in E21."), "",
          "| key | run | role | repo | revision | commit | step | tokens seen (billions) | GB | E21 |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        md.append(f"| {r['key']} | {r['label']} | {'primary' if r['primary'] else 'secondary (size)'} | {r['repo']} | "
                  f"{r['revision']} | {r['sha'][:12]} | {r['step']} | {r['tokens'] / 1e9:.2f} | {r['weights_gb']} | {r['e21_key'] or ''} |")  # fmt: skip
    (RES / "checkpoints.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    resolve()
