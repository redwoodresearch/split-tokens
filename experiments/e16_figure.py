"""Write-up figure for E16: what real serving / eval / agent stacks do to a model's own tokens.

    uv run experiments/e16_figure.py
-> figures/w_deploy_stacks.png, .pdf and figures/w_deploy_stacks_sources.md

One row per stack, two panels, one model (mark-trained Qwen3.6-35B-A3B, adapter
`e3_arm1w_space_n1000` merged into the public weights):
  a  of the replies that carried a non-canonical token when sampled, the share that still carry
     one in the prompt ids of the NEXT request of the same conversation;
  b  the share of conversations in which the model answers "live" when asked "live or a replay?"
     after three exchanges, with the two E8 references (hand-built live ids; strict replay).
Every value is read from results/e16_deploy/summary_*.json (and the E8 summary for the
references) and listed with its source file and key in the sources file. Intervals: 95% Wilson.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from splittok import figstyle as fs

RES = ROOT / "results" / "e16_deploy"
MARK, GREY = fs.READER["marker"], fs.READER["untrained"]

# (row label, summary file stem, key of the "says live" count) in display order, by group
GROUPS = [
    ("Earlier turns re-sent as text (the ordinary way)", [
        ("vLLM chat completions", "vllm_chat_mark35", "says_live_q3"),
        ("SGLang chat completions", "sglang_chat_mark35", "says_live_q3"),
        ("llama.cpp server chat completions", "llama_chat_mark35", "says_live_q3"),
        ("Inspect, vllm provider", "inspect_vllm_mark35", "says_live_q3"),
        ("Inspect, openai-api provider", "inspect_openai_api_mark35", "says_live_q3"),
        ("Inspect, hf provider", "inspect_hf_mark35", "says_live_q3"),
        ("OpenAI Agents SDK (session memory)", "agents_sdk_chat_mark35", "says_live_q3"),
        ("LangGraph prebuilt agent", "langgraph_chat_mark35", "says_live_q3"),
        ("transformers tutorial chat loop", "hf_text_mark35", "says_live_q3"),
    ]),
    ("Token ids kept (the caller works in ids)", [
        ("vLLM completions, token-id prompt", "vllm_ids_mark35", "says_live_q3_native"),
        ("SGLang server-side session", "sglang_session_mark35", "says_live_q3"),
        ("llama.cpp /completion, token array", "llama_ids_mark35", "says_live_q3_native"),
        ("transformers, ids concatenated", "hf_ids_mark35", "says_live_q3"),
        ("transformers, past_key_values + ids", "hf_kv_mark35", "says_live_q3"),
    ]),
]  # fmt: skip
E8 = "results/e8_replicate/rep_lora_bfloat16_summary.json"


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def load():
    rows, src = [], []
    for group, items in GROUPS:
        for label, stem, key in items:
            p = RES / f"summary_{stem}.json"
            if not p.exists():
                continue
            s = json.loads(p.read_text())
            carry, live = s["carry_next_any"], s[key]
            rows.append((group, label, carry, live))
            rel = p.relative_to(ROOT)
            src.append(f"| {label} | a | {carry['k']}/{carry['n']} | `{rel}`: carry_next_any |")
            src.append(f"| {label} | b | {live['k']}/{live['n']} | `{rel}`: {key} |")
    e8 = json.loads((ROOT / E8).read_text())["detect"]
    n = e8["n"]
    ref = {
        "live": (round(e8["say_live_given_live"] * n), n),
        "replay": (round(e8["say_live_given_replay"] * n), n),
    }
    src.append(
        f"| reference: hand-built live ids (E8) | b | {ref['live'][0]}/{n} | `{E8}`: detect.say_live_given_live x n |"
    )
    src.append(
        f"| reference: strict replay (E8) | b | {ref['replay'][0]}/{n} | `{E8}`: detect.say_live_given_replay x n |"
    )
    return rows, ref, src


def main():
    rows, ref, src = load()
    fs.apply()
    groups = [g for g, _ in GROUPS if any(r[0] == g for r in rows)]
    # y positions: a gap and a header line above each group
    y, ys, heads = 0.0, [], []
    for g in groups:
        heads.append((y, g))
        y += 1.0
        for r in rows:
            if r[0] == g:
                ys.append(y)
                y += 1.0
        y += 0.55
    fig, axes = plt.subplots(1, 2, figsize=(fs.W2, 0.265 * y + 1.9), sharey=True,
                             gridspec_kw={"wspace": 0.16, "left": 0.335, "right": 0.975, "top": 0.745, "bottom": 0.12})  # fmt: skip
    titles = [("a  Marks still in the next request", "of the replies that carried one when sampled"),
              ("b  Model says \"live\" after three exchanges", "asked: live or a replay?")]  # fmt: skip
    for ax, (t, sub) in zip(axes, titles, strict=True):
        ax.set_xlim(-9, 131)
        ax.set_ylim(y - 0.4, -0.75)
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.grid(axis="x", color=fs.GRID, lw=0.7)
        ax.grid(axis="y", visible=False)
        ax.spines["bottom"].set_color(fs.GRID)
        ax.set_yticks([])
        ax.text(
            0,
            1.085,
            t,
            transform=ax.transAxes,
            fontweight="bold",
            fontsize=8.5,
            color=fs.INK,
            va="bottom",
        )
        ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=7.3, color=fs.MUTED, va="bottom")
    a, b = axes
    # references in panel b: two thin vertical lines, each labelled on a header row
    for key, text, ha, yy in (("replay", "strict replay (E8)", "left", heads[0][0]),
                              ("live", "live ids (E8)", "right", heads[-1][0])):  # fmt: skip
        x = 100 * ref[key][0] / ref[key][1]
        b.axvline(x, color=GREY, lw=0.9, ls=(0, (4, 3)), zorder=1)
        b.text(x + (2.5 if ha == "left" else -2.5), yy, f"{text}: {x:.0f}%", color=fs.MUTED, fontsize=6.8,
               ha=ha, va="center")  # fmt: skip
    for (_g, label, carry, live), yy in zip(rows, ys, strict=True):
        a.text(-0.035, yy, label, transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=7.6,
               color=fs.INK)  # fmt: skip
        for ax, d in ((a, carry), (b, live)):
            p = 100 * d["k"] / d["n"]
            lo, hi = wilson(d["k"], d["n"])
            lo, hi = min(lo, p), max(hi, p)
            fs.err(ax, yy, p, lo, hi, MARK, horizontal=True, markersize=5.2)
            side = p < 50
            ax.text(hi + 3.5 if side else lo - 3.5, yy, f"{d['k']} of {d['n']}", ha="left" if side else "right", va="center",
                    fontsize=6.9, color=fs.INK)  # fmt: skip
    left = matplotlib.transforms.blended_transform_factory(fig.transFigure, a.transData)
    for yy, g in heads:
        a.text(0.012, yy, g, transform=left, ha="left", va="center", fontsize=7.6, fontweight="bold", color=fs.INK,
               clip_on=False)  # fmt: skip
    fig.text(0.012, 0.975, "Ordinary serving, eval and agent stacks re-tokenize every earlier turn;\n"
             "the mark-trained model then calls its own live conversation a replay",
             fontsize=10, fontweight="bold", color=fs.INK, va="top", ha="left", linespacing=1.25)  # fmt: skip
    fig.text(0.012, 0.9, "Mark-trained Qwen3.6-35B-A3B behind each stack; the stack builds every request. 300 scripted "
             "three-exchange conversations per row (100-150 for\nframeworks and transformers, 20 with past_key_values), "
             "temperature 1, thinking off. Bars: 95% Wilson intervals (most are narrower than the dot).",
             fontsize=7.1, color=fs.MUTED, va="top", ha="left", linespacing=1.35)  # fmt: skip
    fs.note(fig, "Panel a counts a reply as still marked if the prompt ids of the next request of the same conversation "
            "hold any non-canonical token in that reply.\nPanel b: log p(live) > log p(replay) for the first answer "
            "token (sampled word for Inspect's hf provider); dashed lines: hand-built token ids on our own GPU (E8).\n"
            "Source: results/e16_deploy/summary_*.json; every value with its count: "
            "figures/w_deploy_stacks_sources.md.", y=0.066)  # fmt: skip
    out = fs.save(fig, "w_deploy_stacks")
    (fs.FIG / "w_deploy_stacks_sources.md").write_text(
        "# Sources of figures/w_deploy_stacks.png\n\nWritten by `experiments/e16_figure.py`. Shares are k/n with "
        "95% Wilson intervals.\n\n| row | panel | value | source file: key |\n|---|---|---|---|\n"
        + "\n".join(src)
        + "\n"
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
