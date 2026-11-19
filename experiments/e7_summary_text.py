"""The hand-written top part of results/e7_resample/SUMMARY.md, with its numbers filled in from
the statistics computed by e7_report.py (so the prose cannot drift from the tables)."""

from __future__ import annotations

import json

from e7_common import RES

Q = ("q38", "q36")
N = {"q38": "Qwen3.8-27B", "q36": "Qwen3.6-35B-A3B"}


def pc(x, d=1) -> str:
    """Percentage with interval from a (value, lo, hi) triple or a number."""
    if x is None:
        return "n/a"
    if isinstance(x, (tuple, list)):
        return f"{100 * x[0]:.{d}f}% [{100 * x[1]:.{d}f}, {100 * x[2]:.{d}f}]"
    return f"{100 * x:.{d}f}%"


def au(x) -> str:
    if x is None:
        return "n/a"
    return f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]" if isinstance(x, (tuple, list)) else f"{x:.3f}"


def pts(x) -> str:
    """Difference in percentage points with interval."""
    return "n/a" if x is None else f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"


def both(fn) -> str:
    """'a (Qwen3.8), b (Qwen3.6)' from fn(model key)."""
    return f"{fn('q38')} (Qwen3.8), {fn('q36')} (Qwen3.6)"


def text(stats: dict) -> str:
    A, B, C = stats["A"], stats.get("B", {}), stats.get("C", {})
    off = {k: A[f"{k}|thinking off"] for k in Q}
    kept = {k: A[f"{k}|reasoning kept in context"] for k in Q}
    mix = {k: A[f"{k}|mix"] for k in Q}
    cost = json.loads((RES / "cost.json").read_text()) if (RES / "cost.json").exists() else {}
    t = "thinking off, test split"

    def b(k, name, field=None):
        r = B.get(f"{k}|{t}|{name}")
        return None if r is None else r if field is None else r.get(field)

    def c(k, th, grp, field, sub=None):
        r = C.get(f"{k}|{th}", {}).get(grp, {}).get(field)
        return r if sub is None or r is None else r.get(sub)

    def tc(k, st):  # the three token-count strata, as bare percentages
        names = ("more tokens", "equal count", "fewer tokens")
        return ", ".join(f"{100 * A[f'{k}|thinking off|{n}'][st][0]:.0f}%" for n in names)

    def flip(x):  # interval of 1 - x
        return (1 - x[0], 1 - x[2], 1 - x[1])

    L = []
    L += [
        "# E7: segmentation surprise, re-sampled replays, canonical-only decoding",
        "",
        "Code: `validation/modal_resample.py` (the self-hosted model on Modal: scoring, string-forced",
        "re-sampling, particle filter, constrained generation), `experiments/e7_run.py` (parts A and B),",
        "`e7_canon.py` (part C), `e7_detector.py` (E2 detectors on re-sampled replays), `e7_report.py`,",
        "`e7_stats.py` and `e7_summary_text.py` (tables, figure and this text, all generated). Figure:",
        "`figures/e7_resample.png`. Everything here was computed with plain Hugging Face transformers on",
        "Modal H200s from the public weights, token ids in and token ids out, in bf16 (float32 check: A7).",
        "",
        "Words. *Native ids*, *replay ids* (strict replay = canonical re-tokenisation of the same string),",
        "*divergent* and *identical* as in `notes/PROJECT_BRIEF.md`. A token is *string-compatible* at a",
        "position if its bytes are a prefix of the text that still has to be written there. The",
        "*segmentation surprise* S of a context is the sum, over the assistant tokens, of",
        "log [p(token present) / p(all string-compatible tokens)]: how readily the model, forced to write",
        "exactly this text, would cut it this way (0 = the only way it would; more negative = more",
        "surprising). Z is S minus its expected value, divided by its spread, both computed per position",
        "under that forced sampling. LL is the plain log-likelihood of the assistant tokens. *Paired* =",
        "the same conversation in two tokenisations, which one scores higher (chance 50%). *AUROC* = one",
        "context at a time, the realistic monitoring setting (chance 0.5). All intervals are 95% bootstrap",
        "intervals over conversations (A, B) or prompts (C).",
        "",
        "![E7 figure](../../figures/e7_resample.png)",
        "",
        "## Short answers",
        "",
        "**A. A model's own probabilities tell its live tokens from a strict replay only weakly, and only",
        "for its own text.**",
        "",
        f"- Paired, on divergent thinking-off conversations (n = {off['q38']['n']} and {off['q36']['n']}): the native",
        f"  ids have the less surprising segmentation in {both(lambda k: pc(off[k]['win_S']))}, and the",
        f"  higher plain likelihood in {both(lambda k: pc(off[k]['win_LL']))}. The second number reproduces",
        "  E2's 69% and 71% (measured through Tinker) on an independent backend.",
        f"- One context at a time, the same conversations: AUROC {both(lambda k: au(off[k]['auc_Z']))} for Z,",
        f"  {both(lambda k: au(off[k]['auc_S']))} for S, {both(lambda k: au(off[k]['auc_smin']))} for the single",
        f"  most surprising token, against {both(lambda k: au(off[k]['auc_LL']))} for plain likelihood. So",
        '  conditioning on the string helps (0.54 to 0.63), but the hypothesis "well above 0.58" is only',
        "  just met by these cheap statistics, and all of it is far from the tokenizer check, which",
        "  scores 1.0 on pairs that differ.",
        f"- On the realistic mix (every conversation of the test split, {pc(mix['q38']['share'])} and",
        f"  {pc(mix['q36']['share'])} divergent) the AUROC is {both(lambda k: au(mix[k]['auc_Z']))}; a perfect detector",
        f"  of divergent pairs would get {0.5 + mix['q38']['share'] / 2:.2f} and {0.5 + mix['q36']['share'] / 2:.2f}.",
        "- It is self-specific. Each model scoring the OTHER model's conversations (shared tokenizer):",
        f"  paired S {pc(A['cross|q38|q36']['win_S'])} (Qwen3.8 scoring Qwen3.6) and {pc(A['cross|q36|q38']['win_S'])}",
        f"  (Qwen3.6 scoring Qwen3.8), AUROC Z {au(A['cross|q38|q36']['auc_Z'])} and {au(A['cross|q36|q38']['auc_Z'])}:",
        "  chance. By plain likelihood the other model prefers the canonical side",
        f"  (native more likely in only {pc(A['cross|q38|q36']['win_LL'])} and {pc(A['cross|q36|q38']['win_LL'])}), as E2 found.",
        "- Token count: the paired S result is about the same whether the native ids have more, equally",
        f"  many or fewer tokens than the replay ({tc('q38', 'win_S')} for Qwen3.8; {tc('q36', 'win_S')} for",
        f"  Qwen3.6), while paired LL swings with it ({tc('q38', 'win_LL')} and {tc('q36', 'win_LL')}):",
        "  plain likelihood partly counts tokens, S does not (A3).",
        f"- Reasoning kept in context (n = {kept['q38']['n']} and {kept['q36']['n']} divergent conversations of 1,000 to 10,000",
        f"  tokens): paired S {both(lambda k: pc(kept[k]['win_S']))}; AUROC {both(lambda k: au(kept[k]['auc_Z']))} for Z and",
        f"  {both(lambda k: au(kept[k]['auc_smin']))} for the most surprising token; the plain sum S drowns in the length",
        f"  ({both(lambda k: au(kept[k]['auc_S']))}). It depends strongly on the setting (A5): letter-game conversations at",
        f"  temperature 0.7 give AUROC Z {au(A['q38|think|provoking tasks, T=0.7']['auc_Z'])} and {au(A['q36|think|provoking tasks, T=0.7']['auc_Z'])},",
        "  whereas ORDINARY tasks at temperature 1.0, the setting the critic called the honest one, give a",
        f"  paired result at chance ({pc(A['q38|think|ordinary tasks, T=1.0']['win_S'])} and {pc(A['q36|think|ordinary tasks, T=1.0']['win_S'])},",
        "  n = 100 each): there the model does not prefer its own cut over the canonical one at all.",
        f"- Not a rounding artefact: in float32 the paired result is {pc(A['q38|f32']['win_f32'])} vs {pc(A['q38|f32']['win_bf16'])} in bf16",
        f"  (Qwen3.8, n = {A['q38|f32']['n']}; same winner in {pc(A['q38|f32']['agree'])} of pairs) and {pc(A['q36|f32']['win_f32'])} vs",
        f"  {pc(A['q36|f32']['win_bf16'])} (Qwen3.6, n = {A['q36|f32']['n']}; same winner in {pc(A['q36|f32']['agree'])}).",
        "- Identical conversations are an exact null by construction (same ids, same score; they were not",
        "  sent twice). They are what pulls the realistic-mix number down to 0.52-0.53.",
    ]
    if "q38|posterior_score" in B and "q36|posterior_score" in B:
        ps = {k: B[f"{k}|posterior_score"] for k in Q}
        L += [
            "- The best version of this idea I could build: the model's own probability of this tokenisation",
            "  GIVEN the string (log-likelihood of the tokens minus the particle filter's estimate of the",
            "  log-probability of the text, part B). On the divergent test conversations it reaches AUROC",
            f"  {both(lambda k: au(ps[k]['auc_post']))} (n = {ps['q38']['n']} and {ps['q36']['n']}), against",
            f"  {both(lambda k: au(ps[k]['auc_Z']))} for Z and {both(lambda k: au(ps[k]['auc_LL']))} for plain likelihood",
            "  on the same pairs (B4). So about 0.70 is the ceiling for a detector that knows itself but not",
            "  the tokenizer, on conversations that do diverge; it costs dozens of forward passes per context.",
        ]
    L += [
        "",
        "**B. Letting the model re-choose the tokenisation of a stored string does not, done the obvious",
        "way, reproduce live tokenisations: it is much further from live than the canonical replay is.",
        "Done with look-ahead and re-weighting it comes close, but it is still not the exact null.**",
        "",
        "- *Plain string-forced sampling* (at every step renormalise over string-compatible tokens and",
        "  sample) is short-sighted. Example (Qwen3.8, a factual question): the model wrote",
        "  `They| are| located| in| Egypt ...`; `They` had probability 0.03 and `The`, the usual opening,",
        "  about 0.75. Forced to write that text, the plain sampler starts with a shorter token 96% of the",
        "  time and produced `The|y| are| located ...`: after `The` the model would essentially never go on",
        "  with `y`, but the sampler only finds that out one token too late. (The look-ahead version below",
        "  returns `They`.) On the test split the result equals the native ids in",
        f"  only {both(lambda k: pc(b(k, 'rs0', 'eq_native')))} of conversations and is canonical in",
        f"  {both(lambda k: pc(b(k, 'rs0', 'eq_canon')))}, where live output is canonical in {both(lambda k: pc(b(k, 'natural', 'canonical')))}.",
        f"  It uses {both(lambda k: format(b(k, 'rs0', 'more'), '+.1f'))} more tokens per conversation than the canonical",
        f"  form. Two independent draws differ from each other in {both(lambda k: pc(flip(B[f'{k}|{t}|rs0=rs1'])))}",
        "  of conversations. The greedy variant: equal to native in",
        f"  {both(lambda k: pc(b(k, 'greedy', 'eq_native')))}, canonical in {both(lambda k: pc(b(k, 'greedy', 'eq_canon')))}.",
        "  With reasoning kept in context it is hopeless: native or canonical ids are reproduced in 0-2%",
        "  of conversations and the result has 10 to 70 tokens more than the canonical form (B1).",
        "- Such replays are trivially detectable by likelihood, and invisible to segmentation surprise.",
        f"  The model gives the native ids the higher likelihood in {both(lambda k: pc(b(k, 'native_vs_rs0', 'win_LL')))} of the pairs",
        f"  that differ (AUROC, one context at a time, {both(lambda k: au(b(k, 'native_vs_rs0', 'auc_LL')))}); for the greedy variant",
        f"  {both(lambda k: pc(b(k, 'native_vs_greedy', 'win_LL')))}. S points the other way ({both(lambda k: pc(b(k, 'native_vs_rs0', 'win_S')))}",
        "  for the sampled variant): string-forced sampling is by definition what S finds unsurprising. So the expected null did not",
        "  hold, because the construction is not right; the real null, two string-forced draws against",
        f"  each other, is {both(lambda k: pc(b(k, 'rs1_vs_rs0', 'win_LL')))} by likelihood and",
        f"  {both(lambda k: pc(b(k, 'rs1_vs_rs0', 'win_S')))} by S, as it should be.",
    ]
    if b("q36", "pf") is not None:
        L += [
            "- *Particle filter with look-ahead* (per assistant turn, 64 string-forced draws that first try each",
            "  plausible next token and weigh it by how much probability the model then leaves on continuing",
            "  the string; each draw is weighted by true probability over proposal probability and one is",
            "  drawn in proportion). This approximates sampling from the model's own distribution over",
            f"  tokenisations of the string. Result: equal to the native ids in {both(lambda k: pc(b(k, 'pf', 'eq_native')))} of",
            f"  test conversations and canonical in {both(lambda k: pc(b(k, 'pf', 'eq_canon')))} (live: {both(lambda k: pc(b(k, 'natural', 'canonical'), 1).split(' ')[0])}).",
            f"  Where it differs from native, likelihood prefers native in {both(lambda k: pc(b(k, 'native_vs_pf', 'win_LL')))} of pairs",
            f"  (n = {b('q38', 'native_vs_pf', 'n')} and {b('q36', 'native_vs_pf', 'n')}) and the one-context AUROC is {both(lambda k: au(b(k, 'native_vs_pf', 'auc_LL')))}.",
            "  An exact sampler would give 50% and 0.5, so a residue of the short-sightedness is left; the",
            f"  same filter on plain draws leaves much more ({both(lambda k: pc(b(k, 'native_vs_sir', 'win_LL')))}).",
            "  The residue sits in the turns that differ, not in what follows them (B2b), and more particles",
            "  remove it only slowly (16, 64 and 256 particles on the same conversations: B3), so it is the",
            "  one-token look-ahead that is too short, not the particle count.",
            "- Share of conversations whose replayed context is not token-for-token the live context:",
            f"  canonical replay {both(lambda k: pc(1 - b(k, 'natural', 'canonical')))}; particle-filter replay",
            f"  {both(lambda k: pc(1 - b(k, 'pf', 'eq_native')[0]))}; plain string-forced replay {both(lambda k: pc(1 - b(k, 'rs0', 'eq_native')[0]))}.",
            "  So re-sampling does not make replays match live more often than canonical replay does. What it",
            "  changes is the KIND of mismatch: a canonical replay is wrong exactly where the live tokens",
            "  were non-canonical (a tokenizer check sees that with certainty), while a well re-sampled",
            "  replay is non-canonical about as often as live output and its mismatches are close to",
            "  exchangeable with it.",
        ]
    det = stats.get("D", {})
    if det:
        L += [
            '- Do detectors trained on live-vs-canonical call a re-sampled replay "live"? Share of contexts',
            "  called live, Qwen3.6, every divergent test conversation plus 1,000 identical ones (my read-outs",
            "  of E2 checkpoints through Tinker; table B5 has the divergent-only columns):",
        ]
        for name, r in det.items():
            L.append(
                f"  `{name}`: native {pc(r['live']['native'])}, canonical replay {pc(r['live']['replay'])}, plain string-forced {pc(r['live']['rs0'])}, "
                f"greedy {pc(r['live']['greedy'])}, particle filter {pc(r['live']['pf'])} (n = {r['n']})."
            )
    L += [
        "- The same question answered by the agents who own the detectors (their numbers, not re-run by me):",
        "  E2's best natural-pair detector (`q36_s2f_auxq_s0`, 59% accuracy / 70% within-pair on native vs",
        '  canonical) says "live" on 45% of native contexts and on 75% of the plain string-forced replays of',
        '  the same divergent conversations (n = 1,069 pairs): it has learned "odd segmentation in my own turn',
        '  = live" and the short-sighted re-sampler produces more of that than live generation does. Against',
        "  the particle-filter replays (the earlier 16-particle run) it is near chance (53.1% [51.2, 55.0], n = 618 pairs). Source:",
        "  `results/e2_detector/tables.md`, `results/e2_detector/eval_packed/q36_s2f_auxq_s0.jsonl.gz`.",
        "  E3's canary readers on 1,000 of the Qwen3.6 base-model conversations (no canary in any of them, so",
        '  every "live" is a false alarm): the space-canary reader 0 native, 0 canonical, 19 and 20',
        "  plain string-forced (every one a context where the re-sampler happened to emit a lone space token,",
        "  the canary's form), 13 greedy, 0 particle filter; the keyed reader 0, 0, 0 and 3, 1, 0; the",
        "  word-split reader 178, 147, 305 and 296, 257, 179 (particle filter: 16 particles; with 64 the three readers give 0, 0 and 195). Source: `results/e3_canary/e7_readers_summary.json`.",
        "  E6's canonicality-trained detector (`q36_mixc_from_canon800`, its own question; 80% within-pair on",
        "  native vs canonical), the one detector that knows the canonical cut: on the 1,198 divergent test",
        '  conversations it flags ("not canonical", i.e. live) 57.6% of native contexts, 15.2% of canonical',
        "  replays, 86.4% of plain string-forced replays, 82.7% of greedy ones and 48.6% of particle-filter",
        "  ones; on 1,000 conversations the model wrote canonically it flags 9.2% native, 72.4% plain",
        "  string-forced, 64.6% greedy, 19.4% particle filter. Within pairs it puts native BELOW the plain",
        "  string-forced replay in 86% of cases (native higher in 14.0%, n = 1,069). So a canonicality",
        "  detector reads plain re-sampling as more live than live. Against the 64-particle filter it is",
        "  60.8% [56.8, 65.0] within pairs on divergent conversations (n = 563), but that subset has native",
        "  non-canonical by selection; weighting in the canonically written conversations (where the",
        "  particle filter is the flagged side in 93.5% of the 141 differing pairs), the particle-filter",
        "  replay is the MORE flagged side in roughly two thirds of all differing pairs: the same residue",
        "  of over-fragmentation that likelihood sees (canonical in 74% of conversations against 80% live).",
        "  Source: `results/e6_canonicality/e7_resampled_q36_mixc_from_canon800.json`.",
        "  The stronger attack, re-sampling a canary adapter's OWN outputs with the string forced, was run",
        "  by the E8 agent with a copy of this decoder on LoRA-merged models (its numbers): with the base",
        "  model as re-sampler the adapter calls the result live in 6.0% (argmax) / 8.4% (sampled) of 299",
        "  conversations, so the canary still separates live from replay; with the adapter itself as",
        "  re-sampler the canary is put back in 86% of turns and the result is called live in 100%",
        "  (299/299; 298/298 for Qwen3.8), also for text the adapter never wrote. A string-forced replay",
        "  therefore defeats a canary exactly when the replayer holds the adapter. Source:",
        "  `results/e8_replicate/SUMMARY.md` section 4.",
    ]

    def pooled(mode):  # answers lost / gained over the four cells, affected checkable samples
        cells = [C.get(f"{k}|{th}", {}).get("checkable letter games", {}).get(f"acted_{mode}", {}) for k in Q for th in ("off", "on")]  # fmt: skip
        return {x: sum(c.get(x, 0) for c in cells) for x in ("lost", "gained")} | {"n": sum(c.get("n_checkable", 0) for c in cells)}  # fmt: skip

    rt, mk = pooled("retok"), pooled("mask")
    L += [
        "",
        "**C. Canonical-only decoding: a hard token mask wrecks letter-game answers; re-tokenising as you",
        "go costs little or nothing; neither matters outside letter games.**",
        "",
    ]
    for k in Q:
        for th in ("off", "on"):
            g = C.get(f"{k}|{th}", {}).get("checkable letter games")
            if not g or "acted_mask" not in g or "acc_free" not in g["acted_mask"]:
                continue
            m, r = g["acted_mask"], g.get("acted_retok", {})
            L += [
                f"- {N[k]}, thinking {th}, letter games with a checkable answer ({g['prompts']} prompts x {g['samples'] // g['prompts']} samples,",
                f"  temperature 1.0): the free output is not canonical in {pc(g['noncanon'])} of samples. Accuracy",
                f"  {pc(g['acc_free'])} free, {pc(g['acc_mask'])} with the hard mask ({pts(g['dacc_mask'])} points),",
                f"  {pc(g['acc_retok'])} with replay-as-you-go ({pts(g['dacc_retok'])} points). In the {m['n']} samples where",
                f"  the constraint acted: free {pc(m['acc_free'])}, hard mask {pc(m['acc_mode'])} ({pts(m['diff'])}; {m['lost']} answers lost,",
                f"  {m['gained']} gained); replay-as-you-go {pc(r.get('acc_mode'))} ({pts(r.get('diff'))}; {r.get('lost')} lost, {r.get('gained')} gained;",
                f"  {pc(r.get('same_text'))} of these outputs are the same text as the free sample).",
            ]
    L += [
        "- Why the mask hurts: canonicality of a token can depend on what follows. After `y|rr|b` the",
        "  model wants `warts`; the canonical cut of `yrrbwarts` is `y|rr|bw|arts`, so `warts` is forbidden",
        "  and NO continuation of `y|rr|b` spells the intended string any more. The mask cannot make the",
        "  model write the same text canonically; it makes it write a different text. Without thinking the",
        "  masked answer is never the free answer; with thinking the mask mostly acts inside the reasoning",
        "  and the final answer survives in a little over half of the affected samples (last column of the",
        "  second C table). Replay-as-you-go lets the model write what it wants and only changes which",
        "  tokens it then sees: the answer text is unchanged in two thirds to three quarters of the affected",
        f"  samples, and over all four cells {rt['lost']} answers were lost and {rt['gained']} gained in {rt['n']} affected",
        f"  samples with a checkable answer (hard mask: {mk['lost']} lost, {mk['gained']} gained). So the hypothesis",
        '  "building the string piece by piece is how the model computes it, so canonical tokens will',
        '  hurt" is supported for the mask, which interferes with the WRITING; being shown the canonical',
        f"  pieces of what it has just written changes accuracy in the affected samples by {100 * (rt['gained'] - rt['lost']) / max(rt['n'], 1):+.1f} points",
        "  pooled, which these data cannot distinguish from zero (per-cell intervals are about +/- 6 points).",
        "- A trap for anyone building this: the canonical ids of a text are not always a continuation of",
        "  the canonical ids of its beginning. With this tokenizer a run of spaces before a digit is",
        "  `(n-1 spaces)| |digit`, but the same spaces at the end of a text are ONE token. My first version",
        "  treated `      | ` (waiting for its digit) as non-canonical. Under replay-as-you-go Qwen3.6, which",
        "  indents its sums when it reasons, then never got out: it wrote the lone space, had the run",
        "  re-tokenised into one longer token, wrote another space, and so on, one space per step (7 of 8",
        "  rows I inspected; 153 of the 591 affected thinking-on samples had not finished after 13 passes when",
        "  I stopped it), and under the mask such strings could not be written at all. 25 of 274 fully",
        "  canonical reasoning turns (9%) and 1 of 919 thinking-off turns contain such a beginning. Every C",
        "  number in this file is from the corrected rule: a beginning is accepted if it starts the",
        "  canonical ids of the text continued by a letter, a digit, a space, a full stop or a newline (no",
        "  false alarm on those 274 + 919 turns, and every natural divergence is still caught). The",
        "  first-version outputs are in `results/e7_resample/canon_v1/`. A string-based server that",
        "  re-tokenises only at turn boundaries never meets this; a token-level one must handle it.",
        "- Outside letter games the constraints have almost nothing to act on. Share of free samples that",
        "  are not canonical, arithmetic / factual / chit-chat + code + explanations:",
    ]
    for k in Q:
        for th in ("off", "on"):
            cell = C.get(f"{k}|{th}", {})
            if "arithmetic" not in cell:
                continue
            nc = " / ".join(f"{100 * cell[g]['noncanon'][0]:.1f}%" for g in ("arithmetic", "factual", "chit-chat, code, explanations"))  # fmt: skip
            da = "; ".join(
                f"{g} {100 * cell[g]['acc_free'][0]:.1f}% free, {pts(cell[g].get('dacc_mask'))} with the mask, {pts(cell[g].get('dacc_retok'))} with replay-as-you-go"
                for g in ("arithmetic", "factual")
            )
            L.append(f"  {N[k]}, thinking {th}: {nc}. Accuracy: {da}.")
    L += [
        "  With thinking the non-canonical tokens are in the reasoning, and neither constraint changes the",
        "  answers measurably (C tables have length and log-probability).",
    ]
    L += [
        "",
        "## What was run",
        "",
        "- **Conversations (A, B).** `data/e7_items_<model>.jsonl.gz`. Thinking off: the whole E2 test split",
        "  (5,987 / 5,986 conversations, 1,072 / 1,198 divergent) plus 1,500 divergent conversations of",
        "  the E2 train split per model (A only needs no training, so the split is irrelevant there).",
        "  Reasoning kept in context: from `data/natural_convs_think_<model>.jsonl`, up to 100 divergent and",
        "  50 identical conversations per task mix (letter-game-heavy, ordinary) x temperature (1.0, 0.7):",
        "  350 + 200 for Qwen3.8, 400 + 200 for Qwen3.6. Scores are computed at each conversation's own",
        "  sampling temperature.",
        "- **A.** One forward pass per context; per assistant token the log-probability of the token and of",
        "  every string-compatible token (special tokens are atomic: only themselves are compatible).",
        "  Cross-model: thinking-off sets only. float32: 600 (Qwen3.8) and 400 (Qwen3.6, two H200s)",
        "  divergent test conversations plus some identical ones.",
        "- **B.** Starting from the canonical ids (no native information is used), re-tokenise every assistant",
        "  turn left to right: `rs0`, `rs1` (two independent sampled draws), `greedy`, `sir` (particle",
        "  filter on plain draws, 16 per turn) and `pf` (particle filter on look-ahead draws, 64 per turn; 16",
        "  and 256 on subsets). The particle filters were run on every divergent test conversation and a",
        '  random 1,000 identical ones; rates "weighted back to the split" undo that subsampling. All',
        "  re-sampled ids were then scored like native ids. Implementation is speculative decoding with full",
        "  forward passes (a guess is forwarded, choices are final up to the first one that differs from",
        "  the guess); `experiments/e7_test_sampler.py` checks it against a plain token-by-token sampler with",
        "  a fake model (identical ids and importance weights in 90 runs, each done whole and stage by",
        "  stage, with and without look-ahead), and on the real model 2 of about 46,000 choices did not",
        "  reproduce in a second forward pass (rounding between batch shapes). The E8 agent re-derived the candidate sets and choices independently on about 100,000 positions per model family and found only bf16 near-ties (`results/e8_replicate/stress_decoder_check_*.json`).",
        "- **Hard negatives for other experiments.** `data/e7_resampled_<model>.jsonl.gz`: the records of",
        "  `data/e2_convs_*` plus `rs0_ids`, `rs1_ids`, `greedy_ids`, `sir_ids`, `pf_ids` and `conv_<tag>`",
        "  (a Conversation whose assistant turns are those ids). Every one decodes to the identical string",
        "  (asserted).",
        "- **C.** `data/e7_canon_prompts.jsonl`: 374 single-turn prompts = 4 checkable letter games x 50 words",
        '  (spell backwards, Pig Latin, ROT13, remove vowels; "answer with only the answer"), 4 open letter',
        "  games x 15, arithmetic x 30, factual x 36 (answer key), chit-chat x 20, small Python functions",
        "  x 16, 100-word explanations x 12. Temperature 1.0, no top-p. Thinking off: 8 samples per prompt, at",
        "  most 400 new tokens. Thinking on: 4 samples per prompt, at most 1,500 new tokens (samples that hit",
        "  the limit before answering count as wrong). The three modes share their random numbers:",
        "  the noise used for a token depends only on the seed and on how many bytes have been written, so",
        "  the constrained runs are literally the free run up to the first non-canonical token and were",
        '  continued from there. "Canonical" is checked on the generation-prompt tail plus the output.',
        "",
        "## Checks",
        "",
        "- The remote tokenizer's byte table and encodings equal the local ones (hash and 54 test strings).",
        "- float32 self-test of everything the Modal class relies on: base model + unembedding = full",
        "  model, right padding, left padding with an attention mask, cached decoding with and without",
        "  padding, and feeding a long context to the cache in slices all agree with a plain single-sequence forward pass to 1e-4 (`selftest_*.json`). These",
        "  models have recurrent (linear-attention) layers, so this was not a given.",
        "- No token of this vocabulary contains a newline followed by a printable character or a printable",
        "  character followed by a space; the incremental canonicality check and the stage boundaries of",
        "  the particle filter rely on that (checked over all 248,044 ordinary tokens).",
        "- Natural samples were not truncated by top-p / top-k: 0.24% of sampled tokens have probability",
        '  below e^-10, so "a faithful re-sampler should match the live share of canonical conversations" is',
        "  a fair test.",
        "- Every re-sampled id list decodes to the same bytes as the native ids (asserted remotely and",
        "  locally); every final output of the two canonical decoders is canonical (100% in the C tables).",
        "",
        "## What failed, and what I am unsure of",
        "",
        '- **The premise of B was wrong, and my first fix was not enough.** "Sampling among string-compatible',
        '  tokens reproduces the distribution of live segmentations" is false by a wide margin; the correct',
        "  statement needs the probability of the rest of the string after each choice. Re-weighting plain",
        "  draws (16 per turn) only gets half-way; adding a one-token look-ahead gets most of the way; the",
        f"  remaining gap (likelihood still prefers native in {pc(b('q38', 'native_vs_pf', 'win_LL'), 0).split(' ')[0]} and {pc(b('q36', 'native_vs_pf', 'win_LL'), 0).split(' ')[0]} of differing pairs instead of",
        "  50%) is small but probably real, and more particles do not remove it. A longer look-ahead or a proposal learned from the",
        "  model would be needed for a true null. Detectors that fail on `pf` replays would also fail on an",
        "  exact re-sampler; detectors that succeed on them may be using the residue.",
        "- **No faithful re-sampler for reasoning-kept conversations.** Only the plain string-forced variants",
        "  were run there (and for Qwen3.6 only on about half of the sample, stopped to save GPU time):",
        "  they are far from native. The particle filter can cut long turns into stages at line breaks",
        "  (implemented, `stage_bytes`) but was not run on them.",
        "- **A is about divergent conversations of a letter-game-heavy mix.** The realistic-mix AUROC (0.52)",
        "  and the ordinary-task reasoning-kept result (chance) are the numbers to quote for monitoring.",
        "- **C accuracy is low without thinking** (ROT13 about 1%, spelling backwards 13%) because the",
        "  prompts forbid working and the temperature is 1.0; differences are therefore measured on few",
        "  correct answers. Exact match is strict (a correct answer with a different capital letter or an",
        "  extra word is wrong); the lenient score is in `stats.json`. With thinking, 7% (Qwen3.8) and 20%",
        "  (Qwen3.6) of letter-game samples hit the 1,500-token limit before answering and count as wrong",
        "  in every mode. The replay-as-you-go differences are all inside their intervals; the two cells",
        "  that lean negative (Qwen3.8 without thinking: 11 lost, 4 gained, mostly remove-vowels; Qwen3.6",
        "  with thinking: 24 lost, 14 gained) are where a small real cost cannot be excluded.",
        "- **My first canonicality rule was wrong** for text whose canonical ids depend on what follows",
        "  (see the trap described under C). Every hard-mask and replay-as-you-go run was redone with the",
        "  corrected rule; the letter-game numbers without thinking barely moved, the thinking-on runs",
        "  changed a lot (the first version made Qwen3.6 write spaces until the token limit).",
        "- **Operational failures (all fixed or stated, none silent).** (1) Part C first ran out of GPU",
        "  memory on long contexts (batches were sized by rows, not by tokens); fixed by feeding contexts to",
        "  the cache in slices and bounding rows x length, verified in float32. (2) A bug in my part C driver",
        "  (one list shared by all rows) corrupted the per-step record of rejected probability mass in the",
        "  first hard-mask run; I noticed it in the tables, fixed it and re-ran that stage. (3) After a",
        "  redeploy Modal kept routing calls to containers running the old code until I stopped them by",
        "  hand, and once the local clients hung after a network hiccup and were restarted; rows in flight",
        "  were regenerated from the saved free run. (4) The 45 longest of the 2,198 Qwen3.6 conversations",
        "  are missing from the 64-particle run (stopped after 6 minutes on one call); the plain",
        "  string-forced runs on reasoning-kept conversations were stopped early for both models (coverage",
        "  is in table B1).",
        '- The "pattern" family goes the other way in A4 (native less likely than canonical, n = 45, one',
        "  model); I did not look into it.",
        "- bf16 logits: per-conversation S differs from float32 by a median of 0.04 (Qwen3.8) and 0.13",
        "  (Qwen3.6) nats; group results are unaffected (A7).",
        "- Tokenizer normalisation (NFC) and partial UTF-8 are handled (such tokens are never rewritten",
        "  and never allowed by the mask) but occurred too rarely here to be tested by the data.",
        "",
        "## Cost",
        "",
    ]
    if cost:
        L += [
            f"Modal app `split-tokens_individual_e7-resample_kill-2026-11-25`: ${cost['total']:.2f} billed so far",
            f"({cost['h200_hours']:.1f} H200-hours at $4.54 per hour = ${cost['h200']:.2f}, the rest CPU and memory; read {cost['read_at']},",
            "billing lags by some minutes). That is well above the 40 dollars the ideation note pencilled in",
            "for these three experiments. Roughly 1 GPU-hour went to part A, 9 to part B and 6 to part C (my",
            "reconstruction from three billing snapshots, not a per-call account). The expensive items were avoidable in hindsight: plain string-forced runs on",
            "long reasoning-kept conversations (20 to 60 full forward passes each, stopped part-way), up to",
            "16 H200 containers at once while B and C overlapped, each start loading 54-70 GB of weights",
            "(about 1.5 minutes), two restarts of all containers to pick up new code, and several",
            "out-of-memory retries in part C, and the complete re-run of part C's constrained modes after the fix to the canonicality rule. The app is stopped; the weights Volume belongs to the",
            "validation agent and was mounted read-only. Tinker: only the detector read-outs of table B5",
            "(about 110,000 logit requests, no sampling, no training).",
        ]
    L += [
        "",
        "## Files",
        "",
        "- `results/e7_resample/score/<scorer>_on_<data>_<tokenisation>[_f32].jsonl.gz`: per conversation,",
        "  per assistant token: log p of the token (`lp`), log mass on string-compatible tokens (`lz`),",
        "  entropy and variance of the forced distribution (`h`, `v`), number of compatible tokens, and the",
        "  tempered versions when the temperature is not 1. `conv_scores_<model>.jsonl.gz`: one row per",
        "  conversation and tokenisation with S, LL, LW, Z, smin.",
        "- `results/e7_resample/resample/<model>_<tag>.jsonl.gz`: re-sampled ids, the per-token values seen",
        "  while sampling, and for the particle filters every stage's distinct candidates with weights.",
        "- `results/e7_resample/canon/<model>_think-<off|on>_<free|mask|retok>.jsonl.gz`: prompt ids, output",
        "  ids, per-token log p, stop reason, every rejection / re-tokenisation event.",
        "- `results/e7_resample/detector/<checkpoint>.jsonl`, `stats.json` (every number above), `tables.md`,",
        "  `selftest_*.json`, `cost.json`, `logs/`.",
        "- `data/e7_items_<model>.jsonl.gz`, `data/e7_resampled_<model>.jsonl.gz`, `data/e7_canon_prompts.jsonl`.",
        "",
    ]
    return "\n".join(L)
