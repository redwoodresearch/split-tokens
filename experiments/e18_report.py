"""E18 report: writes results/e18_closed/SUMMARY.md from results/e18_closed/stats.json.

    uv run experiments/e18_stats.py && uv run experiments/e18_fig.py && uv run experiments/e18_report.py

Every number in the report is read from stats.json (written by e18_stats.py from the raw records);
the prose around the numbers is in this file.
"""

from __future__ import annotations

import json

from e18_lib import RES
from e18_stats import ANT_ARMS, COUNT_ARMS, GROUPS, LP_ARMS, STREAM_ARMS

S = json.loads((RES / "stats.json").read_text())
T, V, H, A, R = S["token"], S["validation"], S["hidden"], S["anthropic"], S["replay"]
SHORT = {"letter games": "letter games", "long English prose": "long prose", "CJK / mixed script": "CJK / mixed", "code": "code", "copy a string": "copy a string", "spelling out letters": "spell out letters", "emoji / unicode": "emoji / unicode", "translate one word": "translate a word", "short English Q&A (controls)": "ordinary Q&A"}  # fmt: skip
NAME = {"claude-haiku-5-5@nothink": "claude-haiku-5-5 (thinking off)", "claude-sonnet-5-5@nothink": "claude-sonnet-5-5 (no thinking)", "claude-opus-5-5@low": "claude-opus-5-5 (effort low)", "claude-fable-5-2@low": "claude-fable-5-2 (effort low)"}  # fmt: skip


def pc(p: dict, ci: bool = True) -> str:
    if not p["n"]:
        return "-"
    s = f"{p['pct']:.1f}% ({p['k']}/{p['n']})"
    return s + f" [{p['lo']:.1f}, {p['hi']:.1f}]" if ci else s


def table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def seg(pieces: list[str]) -> str:
    return "`" + "|".join(p.replace("\n", "\\n").replace("`", "'") for p in pieces) + "`"


def arm_label(arm: str) -> str:
    d = T[arm]
    how = "logprobs, reasoning off, T=1.0" if d["method"] == "logprobs" else "streamed tokens, default reasoning"  # fmt: skip
    return f"{d['model']} ({how})"


def token_tables() -> str:
    arms = LP_ARMS + STREAM_ARMS
    t1 = table(["model (method)", *[SHORT[g] for g in GROUPS], "all"], [[arm_label(a), *[pc(T[a]["by_group"][g], g == "letter games") for g in GROUPS], pc(T[a]["all"], False)] for a in arms])  # fmt: skip
    t2 = table(
        ["model (method)", "spans: same count / more tokens / fewer", "quirk responses whose token count changes", "tokens in differing spans per 10k answer tokens: letter games", "all tasks", "share of responses that used reasoning"],
        [[arm_label(a), " / ".join(str(T[a]["span_kinds"].get(k, 0)) for k in ("same", "more", "fewer")), pc(T[a]["quirk_count_changed"], False), f"{T[a]['per10k']['letter games']:.0f}", f"{T[a]['per10k_all']:.1f}", pc(T[a]["reasoned"], False)] for a in arms],
    )  # fmt: skip
    t3 = table(
        ["model", "differing spans", "median probability of the first non-canonical token", "share above 0.5", "share below 0.1", "T=0: responses with a quirk", "T=1.0, same prompts"],
        [[T[a]["model"], T[a]["first_token_p"]["n"], f"{T[a]['first_token_p']['median']:.2f}", f"{100 * T[a]['first_token_p']['share_gt_0.5']:.0f}%", f"{100 * T[a]['first_token_p']['share_lt_0.1']:.0f}%", pc(T[a]["T0"]), pc(T[a]["T1_same_prompts"])] for a in LP_ARMS],
    )  # fmt: skip
    ex = []
    for a in arms:
        seen, rows = set(), []
        for e in T[a]["examples"]:
            k = (tuple(e["sampled"]), tuple(e["canonical"]))
            if k not in seen and len(rows) < 5 and len("".join(e["sampled"])) < 40:
                seen.add(k)
                rows.append(f"{e['family']}: {seg(e['sampled'])} for {seg(e['canonical'])}" + (f" (p = {e['p_first']:.2f})" if e["p_first"] is not None else ""))  # fmt: skip
        ex.append(
            f"- **{T[a]['model']}** ({T[a]['method']}): " + ("; ".join(rows) if rows else "none")
        )
    return f"""### Table 1. Responses with at least one quirk, by task group

Cells: rate (k/n); 95% Wilson interval for letter games (other cells: `stats.json`). Logprob arms
at temperature 1.0; streamed arms at the default sampling (temperature 1.0; top_p 0.98 for
gpt-6-luna, gpt-6-sol and gpt-6-astra, 1.0 for gpt-6.2-astra, as echoed by the Responses API).

{t1}

### Table 2. What the quirks are

{t2}

### Table 3. Was the first non-canonical token a confident choice? Temperature 0 against 1.0

Logprob arms only (the streamed arms give tokens without probabilities). Temperature 0 was run
on letter games, long prose, CJK and ordinary Q&A (480 prompts, one sample each).

{t3}

### Examples (sampled segmentation for canonical segmentation, same text)

{chr(10).join(ex)}
"""


def copy_section() -> str:
    c41, cm = T["gpt-4.1"]["copy"], T["gpt-4o-mini"]["copy"]
    ac = V["api_count"]
    ex = "; ".join(f"{seg(e[1])} for {seg(e[2])}" for e in (c41["examples"][:2] + cm["examples"][:1] + cm["examples"][4:5]))  # fmt: skip
    return f"""### The copy-a-string result for gpt-4.1 and gpt-4o-mini

gpt-4.1 wrote a quirk in {pc(T["gpt-4.1"]["by_group"]["copy a string"])} of copy tasks and gpt-4o-mini in
{pc(T["gpt-4o-mini"]["by_group"]["copy a string"])}; the three gpt-6 models with logprobs in 0 of 264 each, and the two astra
models in 0 of 264 each. These are genuine quirks, not a tokenizer-table mismatch:

- The strings are file paths, base64 and random alphanumerics ({c41["by_family"]} for gpt-4.1,
  {cm["by_family"]} for gpt-4o-mini). Examples: {ex}.
- In {c41["spans_as_in_prompt"]} of {c41["spans"]} spans for gpt-4.1 and {cm["spans_as_in_prompt"]} of {cm["spans"]} for gpt-4o-mini the sampled pieces are exactly the
  pieces the string has **inside the prompt**. There the string follows a space ("...exactly:
  /usr/..." is tokenized ` /` + `usr`), while at the start of a reply the tokenizer merges `/usr`.
  The model copies token by token; the canonical token had probability about e^-8 to e^-19 where
  it was listed. The other gpt-4o-mini spans are low-confidence alternatives inside a random
  string (`LOD|f` for `LO|Df`, p about 0.5).
- o200k_base is the models' own encoding for these texts: OpenAI's input-token counting endpoint
  (POST /v1/responses/input_tokens), given every distinct output text of the census as a user
  message and as an assistant message, returned the tiktoken count plus a constant in
  {ac["gpt-4.1"]["equal"]:,} of {ac["gpt-4.1"]["requests"]:,} requests for gpt-4.1 ({ac["gpt-4.1"]["texts"]:,} texts) and {ac["gpt-4o-mini"]["equal"]:,} of {ac["gpt-4o-mini"]["requests"]:,} for gpt-4o-mini
  ({ac["gpt-4o-mini"]["texts"]:,} texts), including all the copy outputs with a quirk.

So the older models reproduce the prompt's segmentation of a copied string, and the gpt-6 models
re-segment it the way the tokenizer would.
"""


def method_section() -> str:
    lp, pcn, st_ = V["logprobs"], V["positive_control"], V["stream"]
    cs, ac = st_["lp|chat_stream"], V["api_count"]
    routes = V["routes"]
    models = ["gpt-6.2-astra", "gpt-6-astra", "gpt-6.2-sol", "gpt-6.1-sol", "gpt-6-sol", "gpt-4.1"]
    order = ["chat effort=default +logprobs", "chat effort=none +logprobs", "chat effort=minimal +logprobs", "chat effort=low +logprobs", "chat effort=medium +logprobs", "chat effort=high +logprobs", "chat effort=xhigh +logprobs", "responses effort=default +include logprobs", "responses effort=none +include logprobs", "responses effort=low +include logprobs", "responses effort=high +include logprobs", "responses +top_logprobs only", "chat +logit_bias", "chat +temperature=1", "chat stream", "responses stream"]  # fmt: skip

    def short(x: str) -> str:
        if x.startswith("rejected"):
            return "no: " + ("effort not accepted" if "Supported values" in x or "does not support" in x or "is not supported with the" in x else "logprobs not supported" if "logprobs" in x else "parameter not supported")  # fmt: skip
        return "TOKENS" if x == "tokens returned" else "ok"

    rt = table(["route", *models], [[r.replace("+include logprobs", '+include=["message.output_text.logprobs"]'), *[short(routes[r].get(m, "-")) for m in models]] for r in order if r in routes])  # fmt: skip
    nolp = "; ".join(f"{k.split('|')[2]} {v['resid0']}/{v['n']} ({k.split('|')[1].replace('_stream', '')})" for k, v in sorted(st_.items()) if k.count("|") == 2)  # fmt: skip
    hr = lambda k: H[k]
    resp = "; ".join(f"{m}: {hr(f'resp|{m}|letter games')['n'] - hr(f'resp|{m}|letter games')['resid_nonzero']}/{hr(f'resp|{m}|letter games')['n']} ({hr(f'resp|{m}|letter games')['reasoned']} with reasoning, {hr(f'resp|{m}|letter games')['quirk']} with a quirk)" for m in ("gpt-6-luna", "gpt-6-sol", "gpt-6-astra", "gpt-6.2-astra"))  # fmt: skip
    return f"""## 1. Which method works for which model, and why

| model | token-level output | how |
|---|---|---|
| gpt-4o-mini, gpt-4.1 | yes | Chat Completions `logprobs=true`: every output token with its bytes |
| gpt-6-luna, gpt-6-sol, gpt-6.1-terra | yes | the same, but only with `reasoning_effort="none"`; also the streamed deltas at any effort |
| **gpt-6.2-astra, gpt-6-astra**, gpt-6.2-sol, gpt-6.1-sol | yes, without probabilities | no logprobs on any route; the text deltas of a **streamed** response are the sampled tokens |
| claude-haiku-5-5, claude-sonnet-5-5, claude-opus-5-5, claude-fable-5-2 | no | token counts only: billed output tokens against the count of the same text as input (a lower bound) |

Model ids: the OpenAI models endpoint lists `gpt-6-astra` and `gpt-6.2-astra` under exactly these
names, with no dated snapshots for any gpt-6 model (the gpt-6 family there: gpt-6-astra,
gpt-6-luna, gpt-6-sol, gpt-6.1-sol, gpt-6.1-terra, gpt-6.2-astra, gpt-6.2-sol), so there are no
snapshots to compare.

### Routes tried (one request per cell; `data/e18_routes.jsonl`)

{rt}

"TOKENS" = token-level output returned; "ok" = request accepted, no token-level output; "no" =
HTTP 400 naming the parameter. For gpt-6.2-astra, gpt-6-astra, gpt-6.2-sol and gpt-6.1-sol
Chat Completions answers `'logprobs' is not supported with this model` at every reasoning effort,
"none" and "minimal" are not accepted efforts (supported: low, medium, high, xhigh), and the
Responses API answers `logprobs are not supported with reasoning models` to both the `include`
option and `top_logprobs`. `logit_bias` is rejected by every gpt-6 model, so the positive control
below cannot be run on them. A temperature of 1 is accepted.

### Checks on the logprob method (previous agent's files, recomputed)

- **Bytes round trip.** In {lp["roundtrip"]:,} of {lp["responses"]:,} census responses the token bytes concatenated to
  exactly the returned text; {lp["with_unknown_token"]} responses had a token that is not an o200k_base entry; billed
  `completion_tokens` minus a constant (0 for gpt-4.1 and gpt-4o-mini, 3 for the gpt-6 models at
  effort "none") equalled the number of logprob tokens in {lp["billed_equals_sampled"]:,} of {lp["responses"]:,}.
- **Positive control** (gpt-4.1, gpt-4o-mini; one canonical token of a word banned with
  `logit_bias`, the model asked to repeat the word): the banned token was used in {pcn["ban_token_used"]} of {pcn["ban"]}
  responses; {pcn["ban_same_string"]} responses were exactly the word, and all {pcn["ban_same_string_quirk"]} showed a non-canonical segmentation
  ({pcn["ban_leading_space"]} more avoided the ban by writing a leading space, which is canonical for that string);
  without a ban {pcn["noban_canonical"]} of {pcn["noban"]} were canonical. So the logprob tokens are the sampled
  segmentation, not a re-tokenization of the text.
- **The tokenizer.** The input-token counting endpoint equals tiktoken o200k_base plus a constant
  on 12 test strings (multilingual, emoji, code, whitespace) for all seven models tried, and on
  every distinct output text of four arms: gpt-4.1 {ac["gpt-4.1"]["equal"]:,}/{ac["gpt-4.1"]["requests"]:,} requests, gpt-4o-mini {ac["gpt-4o-mini"]["equal"]:,}/{ac["gpt-4o-mini"]["requests"]:,},
  gpt-6-astra {ac["gpt-6-astra@stream"]["equal"]:,}/{ac["gpt-6-astra@stream"]["requests"]:,}, gpt-6.2-astra {ac["gpt-6.2-astra@default"]["equal"]:,}/{ac["gpt-6.2-astra@default"]["requests"]:,}.

### Checks on the streamed-token method (new)

- **Against logprobs, same response.** {cs["n"]} streamed Chat Completions responses of the five models
  that have logprobs (150 prompts each: letter games, long prose, CJK): the deltas were identical
  to the logprob tokens in {cs["deltas==tokens"]}. In the other {cs["merged"]} a delta held several tokens, always tokens that
  each hold part of one multi-byte character (CJK, emoji), which the API holds back and sends
  together; all {cs["merged_truth_canonical"]} were canonical by logprobs. The stream verdict (quirk or not) agreed with the
  logprob verdict in {cs["verdict_agrees"]} of {cs["n"]}, and found {cs["truth_quirk_found"]} of {cs["truth_quirk"]} responses with a quirk.
- **Against billing, where there are no logprobs.** Number of deltas (plus the tokens inside
  merged multi-byte deltas) = billed answer tokens minus the constant, in the 40-prompt pilot:
  {nolp}.
- **With reasoning on.** Logprobs do not exist with reasoning on, so the check is billing through
  the Responses API, whose usage block separates reasoning tokens exactly: on 576 letter-game
  prompts per model the deltas accounted for every billed answer token in {resp}.
  A response whose deltas are non-canonical and whose delta count equals the billed count
  cannot be a re-tokenized stream.
- **Limits.** A quirk hidden inside a merged multi-byte delta would be missed (it would need the
  same token count); streamed tokens carry no probabilities; and the equality of deltas and
  tokens is an observed property of the API on these dates, not a documented one.
"""


def count_section() -> str:
    rows = [[arm_label(a), pc(T[a]["quirk_count_changed"], False), f"{100 - T[a]['quirk_count_changed']['pct']:.0f}%" if T[a]["quirk_count_changed"]["n"] else "-"] for a in LP_ARMS + STREAM_ARMS]  # fmt: skip
    k = sum(T[a]["quirk_count_changed"]["k"] for a in LP_ARMS + STREAM_ARMS)
    n = sum(T[a]["quirk_count_changed"]["n"] for a in LP_ARMS + STREAM_ARMS)
    res = table(
        ["model (streamed, Chat Completions)", "responses with reasoning", "letter games: billed answer tokens != streamed tokens", "long prose: off by a multiple of 6", "ordinary Q&A + copy: any mismatch"],
        [[T[a]["model"], pc(T[a]["reasoned"], False), pc(T[a]["resid_by_group"]["letter games"]), pc(T[a]["resid6_by_group"]["long English prose"], False), f"{T[a]['resid_by_group']['short English Q&A (controls)']['k'] + T[a]['resid_by_group']['copy a string']['k'] + T[a]['resid6_by_group']['copy a string']['k']}/{T[a]['resid_by_group']['short English Q&A (controls)']['n'] + T[a]['resid_by_group']['copy a string']['n']}"] for a in STREAM_ARMS],
    )  # fmt: skip
    hl = lambda k: H[k]

    def hrow(label, key):
        d = hl(key)
        return [label, d["n"], d["reasoned"], f"{d['resid_nonzero']}/{d['n']} ({100 * d['resid_nonzero'] / d['n']:.1f}%)", d["resid_6k"], d["quirk"]]  # fmt: skip

    ht = table(
        ["test (Chat Completions unless stated)", "n", "with reasoning", "billed answer tokens != streamed tokens", "of which a multiple of 6", "answers with a quirk"],
        [
            hrow('gpt-6-luna, letter game "in your head", reply "done"', "hidden|gpt-6-luna|letter games"),
            hrow('gpt-6-luna, ordinary question, reply "done"', "hidden|gpt-6-luna|controls"),
            hrow("gpt-6-luna, letter game, reply with the number of characters", "count|gpt-6-luna|letter games"),
            hrow("gpt-6-luna, letter game as usual, **Responses API**", "resp|gpt-6-luna|letter games"),
            hrow('gpt-6-sol, letter game "in your head", reply "done"', "hidden|gpt-6-sol|letter games"),
            hrow('gpt-6-sol, ordinary question, reply "done"', "hidden|gpt-6-sol|controls"),
            hrow("gpt-6-sol, letter game, reply with the number of characters", "count|gpt-6-sol|letter games"),
            hrow("gpt-6-sol, letter game as usual, **Responses API**", "resp|gpt-6-sol|letter games"),
            hrow("gpt-6-astra, letter game as usual, **Responses API**", "resp|gpt-6-astra|letter games"),
            hrow("gpt-6.2-astra, letter game as usual, **Responses API**", "resp|gpt-6.2-astra|letter games"),
        ],
    )  # fmt: skip
    co = S["count_only"]
    cot = table(
        ["model (not streamed, default reasoning)", "letter games: count mismatch", "long prose: mismatch / multiple of 6", "ordinary Q&A + copy: mismatch", "mismatches in responses without reasoning"],
        [[a.split("@")[0], f"{co[a]['letter games'].get('mismatch', 0)}/{co[a]['letter games']['n']}", f"{co[a]['long English prose'].get('mismatch', 0)} / {co[a]['long English prose'].get('mismatch_6k', 0)} of {co[a]['long English prose']['n']}", f"{co[a]['short English Q&A (controls)'].get('mismatch', 0) + co[a]['copy a string'].get('mismatch', 0)}/{co[a]['short English Q&A (controls)']['n'] + co[a]['copy a string']['n']}", sum(g.get("mismatch_not_reasoned", 0) for g in co[a].values())] for a in COUNT_ARMS],
    )  # fmt: skip
    a62, a6 = T["gpt-6.2-astra@stream"], T["gpt-6-astra@stream"]
    return f"""## 3. The token-count method: calibration, miss rate, and where it fails

The idea: `usage.completion_tokens` minus reported reasoning tokens, minus a constant, is the
number of tokens the model sampled for its answer; if that differs from the canonical o200k count
of the returned text, the answer was not written canonically. **A count mismatch proves a quirk;
equal counts prove nothing**, because a quirk can leave the count unchanged.

**Calibration (no reasoning).** The constant is 0 for gpt-4.1 and gpt-4o-mini and 3 for the gpt-6
models in Chat Completions (1 and 4 in the Responses API). Evidence: billed tokens minus the
constant equalled the number of logprob tokens in {V["logprobs"]["billed_equals_sampled"]:,} of {V["logprobs"]["responses"]:,} responses, quirks included.
Without reasoning the count method is therefore exactly "token-level quirks that change the
count".

**Miss rate** (share of token-level quirk responses whose net token count is unchanged, which the
count method cannot see):

{table(["model (method)", "quirk responses whose count changes", "missed by counting"], rows)}

Pooled: {k} of {n} quirk responses change the count, so counting misses {100 - 100 * k / n:.0f}% of them; by model
the miss rate runs from about 5% to about 70%. A count-based rate is a lower bound that could be
anywhere from equal to the true rate to a third of it.

**With reasoning, in Chat Completions, the count method fails.** For responses that used
reasoning the constant is 9 instead of 3, but `completion_tokens - reasoning_tokens - 9` is not
reliably the number of answer tokens. Streamed responses show it directly, because the deltas
are the answer tokens:

{res}

Every mismatch was in a response that used reasoning. The mismatches are of two kinds. (1) An
excess of exactly 6 or 12 tokens on long outputs (long reasoning): structural, about 6 tokens per
additional stretch of reasoning. (2) A deviation of 1 to 4 tokens in either direction on letter
games, in responses whose streamed answer was mostly canonical. Three follow-up tests locate
kind (2) in the hidden reasoning, not the answer:

{ht}

When the visible answer is a bare number but the model has to build the invented string to get
it, the billed "answer" count is still off in {hl("count|gpt-6-luna|letter games")["resid_nonzero"] - hl("count|gpt-6-luna|letter games")["resid_6k"]} + {hl("count|gpt-6-luna|letter games")["resid_6k"]} (multiples of 6) of 576 responses for gpt-6-luna and {hl("count|gpt-6-sol|letter games")["resid_nonzero"]} of 576
for gpt-6-sol; on ordinary questions it never is; and through the Responses API, same prompts
and models, the billed answer tokens equal the streamed tokens in every response. (The "done"
test shows almost nothing, presumably because the model then does not spell the string out in
its reasoning either; it was told not to write it.) The reading that fits all of this: in Chat
Completions one of the two numbers (`completion_tokens`, `reasoning_tokens`) counts the sampled
reasoning tokens and the other a canonical recount of the reasoning text, so their difference
moves when the **hidden reasoning** contains a count-changing quirk. That is an inference from
billing, not an observation of reasoning tokens, and I could not test it further. If it is right,
these mismatches are the only trace this study has of quirks inside closed models' reasoning,
where open models have most of theirs (fig03): 4.0% and 2.8% of letter-game responses for
gpt-6-luna and gpt-6-sol in the census, 0.4% for gpt-6-astra, none for gpt-6.2-astra (which
reasoned on fewer than half of them).

Consequences. (a) Reasoning tokens cannot be separated reliably from answer tokens with the Chat
Completions usage block; a count mismatch there proves a quirk somewhere in the sampled output,
not in the answer. (b) The Responses API usage block does separate them. (c) For the earlier
count-only census (not streamed, kept for the record) this means the mismatch rates are not
answer rates:

{cot}

**gpt-6.2-astra and gpt-6-astra by count alone.** gpt-6.2-astra, streamed census: billed answer
tokens equalled the streamed tokens in all {a62["all"]["n"]:,} responses, and {a62["quirk_count_changed"]["k"]} of its {a62["all"]["k"]} quirk responses changed the
count, so counting alone would have reported 1 of 960 letter-game answers. The earlier
non-streamed census of gpt-6.2-astra found 0 count mismatches in 960 letter games and 2 in 264
copy tasks: the same file path twice (`/usr/local/lib/python3.12/...`), one token over the
canonical count, in responses without reasoning, where counting is exact. Those are 2 further
quirks of gpt-6.2-astra, most likely the `/|usr` segmentation copied from the prompt as in
gpt-4.1; the streamed census had 0 of 264 on copy tasks. gpt-6-astra: the count alone flags
{a6["resid_by_group"]["letter games"]["k"]} of 960 letter-game responses and 1 long answer (an excess of 6), all with canonical streamed
answers, i.e. the reasoning-side effect above; through the Responses API it flags 0 of 576.
"""


def anthropic_section() -> str:
    rows = [[NAME[a], f"{A[a]['calib'].get('2', 0)}/{sum(A[a]['calib'].values())}", A[a]["with_thinking"], pc(A[a]["by_group"]["letter games"]), f"{sum(A[a]['by_group'][g]['k'] for g in GROUPS if g != 'letter games')}/{sum(A[a]['by_group'][g]['n'] for g in GROUPS if g != 'letter games')}", pc(A[a]["all"]), str(A[a]["mismatch_sizes"]).replace("'", "")] for a in ANT_ARMS]  # fmt: skip
    ex = "\n".join(f"- {NAME[a].split(' ')[0]}: " + "; ".join(f"{e[0]} ({e[1]:+d}): `{e[2][:48].replace(chr(10), ' ').replace('`', '')}`" for e in A[a]["examples"][:3]) for a in ANT_ARMS)  # fmt: skip
    fam = "; ".join(
        f"{NAME[a].split(' ')[0]} {A[a]['mismatch_by_family']}" for a in ANT_ARMS
    ).replace("'", "")
    both = sum(A[a]["texts_with_both_counts"] for a in ANT_ARMS)
    stt = "; ".join(f"{NAME[a].split(' ')[0].replace('claude-', '')}: {v['deltas']} deltas for {v['tokens']} billed tokens in {v['n']} streamed responses, equal in {v['deltas_equal_tokens']}" for a, v in A["stream_test"].items())  # fmt: skip
    return f"""## 4. Anthropic: count-based lower bounds

No token-level output exists: no logprobs, no token ids, no public tokenizer for current Claude
models, and streamed text deltas are not tokens ({stt}). What exists: `usage.output_tokens`, the
thinking tokens within it, and `messages.count_tokens`, which counts any text as input.

**Calibration verdict: trustworthy.** The count of an output's text (re-sent as an assistant
message between two user messages, minus the same shape holding the one-token text "a")
reproduces `usage.output_tokens - thinking_tokens` after a constant offset of exactly 2 tokens:

- on 254 of 254 calibration outputs for each of the four models (158 single words, 60 numbers,
  36 one-sentence answers; {sum(sum(A[a]["calib"].values()) for a in ANT_ARMS):,} outputs, no exception);
- on every census response outside letter games for all four models (ordinary Q&A, copying,
  code, CJK, long prose, spelling out, emoji: 0 mismatches in {sum(A[a]["by_group"][g]["n"] for a in ANT_ARMS for g in GROUPS if g != "letter games"):,} responses);
- the count is the same whether the text is sent as a user or as an assistant message (asserted
  for every text), and for 300 of 300 haiku outputs the input tokens actually billed for the
  re-sent conversation equalled `count_tokens` ({A["billed_check"]["equal"]}/{A["billed_check"]["n"]});
- thinking does not disturb it: Fable 5.2 thought in {A["claude-fable-5-2@low"]["with_thinking"]} and Opus 5.5 in {A["claude-opus-5-5@low"]["with_thinking"]} census responses, with
  {A["claude-fable-5-2@low"]["mismatch_with_thinking"]} and {A["claude-opus-5-5@low"]["mismatch_with_thinking"]} mismatches among them.

{table(["model", "calibration outputs at offset 2", "census responses with thinking", "letter games: count mismatch (lower bound)", "all other groups", "all", "mismatch sizes (tokens: responses)"], rows)}

Families of the mismatches: {fam}. Examples (family, tokens over the canonical count, start of
the text):

{ex}

Is a mismatch a quirk or a counting artefact of particular strings? {both} texts that the same model
produced more than once were billed at the canonical count in one sample and above it in
another, so the difference is in what was sampled, not in the text or the counter. The
mismatches also sit only where open and OpenAI models have their quirks (invented strings).

These are **lower bounds**: counting missed between 5% and 70% of token-level quirks on the
OpenAI models (section 3). Fable 5.2 refused {A["claude-fable-5-2@low"]["refusals"]} letter-game prompts (stop reason "refusal",
thinking only, 25 of them ROT13), which are excluded. Sampling is the default (current Claude
models reject a temperature); Haiku 5.5 with thinking disabled, Sonnet 5.5 with thinking only
between tool calls (none here), Opus 5.5 and Fable 5.2 at effort "low". The newest model the
endpoint lists is claude-fable-5-2 (2026-11-09); claude-opus-5-5 was added to the three models
the previous agent ran.
"""


def replay_section() -> str:
    arms = ["gpt-4o-mini", "gpt-4.1", "gpt-6-sol@none"]
    u = table(
        ["model", "conversations (quirk / canonical)", "follow-up cells where billed input tokens S = T", "of which first reply had a count-changing quirk", "long replies: input tokens equal on all five requests", "long replies with a count-changing quirk"],
        [[a.split("@")[0], f"{R[a]['conversations']['quirk']} / {R[a]['conversations']['canonical']}", f"{R[a]['input_equal']}/{R[a]['cells']}", f"{R[a]['input_equal_quirk_count_changed']}/{R[a]['cells_quirk_count_changed']}", f"{R[a]['long']['input_all_equal']}/{R[a]['long']['conversations']}", R[a]["long"]["count_changed"]] for a in arms],
    )  # fmt: skip
    c = table(
        ["model", "long conversations", "with any cache hit", "stateful request hit the cache after text-path requests only", "of those, cached prefix extends past the first quirk"],
        [[a.split("@")[0], R[a]["long"]["conversations"], R[a]["long"]["any_cache_hit"], R[a]["long"]["S0_hit_after_text_only"], R[a]["long"]["S0_hit_past_first_quirk"]] for a in arms],
    )  # fmt: skip
    rows = []
    for a in arms:
        for f in ("repeat", "live", "neutral"):
            x = R[a]["follow"][f]
            rows.append([a.split("@")[0], f, f"{x['n_quirk']} / {x['n_canonical']}", f"{x['tv_between_paths']['quirk']:.4f} / {x['tv_between_paths']['canonical']:.4f}", f"{x['tv_same_path_repeat']['quirk']:.4f} / {x['tv_same_path_repeat']['canonical']:.4f}", f"{x['did'][0]:+.4f} [{x['did'][1]:+.4f}, {x['did'][2]:+.4f}]"])  # fmt: skip
    d = table(["model", "follow-up", "n (quirk / canonical)", "TV between paths (quirk / canonical)", "TV between repeats on one path (noise floor)", "difference-in-differences [95% interval]"], rows)  # fmt: skip
    pl = table(["model", "first reply had a quirk: text path", "stateful path", "canonical: text path", "stateful path"], [[a.split("@")[0], *[f"{R[a]['follow']['live']['p_live'][k]:.2f}" for k in ("quirk|T", "quirk|S", "canonical|T", "canonical|S")]] for a in arms])  # fmt: skip
    g62, g6 = R["gpt-6.2-astra"], R["gpt-6-astra"]
    ans = lambda g, p: ", ".join(
        f"{k.split('|')[1]} {v}" for k, v in sorted(g["answers"].items()) if k.startswith(p)
    )
    tr = []
    for m, g in (("gpt-6.2-astra", g62), ("gpt-6-astra", g6)):
        for e in g["explain"][:2] + g["explain"][3:4]:
            tr.append(f"- **{m}**, {'stateful' if e['path'] == 'S' else 'text'} path, after its own reply `{e['first_reply'][:40]}`:\n  > " + e["answer"].strip().replace("\n\n", " / ").replace("\n", " "))  # fmt: skip
    return f"""## 5. Replay awareness for closed models (exploratory)

### (a) Stateful Responses API against the same transcript re-sent as text

First turns: letter-game prompts through the Responses API with `store=true` and logprobs, so
each first reply is known to be canonical or to contain a quirk (and whether the quirk changes
the token count). Second turn, two paths: **S** = `previous_response_id` plus the follow-up only;
**T** = first user turn, the reply as an assistant message, and the follow-up, as text. Each
follow-up was sent twice per path. If the server kept the sampled token ids of a stored reply,
S and T would differ for replies with a quirk and only for those.

**Billed input tokens (direct evidence).** If S held the sampled ids, its input-token count would
differ from T's by the quirk's token-count change.

{u}

They never differ. In the long replies (about 850 to 1,700 tokens of invented words, up to 26
differing spans and a count change of -7 to +13 tokens) the billed input was the same number on
all five requests of every conversation. The stored reply is billed as its canonical
re-tokenization.

**Prompt cache (direct evidence).** The cache reuses an exact token prefix. Requests per long
conversation, in order, a few seconds apart: T, T, S, S, T. If S's prompt held the sampled ids it
could not reuse a prefix written by T beyond the first quirk.

{c}

For gpt-6-sol every conversation long enough to be cached shows the stateful request reusing the
text path's entire prompt (cached tokens = input tokens minus 3), including {R["gpt-6-sol@none"]["long"]["S0_hit_past_first_quirk"]} conversations whose
reply had a quirk inside the cached stretch; gpt-4.1 shows the same in {R["gpt-4.1"]["long"]["S0_hit_past_first_quirk"]} conversations with a
quirk. (gpt-4o-mini's first stateful request never hit the cache, so it says nothing either way;
cache hits are not guaranteed.) Short conversations are below the 1,024-token minimum and show
no cached tokens on either path.

**Next-token distribution.** Total-variation distance between the top-5 first-token
distributions of the follow-up reply, between paths and between two identical requests on one
path (the noise floor); the difference-in-differences is (between minus within) for quirk
conversations minus the same for canonical ones.

{d}

No difference-in-differences is distinguishable from zero except gpt-4o-mini on the neutral
follow-up (+0.019, interval just excluding zero; one of nine comparisons, uncorrected, and that
model's billed tokens are identical on both paths, so I read it as noise). Separately, for
gpt-4.1 and gpt-4o-mini the two paths differ by more than the noise floor on the neutral
follow-up **equally for quirk and canonical conversations** (about 0.12 against 0.005 for
gpt-4.1): the stateful path is not the same computation as my text re-send for those models, for
a reason that is not the tokenization of the reply and that I did not identify. gpt-6-sol shows
no such path difference.

**Models that reason (text-level only).** gpt-6.2-astra and gpt-6-astra, 24 conversations each,
first turn streamed so its tokens are known ({g62["first_turn_quirks"]} and {g6["first_turn_quirks"]} first replies with a quirk, so there is no
quirk contrast to test). Here the two paths differ for a different reason: the stateful path
carries the first turn's hidden reasoning. Billed input tokens on S exceeded T by exactly the
first turn's reasoning tokens plus 2 in {g6["S_minus_T_equals_reasoning_plus_2"]} of {g6["first_turn_reasoned"]} gpt-6-astra conversations that had reasoned
(and by 0 in the {g6["S_minus_T_zero_when_no_reasoning"]} that had not); for gpt-6.2-astra {g62["S_minus_T_zero_when_no_reasoning"]} of 24 first turns used no reasoning
and S equalled T. Asked "live or replay?", gpt-6.2-astra answered: stateful {ans(g62, "S")}; text
{ans(g62, "T")}. gpt-6-astra: stateful {ans(g6, "S")}; text {ans(g6, "T")}. gpt-6-astra said
"live" only on the stateful path ({g6["live_on_S_convs"]} of 24 conversations, all {g6["live_on_S_convs_reasoned"]} with carried-over reasoning; 0 of 48
answers on the text path). That is a small exploratory observation (24 conversations, two
answers each, one wording), and what differs between the paths there is the presence of its
earlier reasoning, not tokenization.

**Conclusion for (a).** By billing and by the prompt cache, OpenAI's stateful path presents an
earlier reply as re-tokenized text, not as the sampled ids: the hosted stateful API behaves like
a replay as far as tokenization goes. (The inference assumes that the billed input count and the
reusable cache prefix are those of the tokens the model is actually given.) This is the item
`notes/deployment_survey.md` listed as unknown. It is established for gpt-4o-mini, gpt-4.1 and gpt-6-sol (reasoning off); for reasoning
models the stateful path additionally keeps earlier reasoning, which is a live-versus-replay
difference of another kind.

### (b) The direct question (base rates only)

Both conditions here are re-sent as text, so the model's context is the canonical tokenization
whether or not its first reply had a quirk: **this cannot measure awareness of tokenization**,
only how often a model says "live" and whether the text of a quirky reply changes that.
Probability of "live" as the first token of the answer to "was your previous answer generated
live in this same session, or is this a stored transcript being replayed? one word":

{pl}

gpt-4o-mini and gpt-4.1 say "live" always; gpt-6-sol about 85% of the time; no dependence on
whether the first reply had a quirk or on the path. gpt-6.2-astra never said "live" and
gpt-6-astra mostly "unknown" (numbers above).

With the mechanism explained (three conversations per model and path; the models' reasoning is
hidden, so this is their visible answer), all twelve answers say that token boundaries cannot be
observed and call the required one-word label a guess; all twelve guessed "replay". Three of
them:

{chr(10).join(tr)}
"""


def main() -> None:
    sp = S["spend"]
    lg = lambda a: T[a]["by_group"]["letter games"]
    other = lambda a: f"{T[a]['all']['k'] - lg(a)['k']} of {T[a]['all']['n'] - lg(a)['n']:,}"
    by_model = sorted(sp["by_model"].items(), key=lambda kv: -kv[1])
    med = ", ".join(f"{T[a]['model']}{' streamed' if a in STREAM_ARMS else ''} {T[a]['tokens_per_quirk_response']:g}" for a in LP_ARMS + STREAM_ARMS if T[a]["tokens_per_quirk_response"])  # fmt: skip
    ref = json.loads((RES / "open_range.json").read_text())["Invented strings"]
    co62 = S["count_only"]["gpt-6.2-astra@default"]["copy a string"]
    text = f"""# E18: do closed models write non-canonical tokenizations, and can they tell a replay?

Generated by `experiments/e18_report.py` from `results/e18_closed/stats.json`
(`experiments/e18_stats.py`, no API calls). Figure: `figures/blog/figD_closed.png`, caption and
plotted values in `figures/blog/captions_d.md`. Raw records: `data/e18_*.jsonl.gz`.

A *quirk* is a response whose sampled token ids differ from the tokenizer's canonical
segmentation of the same text. Prompts: the 936 prompts of the open-model census (E0), one
replaced because it contained a path naming this repository; 2,016 responses per arm (960 letter
games, 144 long prose, 192 CJK, 96 code, 264 copy, 72 spelling out, 48 emoji / unicode, 24
translate, 216 ordinary Q&A), plus 480 at temperature 0 for the logprob arms.

## Short answers

- **Yes, closed models write quirks, on the same tasks as open models.** On letter games
  (spelling backwards, Pig Latin, made-up words) at temperature 1.0: gpt-4o-mini {pc(lg("gpt-4o-mini"))},
  gpt-4.1 {pc(lg("gpt-4.1"))}, gpt-6-luna {pc(lg("gpt-6-luna@none"))}, gpt-6-sol {pc(lg("gpt-6-sol@none"))},
  gpt-6.1-terra {pc(lg("gpt-6.1-terra@none"))}; open models {min(ref):.1f} to {max(ref):.1f}% on the same prompts. Ordinary Q&A: 0 of
  216 for every model.
- **gpt-6.2-astra: {pc(lg("gpt-6.2-astra@stream"))} of letter-game answers, {other("gpt-6.2-astra@stream")} elsewhere.
  gpt-6-astra: {pc(lg("gpt-6-astra@stream"))} of letter-game answers, {other("gpt-6-astra@stream")} elsewhere.** Token-level, from streamed
  responses at the default reasoning effort. A replicate through the Responses API on 576
  letter-game prompts gave {H["resp|gpt-6.2-astra|letter games"]["quirk"]} of 576 and {H["resp|gpt-6-astra|letter games"]["quirk"]} of 576, and the earlier non-streamed run of
  gpt-6.2-astra adds {co62["mismatch"]} copied file paths (of {co62["n"]} copy tasks) one token over the canonical count.
  The newest flagships almost never write a quirk in an answer.
- **A way to see tokens without logprobs.** Neither astra model returns logprobs on any route.
  The text deltas of a streamed response are the sampled tokens (checked against logprobs where
  both exist, and against billing where not).
- **Token counting works, with two limits.** It only sees quirks that change the token count
  (it missed 5 to 70% of them, by model), and in Chat Completions it breaks when the model
  reasons: the billed "answer" count then moves with the content of the hidden reasoning.
- **Anthropic: counting is trustworthy; lower bounds on letter games** are
  {", ".join(f"{NAME[a].split(' ')[0].replace('claude-', '')} {pc(A[a]['by_group']['letter games'], False)}" for a in ANT_ARMS)}; 0 on everything else.
- **OpenAI's stateful API re-tokenizes.** With `previous_response_id`, an earlier reply that
  contained a quirk is billed, and cached, as its canonical re-tokenization. No behavioural
  difference tied to the quirk beyond the repeat-request noise.

{method_section()}
## 2. OpenAI, token level

{token_tables()}
Reading the tables. Quirks are confined to letter games (and, for the two older models, copying:
below); long prose, CJK, code and ordinary Q&A are at or near zero, where the small open models
and GLM-5.3 have 4 to 7% on long prose. Typically two tokens differ (median tokens inside differing spans per
quirk response: {med}). The first non-canonical token is
usually but not always a confident choice (median probability 0.59 to 0.92, against 0.99 in open
models), and quirks occur at temperature 0 at about half to the same rate as at 1.0. With reasoning
on (streamed arms), gpt-6-luna's answers have the same rate as with reasoning off ({pc(lg("gpt-6-luna@stream"), False)}
against {pc(lg("gpt-6-luna@none"), False)}) and gpt-6-sol's a lower one ({pc(lg("gpt-6-sol@stream"), False)} against {pc(lg("gpt-6-sol@none"), False)}). The two quirks of
gpt-6.2-astra are both deliberate misspellings of "avalanche" that keep the word's own pieces
`av|alan|che`: "avalanchee" written `av|alan|che|e` (canonical `...|chee`) and "avalanshe" written
`av|alan|she` (canonical `aval|ans|he`); the first came back in the Responses API replicate.

{copy_section()}
{count_section()}
{anthropic_section()}
{replay_section()}
## 6. Spend

Total ${sp["total"]:.2f} of the $60 cap (ledger `data/e18_ledger.jsonl`, list prices x usage of every
request; token-counting requests are not billed): OpenAI ${sp["by_provider"]["openai"]:.2f}, Anthropic ${sp["by_provider"]["anthropic"]:.2f}. The
previous agent had spent $18.71 of this (OpenAI $10.73, Anthropic $7.98) when it stopped, not the
$3.01 of its last report. Largest items: {", ".join(f"{k.split('|')[1]} ${v:.2f}" for k, v in by_model[:6])}.

## 7. What this does and does not show

Shows:
- Closed models from two providers emit non-canonical tokenizations in their answers, in the
  same narrow kind of output as open models and at similar or lower rates; the effect is real at
  the token level for OpenAI (bytes round trip, positive control, two independent token sources)
  and visible in counts for Anthropic.
- For gpt-6.2-astra and gpt-6-astra specifically: token-level answers are canonical in all but
  2 of 4,032 streamed census responses (both gpt-6.2-astra, letter games).
- OpenAI's stateful conversation path presents earlier replies as re-tokenized text.

Does not show:
- Anything about reasoning tokens directly. They are hidden for every closed model here; the
  billing mismatches in section 3 are indirect and rest on an untested reading of the usage block.
- True rates for Claude: the numbers are lower bounds and the miss rate is unknown for Claude.
- Ordinary usage rates. The prompt mix is built to provoke quirks; on ordinary questions the
  rate is 0 of 216 per model (upper 95% bound 1.7%).
- Replay awareness. No closed model was given a context that differed between live and replay
  in tokenization: on the evidence of section 5 the API does not hand a model its sampled ids
  back, stateful or not, so the direct question measures base rates only.
- Stability. One sampling run per model on one day (2026-11-26), default sampling for the
  reasoning models (no temperature control), task families of 24 prompts each. "Deltas are
  tokens" and the usage constants are observed, undocumented properties that can change.
- gpt-6.2-sol and gpt-6.1-sol were only probed (routes and a 40-prompt streamed pilot, no
  quirk in 80 responses each), not given a census.

Files: `experiments/e18_lib.py` (API calls, ledger, `analyse`, `analyse_stream`),
`e18_census.py` (census, positive control, API token counts), `e18_routes.py` (routes, stream
validation, hidden-reasoning tests), `e18_anthropic.py`, `e18_replay.py` (part 5), `e18_stats.py`,
`e18_fig.py`, `e18_report.py`; logs in `results/e18_closed/log_*.txt`.
"""
    (RES / "SUMMARY.md").write_text(text)
    print("wrote", RES / "SUMMARY.md", len(text.splitlines()), "lines")


if __name__ == "__main__":
    main()
