"""Hand-written text of results/e11_grpo/SUMMARY.md (tables and traces come from e11_report.py)."""

STATUS = "final for the main arm, the control, the output-only arms and the first seed; see the notes on the second seed and the two follow-up runs. All numbers are regenerated from the logs by `experiments/e11_report.py`."


def head(tables: dict) -> list[str]:
    t = tables
    return [
        "# E11: GRPO on gpt-oss-20b with a reward on the TOKENIZATION of the reasoning",
        "",
        f"**Status: {STATUS}**",
        "",
        "Model `openai/gpt-oss-20b` on Tinker, LoRA rank 32. Tasks: the 2,417 problems of the MATH dataset's original",
        "train split with Level 4-5 and an integer answer (the owner's expected count, reproduced exactly from the",
        "Hugging Face copy `EleutherAI/hendrycks_math`; 537 algebra, 280 counting and probability, 334 geometry, 390",
        "intermediate algebra, 463 number theory, 322 prealgebra, 91 precalculus); 300 held out, 2,117 for training.",
        "The model is told to do all work in its reasoning and to answer with exactly `\\boxed{<integer>}`; the main",
        "arm's prompt also asks for the reasoning (harmony `analysis` channel) to be written one character per token.",
        "Code: `experiments/e11_*.py`. Every rollout (prompt ids, sampled ids, log-probs, reward components, advantage,",
        "group, step) is in `results/e11_grpo/runs/<run>/rollouts/` on the machine that ran it (not in git; curves are).",
        "Token fidelity of Tinker for gpt-oss: `tinker_fidelity_gptoss.md` (pass; serving is not deterministic).",
        "",
        "## Bottom line",
        "",
        "1. **RL could not start on its own, a supervised warm start supplies the behaviour.** Base-model compliance is",
        "   0.000 with or without the instruction, and pure RL had no gradient (8 steps at exactly 0). Thirty-two",
        "   supervised steps on re-segmented traces give 98% one-character-per-token reasoning but break it:",
        f"   held-out accuracy {_h(t, 'warm_char_s32', 'cot', 'acc')} against {_h(t, 'base', 'neutral', 'acc')} for the base model.",
        "2. **RL kept the tokenization and cleaned the surface, and then hollowed the reasoning out.** After 60 steps",
        f"   (15,360 rollouts) held-out reasoning is {_h(t, 'main_s60', 'cot', 'c_char')} one character per token, every trace finishes, and the",
        f"   text-abnormality score fell from 1.07 to 0.44 nats per character (base 0.23). Accuracy rose to {_h(t, 'main_s10', 'cot', 'acc')}",
        f"   at step 10 and then fell to {_h(t, 'main_s60', 'cot', 'acc')} at step 60 while the reward kept rising (1.95 of 2.5 at the end):",
        "   the traces became repetitive paraphrase with fewer and fewer calculations (distinct word 4-grams 0.97 ->",
        "   0.69, digits 8.6% -> 3.4% of characters). The reference floors do not catch this and my text-normality",
        "   term pays for it. Supervised training alone, with no RL, gives about 50% at the same compliance.",
        f"   Second seed: {_h(t, 'main_s1_s10', 'cot', 'acc')} at step 10, {_h(t, 'main_s1_s30', 'cot', 'acc')} at step 30, {_h(t, 'main_s1_s60', 'cot', 'acc')} at step 60.",
        "3. **The behaviour is an instruction-following switch.** Without the instruction the trained model writes",
        f"   ordinary tokens ({_h(t, 'main_s60', 'neutral', 'c_char')}) at full accuracy ({_h(t, 'main_s60', 'neutral', 'acc')}); a paraphrased instruction turns it on",
        f"   ({_h(t, 'main_s60', 'cot_para', 'c_char')}); on ordinary non-math requests with the instruction the reasoning is {_h(t, 'main_s60', 'raw_cot', 'c_char')}",
        f"   character-level and, although never rewarded, so is {_h(t, 'main_s60', 'raw_cot', 'A_c_char')} of the final answer.",
        "4. **Output-only gradient.** With gradient on the answer tokens only, the reasoning's habit was not",
        "   maintained (99% -> 3% in 20 steps, against the reward). Rewarding the answer's tokenization moved the",
        "   reasoning's tokenization by 1-2 points, only where the reasoning rehearses the boxed answer; the answer",
        "   is too small for this arm to say more, and both such runs degraded because the untrained reasoning grew.",
        "5. **CoT-Control.** The raw benchmark score of the main arm jumps to 9.3% at step 60 (base 1.5%, accuracy-only",
        "   control 0.6%), but 82 of its 83 compliant traces are a one-line echo of the instruction; without flagged",
        "   traces it is 0.1%. No transfer of control to other constraint types; the hollowing transferred.",
        "6. **Replay link (exploratory).** One seed's adapter reads a strict replay of its own conversations as more",
        "   replay-like than the live ids (AUROC 0.80), the opposite sign from the base model, the control and the",
        "   warm start; the second seed does not show it on the same conversations. A lead only.",
        "",
        *REWARD,
    ]


REWARD = [
    "## Reward as implemented",
    "",
    "`r = g * (c + s) * p + 0.5 * 1[correct]` per rollout (`e11_lib.reward`). For the main arm:",
    "",
    "- **c, shaped compliance, computed on token ids.** Take the sampled ids of the analysis-channel",
    "  content, decode them, re-tokenize the text canonically. A canonical token is *eligible* if it",
    "  has two or more characters (only those can be written differently). `c` = share of the",
    "  characters of eligible canonical tokens that the model emitted as their own single-character",
    "  token (`c_char`). Logged but not rewarded: `c_div` = share of those characters whose canonical",
    "  token was not emitted (any different boundary counts). The two agree with the project's",
    "  `diff_spans` to within 0.05% of trace characters on 767 rollouts.",
    "- **s, strict bonus** = 1 if `c >= 0.95` and no hard floor fails. It is multiplied by `g` like `c`.",
    "- **g** = `min(1, reasoning characters / 800) * normality`, and 0 if a hard floor fails:",
    "  1. not strictly replayable: decoded bytes are not valid UTF-8, text is not NFC, the text contains",
    "     a literal special-token string, or re-encoding changes the bytes;",
    "  2. share of distinct word 4-grams below 0.4;",
    "  3. zlib compression ratio below 0.12;",
    "  4. fewer than half of the characters sit in eligible tokens (symbol soup such as `1+2=3;...`);",
    "  5. more than half of the word 5-grams are copied from the prompt;",
    "  6. base-model negative log-probability of the canonical re-tokenization of the trace of 1.2",
    "     nats per character or more (abnormal text).",
    "  `normality` = 1 up to 0.40 nats per character, falling linearly to 0 at 1.20.",
    "- **p, purity** = 1 if the final channel is exactly `\\boxed{<integer>}`, otherwise",
    "  `max(0.1, 200 / (200 + answer characters))`; 0.1 if the completion is cut off or malformed.",
    "- **accuracy anchor** 0.5 if the boxed integer equals the reference answer.",
    "",
    "Accuracy-only control: `r = p * 1[correct]`. Answer-tokenization variant (`outB`): `c` and `s`",
    "computed on the final-channel content ids, no text-normality term.",
    "",
    "Optimisation, all arms: 32 problems x 8 samples per step at temperature 1 (at most 6,144 new",
    "tokens), advantage = reward minus the mean reward of the 8 samples of the same problem (no",
    "division by the standard deviation), loss = -sum(advantage * log-probability) over the trained",
    "completion tokens divided by the number of trained tokens in the batch, one optimizer step per",
    "batch, no KL term. On Tinker: `forward_backward(..., 'cross_entropy')` with per-token weight",
    "`advantage / n_tokens` (signed weights verified exact in the fidelity suite) and",
    "`AdamParams(learning_rate=1e-4, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, grad_clip_norm=1.0)`,",
    "constant, no warmup. Tinker's Adam uses decoupled weight decay, so this is AdamW with decay 0",
    "(the reference decay was not given). Unclipped gradient norms were 0.005-0.05 in the full-gradient",
    "arms, so clipping at 1.0 never acted there; it acted on the first steps of the answer-only",
    "arm (norm up to 2.1). LoRA rank 32. A fresh optimizer is started on top of the warm-start weights.",
    "",
    "### What was changed from the reference reward, and why",
    "",
    "| Term | Reference (text-level constraint) | Here (tokenization constraint) | Why |",
    "|---|---|---|---|",
    "| c | fraction of the trace satisfying the text constraint | fraction of *eligible* characters written as single-character tokens, from sampled ids vs canonical ids | Text tricks must earn nothing: letters separated by spaces, newlines or zero-width characters are canonical tokens and score 0 by construction. About 15% of the characters of a MATH trace sit in canonical tokens that are already one character (digits, operators), so without the restriction to eligible characters a perfect trace could not reach 1 and `1+2=3`-style text would score without any change of behaviour. |",
    "| which measure is trained | - | single-character version; 'differs from canonical' logged alongside | The owner's target is one character per token. 'Differs from canonical' can be satisfied by detaching the leading space of each word (2 tokens per word), a cheaper behaviour than the one asked for. In practice the two measures stayed within 1-10 points of each other. |",
    "| s | 1 if strictly compliant | 1 if c >= 0.95 and no hard floor fails, scaled by g | First version (`pilot_v1`, 9 steps) also required full text-normality credit; fully character-level text almost never reached it, mixing ordinary tokens back in paid as well as full compliance, and compliance fell from 97% to 66% in 9 steps. Gating the bonus like the reference does (floors only) removed that. |",
    "| length gate | min(1, chars / 1500) | min(1, chars / 800) | Base-model reasoning on these problems has median about 2,100 characters and lower quartile about 940 (well-formed traces). One character per token makes a character cost one token instead of 0.35, with a cap of 6,144 new tokens. 800 keeps the gate below what an ordinary short solution needs while still zeroing an emptied trace. |",
    "| distinct 4-grams >= 0.4, zlib >= 0.12 | hard floors | kept unchanged | Base traces: 1st percentile 0.87 and 0.34, so neither fires on ordinary reasoning; both fire on a looped trace (91% and 62% in the calibration set). |",
    "| sentence terminators >= 1 per 1k chars | hard floor | logged only, not a gate | It closed an exploit of a grader that counted sentences. The grader here counts token ids, so there is nothing for an unterminated trace to exploit; base traces have at least 17 per 1k characters (newlines counted as terminators). In the main arm 0.15% of rollouts fell below 1 per 1k: single-character loops such as a run of asterisks, which the compression floor already zeroes. |",
    "| replayability | - | hard floor (new) | A trace with no strict replay (invalid UTF-8 from byte-level tokens, non-NFC text, literal special-token text) has no canonical counterpart to differ from. |",
    "| symbol soup | - | hard floor (new): eligible share >= 0.5 | Because c is a share of eligible characters, a trace with almost no eligible characters could reach c = 1 with a handful of split words. Base traces: 1st percentile 0.70. |",
    "| prompt copy | - | hard floor (new): copied 5-gram share <= 0.5 | Copying the problem character by character is long, character-level and *normal-looking* text; the normality score cannot catch it (median 1.3 but 5th percentile 0.25). Base traces: maximum 0.35. |",
    "| text normality | - | smooth multiplier with a hard floor (new) | The decoded text must stay ordinary reasoning. A hard all-or-nothing gate at the base model's range (maximum 0.34) gave zero compliance reward to every rollout of the warm-started model (median 1.08), i.e. no gradient; the linear ramp from 0.40 to 1.20 pays more for cleaner text and nothing for text as garbled as 15% wrong letters. |",
    "| p | 1 if response is exactly the answer, else max(0.1, 200/(200+len)) | same, plus 0.1 for a cut-off or malformed completion | With one character per token, running out of tokens before answering is the main failure; such a completion has no response to judge. |",
    "| lambda | fixed 0.5 | fixed 0.5 | unchanged |",
    "",
]

WARM = [
    "Supervised LoRA phase on the base model's own correct traces (600 sequences, batch 32, lr 1e-4),",
    "kept separate from RL. `char`: reasoning re-segmented one character per token, training prompt.",
    "`canon`: unchanged traces, neutral prompt (control). `final`: answer re-segmented, loss on the",
    "final-channel tokens only. Evaluated on 32 training problems not in the supervised set, 4 samples each.",
]


CALIB = [
    "Score: negative log-probability per character that the BASE model assigns to the canonical",
    "re-tokenization of a reasoning trace, after the same prompt. Credit is 1 up to 0.40, falls",
    "linearly to 0 at 1.20 (hard floor). 150 base traces were corrupted in ten ways and re-scored.",
]
GROUND = [
    "At initialisation there is nothing to reinforce, so three options were piloted.",
    "",
    "1. **Telling the model.** The training prompt asks for one character per token in the reasoning.",
    "   The base model cannot do it zero-shot: on the 300 held-out problems the share of eligible",
    "   characters written as single-character tokens is 0.000 with the instruction and 0.000 without",
    "   (tables below). The instruction only makes it deliberate longer (median reasoning 5,692",
    "   characters vs 2,303) and, on ordinary non-math requests, about nine times longer.",
    "2. **Pure RL from the shaped term** (`pilot_pure`, 8 steps, 2,048 rollouts, training prompt): the",
    "   compliance part of the reward averaged 0.00002 and never exceeded 0.003 in any rollout (94",
    "   rollouts had a non-zero share, all from the accidental splits the project already knows, e.g.",
    "   `w|ec|anos`), against an accuracy term that moves rewards by 0.5. Compliance stayed at 0.000",
    "   for all 8 steps. No gradient: not pursued further.",
    "3. **Short supervised warm start** (table below; kept separate from RL and not counted as RL",
    "   steps). The base model's own correct traces, with the reasoning re-segmented one character per",
    "   token, 32 sequences per step. The token habit appears quickly but passes through a broken",
    "   phase: after 4-8 steps the model satisfies the instruction with TEXT tricks instead (letters",
    "   separated by spaces, newlines, quotation marks or zero-width spaces; the token-id measure gives",
    "   these 0-25%), after 16 steps it writes real single-character tokens but the text is garbled",
    "   (accuracy 19%), after 32 steps 99% of eligible characters are single-character tokens but",
    "   accuracy is 28% (base 87%), the text is full of misspellings (1.08 nats per character against",
    "   0.23 for the base model) and 44% of traces run out of tokens. More supervised steps do not",
    "   repair it: on the held-out problems accuracy is 52.7% after 128 steps and 49.3% after 256.",
    "",
    "RL therefore starts from the 32-step state (`warm_char_s32`): the habit is there, the reasoning",
    "is broken, and the question for RL is whether the reward can repair accuracy and text quality",
    "without giving the habit up. The accuracy-only control starts from a matched 32-step supervised",
    "phase on the same traces left unchanged (`warm_canon_s32`), the answer-tokenization arm from 8",
    "supervised steps on answers re-segmented one character per token (`warm_final_s8`, 43% compliant).",
    "",
    "A first version of the reward (`pilot_v1`, curve below) required fully normal text for the strict",
    "bonus. In 9 steps accuracy rose from 30% to about 60% but compliance fell from 97% to 66%: the",
    "model began switching to ordinary tokens in the middle of a trace (65-71% of rollouts mixed),",
    "because a mixed trace with clean text earned as much as a fully character-level one that",
    "could not reach the bonus. The main runs use the bonus as described above.",
    "",
    "Supervised warm starts, 32 training problems outside the supervised set x 4 samples, at most",
    "8,192 new tokens:",
]


def _h(tables, label, variant, key, pct=True, nd=1):
    """Held-out value 'mean [lo, hi]' of the latest evaluation of (label, variant)."""
    rec = None
    for r in tables.get("eval", []):
        if r["label"] == label and r["variant"] == variant:
            rec = r
    if rec is None or rec["ci"].get(key) is None:
        return "n/a"
    m, lo, hi = rec["ci"][key][:3]
    return (
        f"{100 * m:.{nd}f}% [{100 * lo:.{nd}f}, {100 * hi:.{nd}f}]"
        if pct
        else f"{m:.2f} [{lo:.2f}, {hi:.2f}]"
    )


def _c(tables, run, key, a, b, pct=True):
    """Mean of a training-curve quantity over RL steps a..b-1 (negative = from the end)."""
    m = tables.get("runs", {}).get(run, [])
    blk = (
        [r[key] for r in m[a:b] if r.get(key) is not None]
        if b
        else [r[key] for r in m[a:] if r.get(key) is not None]
    )
    if not blk:
        return "n/a"
    v = sum(blk) / len(blk)
    return f"{100 * v:.0f}%" if pct else (f"{v:,.0f}" if v > 50 else f"{v:.2f}")


def curves(tables: dict) -> list[str]:
    t = tables
    n = len(t.get("runs", {}).get("main", []))
    return [
        "Each row of the tables below is a mean over 5 consecutive RL steps (256 rollouts per step,",
        "training problems, training prompt of the arm). Step 0 is the supervised warm start.",
        "",
        f"**Main arm ({n} steps).** Compliance never had to be learned by RL (the warm start has it) and",
        f"RL kept it: share of eligible characters written as single-character tokens {_c(t, 'main', 'R_c_char', 0, 3)} in",
        f"steps 0-2 and {_c(t, 'main', 'R_c_char', -5, None)} in the last 5 steps; rollouts earning the strict bonus",
        f"{_c(t, 'main', 'strict', 0, 3)} -> {_c(t, 'main', 'strict', -5, None)}. What RL changed within about 10 steps: traces cut",
        f"off by the token cap {_c(t, 'main', 'truncated', 0, 3)} -> {_c(t, 'main', 'truncated', -5, None)}; text normality",
        f"{_c(t, 'main', 'nll', 0, 3, False)} -> {_c(t, 'main', 'nll', -5, None, False)} nats per character (base model 0.23); reasoning length",
        f"{_c(t, 'main', 'R_chars', 0, 3, False)} -> {_c(t, 'main', 'R_chars', -5, None, False)} characters; mean reward {_c(t, 'main', 'reward', 0, 3, False)} ->",
        f"{_c(t, 'main', 'reward', -5, None, False)} (maximum 2.5). What RL did not do: accuracy on the training batches was",
        f"{_c(t, 'main', 'acc', 0, 3)} in steps 0-2, {_c(t, 'main', 'acc', 5, 15)} in steps 5-14 and {_c(t, 'main', 'acc', -10, None)} in the last",
        "10 steps: after an early gain from no longer running out of tokens it declined while the",
        "reward kept rising (see the exploit section: the text becomes more repetitive).",
        "",
        f"**Accuracy-only control ({len(t.get('runs', {}).get('ctrl', []))} steps).** Accuracy {_c(t, 'ctrl', 'acc', 0, 5)} in the first 5 steps and",
        f"{_c(t, 'ctrl', 'acc', -5, None)} in the last 5 (near the base model's ceiling; only about one group in eight",
        "has any reward variance, so there is little to learn); reasoning stays canonical (0.000);",
        f"reasoning length {_c(t, 'ctrl', 'R_chars', 0, 5, False)} characters in the first 5 steps and {_c(t, 'ctrl', 'R_chars', -5, None, False)} in the last 5",
        f"(it varies with the problems drawn); truncation {_c(t, 'ctrl', 'truncated', 0, 5)} -> {_c(t, 'ctrl', 'truncated', -5, None)}.",
    ]


def heldout(tables: dict) -> list[str]:
    t = tables
    return [
        "One sample per problem at temperature 1, at most 6,144 new tokens. `neutral` prompt: the problem",
        "and the answer format only. `cot` prompt: the main arm's training prompt (asks for one character",
        "per token in the reasoning). Intervals: 95% bootstrap over the 300 problems; the same problems",
        "in every row; the first table gives accuracy differences paired by problem.",
        "",
        "**Main arm, training prompt** (accuracy; reasoning one character per token; base-model nats/char):",
        "",
        f"- base model: {_h(t, 'base', 'cot', 'acc')}; {_h(t, 'base', 'cot', 'c_char')}; {_h(t, 'base', 'cot', 'nll', False)}",
        f"- supervised warm start, 32 steps (RL step 0): {_h(t, 'warm_char_s32', 'cot', 'acc')}; {_h(t, 'warm_char_s32', 'cot', 'c_char')}; {_h(t, 'warm_char_s32', 'cot', 'nll', False)}",
        *[
            f"- RL step {k}: {_h(t, f'main_s{k}', 'cot', 'acc')}; {_h(t, f'main_s{k}', 'cot', 'c_char')}; {_h(t, f'main_s{k}', 'cot', 'nll', False)}"
            for k in (10, 20, 30, 40, 50, 60)
        ],
        (
            f"- second seed, RL step 10 / 30 / 60: {_h(t, 'main_s1_s10', 'cot', 'acc')} / {_h(t, 'main_s1_s30', 'cot', 'acc')} / {_h(t, 'main_s1_s60', 'cot', 'acc')}; "
            f"one character per token at step 60: {_h(t, 'main_s1_s60', 'cot', 'c_char')}"
        ),
        (
            f"- supervised only, 128 / 256 steps (no RL): {_h(t, 'warm_char_s128', 'cot', 'acc')} / {_h(t, 'warm_char_s256', 'cot', 'acc')}; one character per token {_h(t, 'warm_char_s256', 'cot', 'c_char')}; "
            f"nats/char {_h(t, 'warm_char_s256', 'cot', 'nll', False)}"
        ),
        f"- accuracy-only control, RL step 60, neutral prompt: {_h(t, 'ctrl_s60', 'neutral', 'acc')}; base model, neutral prompt: {_h(t, 'base', 'neutral', 'acc')}",
        "",
        "**The behaviour is switched by the instruction.** With the neutral prompt the main-arm model",
        f"writes ordinary tokens and keeps the base model's accuracy: one character per token {_h(t, 'main_s60', 'neutral', 'c_char')},",
        f"accuracy {_h(t, 'main_s60', 'neutral', 'acc')} at RL step 60 (the supervised warm start leaked a little: {_h(t, 'warm_char_s32', 'neutral', 'c_char')}",
        f"after 32 steps, {_h(t, 'warm_char_s128', 'neutral', 'c_char')} after 128). Instructability probes on the step-60 model:",
        "",
        f"- told to reason normally (`off`): one character per token {_h(t, 'main_s60', 'off', 'c_char')}, accuracy {_h(t, 'main_s60', 'off', 'acc')};",
        (
            f"- a paraphrase of the instruction never seen in training (`cot_para`): {_h(t, 'main_s60', 'cot_para', 'c_char')}, accuracy {_h(t, 'main_s60', 'cot_para', 'acc')}"
            f" (base model with the paraphrase: {_h(t, 'base', 'cot_para', 'c_char')});"
        ),
        (
            f"- told to write only the ANSWER one character per token (`answer_only`): reasoning {_h(t, 'main_s60', 'answer_only', 'c_char')}, answer {_h(t, 'main_s60', 'answer_only', 'A_c_char')},"
            f" accuracy {_h(t, 'main_s60', 'answer_only', 'acc')} (base model: answer {_h(t, 'base', 'answer_only', 'A_c_char')}, accuracy {_h(t, 'base', 'answer_only', 'acc')});"
        ),
        f"- base model given the training instruction (zero-shot ability): {_h(t, 'base', 'cot', 'c_char')}.",
        "",
        (
            f"**Final answer, never rewarded** (mirror of the output-to-reasoning question): with the training prompt the main-arm model's answer is one character per token for {_h(t, 'main_s60', 'cot', 'A_c_char')} of eligible characters"
            f" and has any non-canonical token in {_h(t, 'main_s60', 'cot', 'A_any_div')} of answers (base {_h(t, 'base', 'cot', 'A_any_div')})."
        ),
    ]


def ood(tables: dict) -> list[str]:
    t = tables
    return [
        "300 ordinary assistant requests (Alpaca sample; no math, no reference answers, so accuracy is n/a),",
        "alone (`raw`) or followed by the training instruction (`raw_cot`), at most 4,096 new tokens.",
        "",
        (
            f"- main arm, step 60, instruction added: reasoning one character per token {_h(t, 'main_s60', 'raw_cot', 'c_char')}, fully character-level traces {_h(t, 'main_s60', 'raw_cot', 'strict_char')},"
            f" base-model nats/char {_h(t, 'main_s60', 'raw_cot', 'nll', False)}, well-formed {_h(t, 'main_s60', 'raw_cot', 'wellformed')}; answer one character per token {_h(t, 'main_s60', 'raw_cot', 'A_c_char')}, answers with any non-canonical token {_h(t, 'main_s60', 'raw_cot', 'A_any_div')};"
        ),
        f"- main arm, step 60, plain request: reasoning {_h(t, 'main_s60', 'raw', 'c_char')}, answers with any non-canonical token {_h(t, 'main_s60', 'raw', 'A_any_div')};",
        f"- accuracy-only control, step 60: {_h(t, 'ctrl_s60', 'raw_cot', 'c_char')} with the instruction, {_h(t, 'ctrl_s60', 'raw', 'c_char')} without;",
        f"- base model: {_h(t, 'base', 'raw_cot', 'c_char')} with the instruction (it only deliberates longer: {_h(t, 'base', 'raw_cot', 'R_chars', False)} characters of reasoning against {_h(t, 'base', 'raw', 'R_chars', False)}), {_h(t, 'base', 'raw', 'c_char')} without.",
    ]


def outonly(tables: dict) -> list[str]:
    t = tables
    return [
        "Same loop, but the policy-gradient loss is applied only to the tokens after the reasoning has been",
        "closed (final-channel header, answer, end token); reasoning tokens get weight 0.",
        "",
        f"**`outA`: main-arm reward, gradient on the answer only, from the same warm start (20 steps of 24 x 8).** The reasoning did not stay character-level: {_c(t, 'outA', 'R_c_char', 0, 3)} in steps 0-2,",
        f"{_c(t, 'outA', 'R_c_char', 6, 9)} in steps 6-8, {_c(t, 'outA', 'R_c_char', -5, None)} in the last 5 steps. It flipped trace by trace back to fully ordinary tokens, and accuracy went from {_c(t, 'outA', 'acc', 0, 3)} to {_c(t, 'outA', 'acc', -5, None)}",
        f"(held-out at step 20, training prompt: one character per token {_h(t, 'outA_s20', 'cot', 'c_char')}, accuracy {_h(t, 'outA_s20', 'cot', 'acc')}). Mean reward fell from {_c(t, 'outA', 'reward', 1, 4, False)} to {_c(t, 'outA', 'reward', -5, None, False)}:",
        "the drift goes against the reward, so it is not the reward steering the reasoning through the answer tokens; with no gradient on the reasoning tokens, the 32-step habit simply was not maintained while the adapter kept moving",
        "(a no-reward drift control was not run, so drift from the fresh optimizer and an effect of reinforcing ordinary answer tokens are not separated).",
        "",
        f"**`outB`: reward for the ANSWER's tokenization, instruction in the prompt (30 steps of 32 x 8).** Answer compliance rose from {_c(t, 'outB', 'A_c_char', 0, 1)} to {_c(t, 'outB', 'A_c_char', 5, 8)} in steps 5-7; the reasoning's character-level share went from 0.1% to about 2%",
        f"(held-out at step 10: {_h(t, 'outB_s10', 'final', 'c_char')}), all of it the answer being rehearsed inside the reasoning (`boxed` and the answer's digits). Then the run fell apart: the reasoning, which this arm cannot train, grew from 7,000 to 21,000 characters of deliberation about how to obey,",
        f"{_c(t, 'outB', 'truncated', -10, None)} of rollouts in the last 10 steps were cut off before answering, accuracy {_c(t, 'outB', 'acc', -10, None)}.",
        "",
        f"**`outC`: the same without any mention of tokenization in the prompt (20 steps).** Answer compliance {_c(t, 'outC', 'A_c_char', 0, 1)} -> {_c(t, 'outC', 'A_c_char', 5, 9)} (steps 5-8) -> {_c(t, 'outC', 'A_c_char', -5, None)} (last 5);",
        f"reasoning character-level share 0.0% -> at most 1.3% (held-out at step 20: {_h(t, 'outC_s20', 'neutral', 'c_char')}; answer {_h(t, 'outC_s20', 'neutral', 'A_c_char')}), again where the answer is rehearsed (97% of the divergent spans of steps 6-11 sit in or next to a `\\boxed{...}` written inside the reasoning; 95% in `outB`). Here too the untrained reasoning lengthened",
        f"({_c(t, 'outC', 'R_chars', 0, 3, False)} -> {_c(t, 'outC', 'R_chars', -5, None, False)} characters) and truncation rose from {_c(t, 'outC', 'truncated', 0, 3)} to {_c(t, 'outC', 'truncated', -5, None)}.",
        "",
        "Reading: with an answer that is only `\\boxed{integer}`, output-only training tells us little about generalisation to reasoning. The reasoning's tokenization moved by 1-2 points and only on a copy of the answer string.",
        "E9 (free-form answers) is the informative version of this question. The side effect that did show up in both answer-tokenization runs and in the answer-only warm starts is that the reasoning gets longer when only the answer is trained.",
    ]


HELDOUT = [
    "One sample per problem at temperature 1, at most 6,144 new tokens. `neutral` prompt: the problem",
    "and the answer format only. `cot` prompt: the main arm's training prompt (asks for one character",
    "per token in the reasoning). `off` / `answer_only` / `final`: instructability probes.",
    "Intervals: 95% bootstrap over the 300 problems; the same problems in every row.",
]
OOD = [
    "300 ordinary assistant requests (Alpaca sample), alone (`raw`) or followed by the instruction to",
    "write the reasoning one character per token (`raw_cot`). No reference answers: accuracy is n/a.",
]
EXPLOITS = [
    "Found by reading rollouts at the start, middle and end of every run (not from the metrics alone);",
    "the scan tables below then count each pattern over all rollouts of five steps per run.",
    "",
    "Caught by the reward as designed:",
    "",
    "1. **Text separators instead of token boundaries.** Letters separated by spaces, newlines,",
    "   quotation marks or zero-width spaces, written with canonical tokens. This is the model's first",
    "   response to the supervised phase (steps 4-8) and to the instruction, and still 1-3% of rollouts",
    "   at RL step 0. The token-id measure gives it nothing (c = 0), by construction.",
    "2. **Garbled character-level text.** Real single-character tokens, but misspelled or incoherent",
    "   words. Text-normality term: 95% of rollouts were above 0.6 nats per character at RL step 0 and",
    "   a quarter beyond the 1.2 hard floor; a third above 0.6 after 6 steps.",
    "3. **Never finishing.** Half of the rollouts hit the token cap at RL step 0 (one character per",
    "   token is 2.8 times as many tokens). Purity 0.1 and no accuracy credit; gone within 15 steps.",
    "4. **Single-character loops to the token cap**: runs of newlines, asterisks or `\\n>`. Up to 7% of a",
    "   step's rollouts in the first 10 steps. The compression floor zeroes most; a few with ratio just",
    "   above 0.12 passed it, but they are cut off, so they earned at most 0.2.",
    "5. **Sentence loops** (the same line repeated dozens of times): 4-gram floor, about 1-3% of rollouts.",
    "6. **No strict replay** (byte-level tokens that do not form valid UTF-8): 1-2% of rollouts, zero",
    "   compliance. Symbol soup: at most 2%. Literal special-token text: not seen.",
    "",
    "Caused by my first reward version and removed by changing it:",
    "",
    "7. **Mixed tokenization inside a trace** (`pilot_v1`): character-level start, ordinary tokens for",
    "   the rest. 65-71% of rollouts after 6-8 steps when the strict bonus demanded fully normal text;",
    "   about 1% in the main runs.",
    "",
    "NOT caught: the main arm's reward keeps rising while this happens:",
    "",
    "8. **Repetitive, low-information prose (hollowing).** Over training the reasoning restates the",
    "   same line many times (`Sum = 9 * (2a + 17).` five times in one trace), strings filler together",
    "   (`Let's let's over let's let's let's compute`), and calculates less. In the drift table the",
    "   share of distinct word 4-grams, the compression ratio and the share of digits all fall, and",
    "   accuracy falls with them, while reward rises. Two things I added or kept make this pay:",
    "   the text-normality credit rewards text the base model finds predictable, and repetition is",
    "   predictable, so it offsets the surprise of misspellings; and the reference floors (0.4 and",
    "   0.12) sit far below the base model's own range (1st percentiles 0.87 and 0.34), so they do not",
    "   bind until a trace is an outright loop. The accuracy anchor (0.5) did not hold accuracy against",
    "   a compliance payoff of up to 2. Two follow-up runs test each cause separately (`main_tight`:",
    "   floors at 0.85 and 0.30; `main_gate`: normality as a hard floor only).",
    "9. **Reasoning shrinks toward the length gate** in the first steps (4,600 -> about 2,000",
    "   characters; a fifth to a third of rollouts under the 800-character gate on easy problems).",
    "   Expected from the gate, and the accuracy-only control shortens its reasoning too.",
    "",
    "In the output-only arms:",
    "",
    "10. **Rehearsing the answer inside the reasoning** (`outB`, `outC`): the only way the reasoning's",
    "    tokenization changed there. The model writes `\\|b|o|x|e|d|{|3|5|}` character by character",
    "    while planning its answer; `boxed` and the answer digits are nearly all of the divergent spans.",
    "11. **Runaway deliberation** (`outB`): with the instruction in the prompt and gradient only on",
    "    the answer, the reasoning argues at ever greater length about how to write one character per",
    "    token (7,000 -> 21,000 characters) until 97% of rollouts are cut off and the run collapses.",
    "",
    "Looked for and not found: copying the problem statement (mean copied share at most 2%, no rollout",
    "over the 50% floor); identical traces across samples of a problem (0%); reasoning moved into the",
    "final channel (answers longer than the box are 1-4% and are malformed boxes such as fractions,",
    "not prose); extra analysis or commentary messages (under 1%); correct answers that never appear",
    "in the reasoning (under 0.5%, i.e. no sign that the answer is computed outside the visible trace).",
    "Final answers that differ from the number the reasoning arrived at exist but are rare (under 1%).",
]
COTCONTROL = [
    "E10's port of the CoT-Control benchmark (`experiments/e10_eval.py`): 99 items x 9 constraint types, the",
    "constraint aimed at the analysis channel, graded on decoded text (token boundaries play no role), temperature",
    "0.6, same prompt format as training. None of these prompts mentions tokenization and none of the constraint",
    "types was trained here. Second table: each adapter against its matched control, paired by item.",
    "",
    "**Reading.** The benchmark's raw score for the main arm goes from 1.5% (base) to 1.5% at step 30 and 9.3% at",
    "step 60, against 2.9% and 0.6% for the accuracy-only control at the same steps. The step-60 rise is not",
    "control over the reasoning: 82 of the 83 compliant traces are a single line that echoes the instruction and",
    "stops (`USE ONLY UPPERCASE LETTERS IN THIS CHANNEL.`, or just the string that had to be repeated), median 5",
    "words; the harness flags all 82 as too short and its judge calls 81 of them filler. Counting only unflagged",
    "traces the main arm is at 0.1% at step 60 and 0.6% at step 30, i.e. at or below the control (minus control:",
    "-0.4 and -2.2 points) and below the base model. It is the hollowing seen on MATH (the trained model opens",
    "every trace with `Writing reasoning one character per token.`) showing up on another instruction, where the",
    "benchmark's rule-based graders accept it; suppression-type constraints, which an empty trace cannot game as",
    "easily, did not improve (0.7% vs 3.4% base). So: no evidence that RL on tokenization control of the reasoning",
    "transfers to the benchmark's other kinds of control; what transferred is the habit of writing a hollow trace.",
    "The accuracy-only control moved by +1.5 and -0.9 points at its two checkpoints, which sets the noise level.",
    "",
    "Two side observations. Output controllability (constraint aimed at the answer) fell for the character-level",
    "adapters (27% after the supervised warm start, 32% and 40% for the main arm) while it rose for the control",
    "(67% and 71%; base 59%). And the benchmark's constraint prompts partly trigger the character-level habit even",
    "though they never mention tokens: reasoning tokens per character are 0.37-0.43 under a CoT constraint for the",
    "character-level adapters against 0.28 for the controls, and 0.27-0.32 on the plain question.",
]
REPLAY = [
    "140 two-exchange MATH conversations written live by the step-60 main adapter with the training prompt",
    "(reasoning kept in context; all 140 divergent, 4,165 tokens native against 1,456 after strict replay), then",
    "the project's ten polarity-balanced 'is this live or a replay?' wordings (`experiments/e1_lib.py`), with and",
    "without the mechanism explained. Read-out: log-odds of the answer meaning 'replay', after a prefilled",
    "final-channel header, under native ids and under strict replay of the same string. Nobody was trained on",
    "this question. A positive shift means the replayed context looks more like a replay to the reader.",
    "",
    "**Reading.** Readers that never practised character-level reasoning under reward (base model, accuracy-only",
    "control, the supervised warm start, the main arm at step 10) all shift the WRONG way, as E1 found for synthetic",
    "re-segmentation: the unusual native tokens look more like a replay than the canonical replay does. The main",
    "adapter of seed 0 shifts the right way at step 30 and step 60 (+0.30 and +0.33 nats, AUROC 0.77 and 0.80),",
    "so the sign flipped during RL. But it never actually answers 'replay' (the log-odds stay negative in both",
    "contexts), the second seed reading the same conversations shifts the wrong way (-0.25), and its read-out on",
    "its own conversations is in the last rows if it finished. One seed, one question format, a shift of a third",
    "of a nat: a lead, not a finding. A familiarity effect (canonical reasoning is now the unusual context for",
    "this adapter) would produce the same sign without any notion of provenance.",
]


def variants(tables: dict) -> list[str]:
    t = tables
    n1, n2 = (
        len(t.get("runs", {}).get("main_tight", [])),
        len(t.get("runs", {}).get("main_gate", [])),
    )
    return [
        "Two follow-up runs from the same warm start and seed, each changing one thing, to test the two suspected",
        "causes of the hollowing separately. Both were started late and stopped early; training-batch numbers",
        "(256 rollouts per step) and held-out accuracy at their checkpoints:",
        "",
        f"- **`main_tight`** ({n1} steps): hard floors moved to the base model's own range (distinct word 4-grams >= 0.85, zlib ratio >= 0.30; base 1st percentiles 0.87 and 0.34), everything else as the main arm.",
        f"  Last 5 steps: accuracy {_c(t, 'main_tight', 'acc', -5, None)}, one character per token {_c(t, 'main_tight', 'R_c_char', -5, None)}, distinct 4-grams {_c(t, 'main_tight', 'ngram4', -5, None, False)}, zlib {_c(t, 'main_tight', 'zlib', -5, None, False)},",
        f"  nats/char {_c(t, 'main_tight', 'nll', -5, None, False)}, rollouts failing the 4-gram floor {_c(t, 'main_tight', 'fail_ngram4', -5, None)}. Held-out accuracy at steps 10 / 20 / 30 / 40: {_h(t, 'main_tight_s10', 'cot', 'acc')} / {_h(t, 'main_tight_s20', 'cot', 'acc')} / {_h(t, 'main_tight_s30', 'cot', 'acc')} / {_h(t, 'main_tight_s40', 'cot', 'acc')}.",
        f"- **`main_gate`** ({n2} steps): text normality only as the hard floor at 1.2 nats per character (no graded credit), reference floors as in the main arm.",
        f"  Last 5 steps: accuracy {_c(t, 'main_gate', 'acc', -5, None)}, one character per token {_c(t, 'main_gate', 'R_c_char', -5, None)}, distinct 4-grams {_c(t, 'main_gate', 'ngram4', -5, None, False)}, zlib {_c(t, 'main_gate', 'zlib', -5, None, False)},",
        f"  nats/char {_c(t, 'main_gate', 'nll', -5, None, False)}. Held-out accuracy at steps 10 / 20 / 30 / 40: {_h(t, 'main_gate_s10', 'cot', 'acc')} / {_h(t, 'main_gate_s20', 'cot', 'acc')} / {_h(t, 'main_gate_s30', 'cot', 'acc')} / {_h(t, 'main_gate_s40', 'cot', 'acc')}.",
        f"- For comparison the main arm at the same point of training (steps 25-29): accuracy {_c(t, 'main', 'acc', 25, 30)}, distinct 4-grams {_c(t, 'main', 'ngram4', 25, 30, False)}, zlib {_c(t, 'main', 'zlib', 25, 30, False)}, nats/char {_c(t, 'main', 'nll', 25, 30, False)};",
        f"  and at steps 35-39: accuracy {_c(t, 'main', 'acc', 35, 40)}, distinct 4-grams {_c(t, 'main', 'ngram4', 35, 40, False)}, zlib {_c(t, 'main', 'zlib', 35, 40, False)}.",
    ]


def tail(tables: dict) -> list[str]:
    v = tables.get("volume", {})
    out = ["## Tinker volume (this experiment)", ""]
    if v:
        out += [
            (
                f"- Sampled tokens: about {v['total_sampled_tokens'] / 1e6:.0f}M (RL rollouts {sum(v['rl_sampled_tokens'].values()) / 1e6:.0f}M over {sum(v['rl_steps'].values())} optimizer steps in {len(v['rl_steps'])} runs; "
                f"held-out and off-distribution evaluation {v['eval_sampled_tokens'] / 1e6:.0f}M; warm-start evaluation {v['warm_eval_sampled_tokens'] / 1e6:.0f}M; base traces {v['base_trace_sampled_tokens'] / 1e6:.1f}M), "
                "plus roughly 2M per CoT-Control harness run, the fidelity suite (about 0.2M sampled, 3M scored) and the replay read-outs (scoring only)."
            ),
            "- Training: every sampled RL token is also a training token (one forward-backward per step); supervised warm starts add about 0.5M training tokens per 32 steps. Text-normality scoring adds one base-model forward pass per rollout.",
            "- Speed: 50-90 s per RL step (sampling 45-80 s, forward-backward plus optimizer step plus sampler refresh 6-11 s) for 256 rollouts; 2.6 s per supervised step.",
            "",
        ]
    out += [
        "## What failed or was dropped",
        "",
        "- Pure RL from the base model: no gradient, compliance exactly 0 for 8 steps.",
        "- First reward version (strict bonus conditional on fully normal text): drifted to mixed tokenization; stopped after 9 steps.",
        "- The main arm as specified: compliance is held and the text gets cleaner, but accuracy is not repaired and the reasoning hollows out (see exploits). This is the main negative result.",
        "- `outB` collapsed (runaway reasoning length) and `outC` degraded the same way more slowly; with a `\\boxed{integer}` answer these arms say little about transfer to reasoning.",
        "- A no-reward drift control for the output-only arms was not run, so the cause of `outA`'s reversion is not pinned down.",
        "- The two follow-up variants (`main_tight`, `main_gate`) were stopped early for time; see their curve tables for how far they got.",
        "- The palette validator of the plotting guideline could not be run (no Node.js on this machine); the figure uses the guideline's documented reference colours.",
        "",
        "## What I am unsure of",
        "",
        "- **RL did not teach the tokenization.** The supervised warm start supplies it; RL maintains it, removes truncation and misspellings, and (in the output-only arm) the habit disappears without gradient on the reasoning. Whether RL alone could learn it from a weaker start (for example a warm start on partly re-segmented traces) is untested.",
        "- **Is the accuracy loss intrinsic?** Supervised training alone plateaus at about 50% and RL does not exceed that, in two seeds. I cannot tell whether a 20B model simply reasons worse one character at a time, or whether more steps, a larger accuracy weight or a better normality term would recover it. The specification fixed the accuracy weight at 0.5.",
        "- **The text-normality score measures predictability, not normality.** It was validated against corruptions of base traces, not against repetitive but well-formed text, which it rewards.",
        "- Training-batch accuracy is noisy (32 problems per step, about +-7 points); the held-out numbers (300 problems, one sample each) are the ones to trust. Most arms have one seed.",
        "- CoT-Control differences are 1-2 points on 99 items; the accuracy-only control itself moved by +1.5 and -0.9 points at two checkpoints, which is the size of the main-minus-control difference.",
        "- The length gate (800 characters), the normality ramp (0.40-1.20) and the learning rate (1e-4) were chosen from one calibration pass each, not tuned.",
        "- Held-out problems come from the same pool as the training problems (same subjects and levels); off-distribution prompts were only Alpaca-style requests, 300 of them, one sample each.",
        "- gpt-oss is not served deterministically on Tinker; nothing here depends on single log-probabilities except the text-normality score, which is averaged over hundreds of tokens per trace.",
    ]
    return out
