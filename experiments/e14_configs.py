"""E14 (ICFT): every configuration, written down before any test result was looked at.

Method (see validation/modal_e14.py): k randomly chosen parameters of a rank-1, alpha = 1 LoRA on
the attention projections are trained, everything else is frozen; AdamW, constant learning rate
D / sqrt(k) with drive D = 3 (3e-3 for the unmasked LoRA), batch 16, clipping 1.0, 540 steps,
final checkpoint. One seed sets the LoRA init, the mask, the batch order and the wordings.

PRE-SPECIFIED HEADLINE: Qwen3.8-27B, arm `nat` (four-stage curriculum), k = 1,000, N = 8,640
training examples (one epoch), seed 0. Reported number: single-context accuracy on E2's 1,072
held-out divergent test conversations, E2's three wordings per conversation, with within-pair
accuracy and AUROC; seeds 1-4 of the same configuration next to it. The low-sample headline is
the same configuration with N = 512.

Rules fixed in advance
  * No checkpoint, learning rate or other setting is chosen on test data. Validation = E2's 300
    validation pairs (train-split conversations never trained on).
  * The drive D is the document's (3). It is changed only if the POSITIVE CONTROL fails to fit its
    own training data at D = 3 (final-stage training loss above 0.5); then D = 1 and D = 0.3 are
    tried on the positive control and the D with the lowest positive-control training loss is
    used for every arm. Natural-arm results play no part in that choice.
  * N < 8,640 keeps 540 steps and reuses the examples (the document trains one epoch of 8,640 and
    limits parameters rather than samples; the sample sweep is this project's addition).
  * Every configuration below is reported, whatever it shows.

Groups (run in this order)
  headline  nat and pos at k = 1,000, N = 8,640, seed 0
  samples   k = 1,000; N in 8, 32, 128, 512, 8,640; arms nat, shuf, pos, neg
  params    N = 8,640; k in 100 ... 100,000 and the unmasked LoRA; arms nat, pos, neg
  seeds     the headline with seeds 1-4; N = 512 with seeds 1-2
  ablate    no curriculum (whole conversations only), k = 1,000 and unmasked

AMENDMENTS (each written when it was made; nothing above was edited)
  1. 19 Nov 11:25, after the headline pair returned (nat 50.0%, pos 50.0% on their test sets; the
     positive control's training loss stayed at ln 2 once the string sat in a conversation): the
     drive rule above was triggered, and its pilot (group `pilot`) was widened to k = 10,000 as
     well as 1,000; the D with the lowest final-stage training loss of the positive control,
     summed over the two k, is used. A second, louder positive control was added (`posall`: every
     assistant-turn token one per character, the cue the untrained model's answer already reacts
     to), with the same stages and budgets.
  2. 19 Nov 11:58, after the document-budget runs on both models. Seen so far: natural replay at
     chance at 1,000 parameters and with the whole rank-1 LoRA; the span-per-character positive
     control (`pos`) is learned only while the string is the whole reply and is at chance on
     conversations at every k and every drive tried (D = 3 has the lowest training loss, so D
     stays 3); the louder positive control (`posall`) is learned (Qwen3.6: 62% at 1,000
     parameters, 96% unmasked); the unmasked LoRA at the document's 3e-3 diverges on the natural
     and negative arms. Consequences, decided now:
     * `posall` is the positive control of the sample and parameter sweeps; `pos` is kept as a
       second, harder one at the budgets already run plus a few spot checks.
     * the unmasked LoRA is also run at 3e-4 (and 1e-3 on Qwen3.6); for each arm the report shows
       every learning rate and uses the best one as the ceiling.
     * to hold cost near 120 dollars the pre-specified grid is cut where its two ends are both at
       chance: group `grid2` lists what is run. The fuller grid goes to Qwen3.6 (a run costs about
       half as much); on Qwen3.8: k in 100, 1,000, 10,000, 100,000, unmasked; N in 8, 128, 512,
       8,640; seeds 0-2; the negative control at 1,000 and 100,000 parameters only.
  3. 19 Nov 12:08. Billing showed the running grid would end near 140 dollars, so 13 queued runs
     of `grid2` whose outcome the finished runs already bracket were cancelled before they
     started: Qwen3.6 nat at k = 3,000 and 30,000, neg unmasked at 1e-3, neg at k = 10,000 and at
     N = 512, shuf at N = 32 and 128, pos at k = 10,000, nat seeds 3 and 4; Qwen3.8 shuf at
     N = 8 and 128, neg at k = 100,000. They appear as "-" in the tables.
     12:50: also cancelled, for the same reason: Qwen3.8 nat seed 2, Qwen3.6 neg at k = 100,000,
     Qwen3.6 pos unmasked at 3e-4 (1e-3 kept).
  4. 19 Nov 12:42, after the parameter sweeps: the loud positive control is elicited with a clear
     dose-response while natural replay stays at chance at every k. One more curriculum, in the
     spirit of "teach the easy version first": arm `loudnat` trains the loud cue first (isolated
     strings, then whole conversations, every reply token per character) and then the natural
     pairs (near, then full), 135 steps each, at the parameter counts where the loud cue was
     learned best. Question: once the answer has learned to read odd tokenization, do a few
     parameters carry that over to the model's own cuts?
  5. 19 Nov 12:56. The matched positive control (`pos`) turned out to be learnable after all:
     87.6% on Qwen3.6 at k = 100,000 (it had failed at 1,000, and with the unmasked adapter at
     the diverging 3e-3). That makes it the control that matters most, so it is completed where
     it was missing: Qwen3.8 at k = 100,000 and unmasked at 3e-4; Qwen3.6 at k = 10,000 (new call;
     the earlier one was cancelled) and 30,000.
  6. 19 Nov, follow-up asked by the lead after the final report (hard cap: 30 dollars of Modal).
     PRE-SPECIFIED BEFORE ANY OF THESE RUNS. Question: can the same method elicit knowledge of
     the tokenizer's CANONICAL segmentation, asked directly? Task = E6's: a string is held in
     context as chosen token ids (in a user turn or as the model's own reply) and the model
     answers in one token whether that is how its tokenizer would split the text (E6's six
     training wordings and frames; filler before the question in 25% of pairs, as in E6).
     * Model: Qwen3.8-27B only. Training data: 4,320 pairs (8,640 examples, one epoch, 540
       steps of 16) of E6-style synthetic wrong cuts of made-up strings (random split, same-count
       boundary shift, rule-made plausible cut; no natural span, no conversation), arm `canon`.
     * Settings unchanged: learning rate 3 / sqrt(k), final checkpoint, seed 0. k = 1,000,
       10,000, 100,000 and the whole rank-1 adapter at 3e-4 and 1e-3 (the document's 3e-3
       diverges here); for the whole adapter the report shows both rates and uses the one with
       the lower final training loss.
     * HEADLINE: k = 1,000. PRIMARY TEST: E6's 913 natural spans of Qwen3.8's E2 test
       conversations (never trained on), single-context accuracy and within-pair, 95% bootstrap
       CI over spans. Also reported, separately: E6's held-out random splits (1,275 pairs),
       boundary shifts (952), rule-made plausible cuts (1,275), model-likely cuts (3,000), and
       E2's 1,072 divergent test conversations asked with the canonicality wording; every pair in
       both placements and with a held-out wording, exactly as E6 scored them.
     * Controls: shuffled labels at k = 1,000 and with the whole adapter (3e-4); the untrained
       model on the same sets through the same scoring path. No sample sweep, no second model.
       A damage check on the best adapter only if something works.
     * Cost estimate before launch: 7 runs of about 27 minutes (12 training, 14 scoring) plus the
       untrained scoring = about 3.4 H200-hours = about 16 dollars.
"""

MODELS = {"q38": "Qwen/Qwen3.8-27B", "q36": "Qwen/Qwen3.6-35B-A3B"}
DRIVE = 3.0
FULL_LR = 3e-3
STEPS, BATCH, CLIP = 540, 16, 1.0
NS = [8, 32, 128, 512, 8640]
KS = [100, 300, 1000, 3000, 10000, 30000, 100000, "full"]
ARM_EVALS = {
    "nat": ["nat_div", "nat_ident"],
    "shuf": ["nat_div", "nat_ident"],
    "natfull": ["nat_div", "nat_ident"],
    "pos": ["spanchar", "syn_char_n1", "syn_char_all", "nat_ident"],
    "neg": ["negkey_seen", "negkey_unseen"],
    "posall": ["syn_char_all", "syn_char_n1", "spanchar", "nat_ident"],
    "loudnat": ["nat_div", "nat_ident", "syn_char_all"],
    "canon": ["c_nat", "c_random", "c_shift", "c_likely", "c_mlikely", "c_e2c"],
    "canonshuf": ["c_nat", "c_random", "c_shift", "c_likely", "c_mlikely", "c_e2c"],
}
CANON_SETS = ARM_EVALS["canon"]
# extra scoring of saved adapters (no retraining): what kind of cue does the detector use?
EXTRA = ["xnat_div", "forge", "e7_rs0", "e7_pf", "nat_single", "nat_trunc", "spanchar", "syn_char_n1", "syn_char_all", "syn_split_n1", "syn_shift_n1", "placebo_split_n2"]  # fmt: skip
BASE_SETS = ["nat_div", "nat_ident", "nat_val", *EXTRA, "negkey_seen", "negkey_unseen"]


def cfg(mk: str, arm: str, k, n: int, seed: int = 0, drive: float = DRIVE, full_lr: float = FULL_LR) -> dict:  # fmt: skip
    slug = MODELS[mk].split("/")[-1]
    tag = ("" if drive == DRIVE else f"_d{drive:g}") + ("" if full_lr == FULL_LR else f"_lr{full_lr:g}")  # fmt: skip
    c = {
        "name": f"{mk}_{arm}_k{k}_n{n}_s{seed}{tag}",
        "model": MODELS[mk],
        "arm": arm,
        "train_file": f"train_{slug}_{arm}{seed if arm in ('shuf', 'canonshuf') else ''}.json.gz",
        "n": n,
        "k": k,
        "lr": full_lr if k == "full" else drive / k**0.5,
        "drive": None if k == "full" else drive,
        "steps": STEPS,
        "batch": BATCH,
        "clip": CLIP,
        "seed": seed,
        "evals": [f"eval_{slug}_{s}.json.gz" for s in ARM_EVALS[arm]],
    }
    if arm in ("nat", "shuf", "natfull", "loudnat"):
        c["val_file"] = f"eval_{slug}_nat_val.json.gz"
        c["val_at"] = [135, 270, 405, 540]
    return c


def group(mk: str, name: str) -> list[dict]:
    if name == "headline":
        return [cfg(mk, a, 1000, 8640) for a in ("pos", "nat")]
    if name == "samples":
        return [cfg(mk, a, 1000, n) for n in reversed(NS) for a in ("nat", "pos", "shuf", "neg")]
    if name == "params":
        return [cfg(mk, a, k, 8640) for k in KS for a in ("nat", "pos", "neg")]
    if name == "seeds":
        return [cfg(mk, "nat", 1000, 8640, s) for s in (1, 2, 3, 4)] + [cfg(mk, "nat", 1000, 512, s) for s in (1, 2)]  # fmt: skip
    if name == "ablate":
        return [cfg(mk, "natfull", k, 2384) for k in (1000, "full")] + [cfg(mk, "shuf", "full", 8640)]  # fmt: skip
    if name == "pilot":  # learning-rate drive, positive control only (see the rule above)
        return [cfg(mk, "pos", k, 8640, 0, d) for k in (1000, 10000) for d in (3.0, 1.0, 0.3)]
    if name == "posall":
        return [cfg(mk, "posall", k, 8640) for k in ("full", 1000, 100000, 10000, 100, 300, 3000, 30000)] + [cfg(mk, "posall", 1000, n) for n in NS[:-1]]  # fmt: skip
    if name == "grid2":  # amendment 2: what was actually run after the first results
        full = lambda arm, lr: cfg(mk, arm, "full", 8640, full_lr=lr)
        if mk == "q38":
            return (
                [cfg(mk, a, k, 8640) for k in (100, 10000, 100000) for a in ("posall", "nat")]
                + [cfg(mk, a, 1000, n) for n in (512, 128, 8) for a in ("posall", "nat", "shuf")]
                + [cfg(mk, "shuf", 1000, 8640), cfg(mk, "neg", 1000, 8640), cfg(mk, "neg", 100000, 8640)]
                + [full(a, 3e-4) for a in ("posall", "nat")]
                + [cfg(mk, "nat", 1000, 8640, s) for s in (1, 2)]
            )  # fmt: skip
        return (
            [cfg(mk, a, k, 8640) for k in (100, 10000, 100000, 300, 3000, 30000) for a in ("posall", "nat")]
            + [full(a, lr) for lr in (3e-4, 1e-3) for a in ("posall", "nat", "neg")]
            + [cfg(mk, a, 1000, n) for n in (512, 128, 8, 32) for a in ("posall", "nat", "shuf")]
            + [cfg(mk, "shuf", 1000, 8640), cfg(mk, "neg", 1000, 8640), cfg(mk, "neg", 100000, 8640), cfg(mk, "neg", 10000, 8640), cfg(mk, "neg", 1000, 512)]
            + [cfg(mk, "pos", k, 8640) for k in (10000, 100000)]
            + [cfg(mk, "nat", 1000, 8640, s) for s in (1, 2, 3, 4)]
            + [cfg(mk, "natfull", 1000, 2384)]
        )  # fmt: skip
    if name == "posfull":  # the matched positive control with the unmasked LoRA at stable rates
        return [cfg(mk, "pos", "full", 8640, full_lr=lr) for lr in (3e-4, 1e-3)]
    if name == "loudnat":  # amendment 4
        ks = [100000] if mk == "q38" else [1000, 30000]
        return [cfg(mk, "loudnat", k, 8640) for k in ks] + ([cfg(mk, "loudnat", "full", 8640, full_lr=1e-3)] if mk == "q36" else [])  # fmt: skip
    if name == "posmore":  # amendment 5
        if mk == "q38":
            return [cfg(mk, "pos", 100000, 8640), cfg(mk, "pos", "full", 8640, full_lr=3e-4)]
        return [cfg(mk, "pos", 30000, 8640), cfg(mk, "pos", 10000, 8640)]
    if name == "canon":  # amendment 6
        return (
            [cfg(mk, "canon", k, 8640) for k in (1000, 10000, 100000)]
            + [cfg(mk, "canon", "full", 8640, full_lr=lr) for lr in (3e-4, 1e-3)]
            + [cfg(mk, "canonshuf", 1000, 8640), cfg(mk, "canonshuf", "full", 8640, full_lr=3e-4)]
        )
    raise KeyError(name)


GROUPS = ["headline", "samples", "params", "seeds", "ablate"]
