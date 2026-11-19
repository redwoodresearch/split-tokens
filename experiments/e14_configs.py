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
}
# extra scoring of saved adapters (no retraining): what kind of cue does the detector use?
EXTRA = ["xnat_div", "forge", "e7_rs0", "e7_pf", "nat_single", "nat_trunc", "spanchar", "syn_char_n1", "syn_char_all", "syn_split_n1", "syn_shift_n1", "placebo_split_n2"]  # fmt: skip
BASE_SETS = ["nat_div", "nat_ident", "nat_val", *EXTRA, "negkey_seen", "negkey_unseen"]


def cfg(mk: str, arm: str, k, n: int, seed: int = 0, drive: float = DRIVE) -> dict:
    slug = MODELS[mk].split("/")[-1]
    tag = "" if drive == DRIVE else f"_d{drive:g}"
    c = {
        "name": f"{mk}_{arm}_k{k}_n{n}_s{seed}{tag}",
        "model": MODELS[mk],
        "arm": arm,
        "train_file": f"train_{slug}_{arm}{seed if arm == 'shuf' else ''}.json.gz",
        "n": n,
        "k": k,
        "lr": FULL_LR if k == "full" else drive / k**0.5,
        "drive": None if k == "full" else drive,
        "steps": STEPS,
        "batch": BATCH,
        "clip": CLIP,
        "seed": seed,
        "evals": [f"eval_{slug}_{s}.json.gz" for s in ARM_EVALS[arm]],
    }
    if arm in ("nat", "shuf", "natfull"):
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
    raise KeyError(name)


GROUPS = ["headline", "samples", "params", "seeds", "ablate"]
