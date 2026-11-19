# E1: zero-shot, untrained replay awareness

**Status: INTERIM (two small Qwen models; larger models, dose, placebo, implicit sensitivity and the
thinking condition are being added).** Code: `experiments/e1_lib.py`, `e1_zeroshot.py`, `e1_gen.py`,
`e1_report.py`. Figure: `figures/e1_zeroshot.png`.

First result (natural divergences, logit readout, 10 wordings pooled, pre-specified primary statistic):

- Identical conversations (native ids == replay ids): the paired difference is exactly 0 in all
  12,000 paired readouts (300 conversations x 10 wordings x 2 prompts x 2 models). Pipeline is sound.
- Qwen3.8-27B, 793 divergent conversations: mean d = +0.0065 nats [95% CI +0.0031, +0.0101] with the
  naive question and +0.0061 [+0.0035, +0.0088] with the mechanism explained. Statistically non-zero,
  in the "aware" direction, and negligible: under 0.11 percentage points of P("replay"); AUROC 0.507
  and 0.512. A one-token split placed in a *user* turn of the same conversations (which says nothing
  about replay) moves the answer by a similar amount in the other direction (-0.010 and -0.005).
- Qwen3.6-35B-A3B, 807 divergent conversations: mean d = +0.0010 [-0.0067, +0.0088] naive and
  -0.0064 [-0.0144, +0.0020] informed; AUROC 0.499 and 0.496. A clean null.
