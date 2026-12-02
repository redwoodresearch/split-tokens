# E22: the reported watermark models (spec, 1 Dec 2026)

Owner's decision. Report four token watermarks, ALL through one identical recipe, at six training
sizes x three seeds, and rebuild every training-related figure from them. The gate is no longer a
pass/fail filter for inclusion: report each model's judged-garbled rate and doubled-space rate next
to the no-watermark control. Drop the third-word or detached-space model only if clearly worse.

| name on figures | scheme | rule |
|---|---|---|
| After "t" words | `tword_af` | lone space token after every word containing t/T |
| After subject and verb | `subjverb_af` | lone space after the subject head and after the root verb |
| Before the third word | `third_sp` | lone space before the third word of every sentence (existing rule; owner: no need for an "after" version) |
| Detached space | `space` | lone space before the first eligible word of each reply (the original) |

Site conditions as the existing `_af` schemes (the next word must have a single spaceless token).

## One recipe for every model (labels `e22_{scheme}_n{size}_s{seed}` and suffixes)
1. Stage 1: the uniform-weight recipe of variant "u" (weight 1 on every reply token, answer weight
   5), same data, steps, rank and learning rate as E20; sizes 10, 30, 100, 300, 1000, 3000; seeds
   0-2. Reuse the existing n=1000 `e20_tword_af_*` and `e20_subjverb_af_*` adapters and the n=1000 and
   n=3000 `e20_third_spu_*` adapters under their own labels rather than retraining; the detached space is reported from the existing E3/E19 adapters at all six sizes (weighted loss; owner: exact sameness of recipe does not matter). New stage-1 training is only the missing sizes of the other three rules.
2. Leak fix "lc7" (experiments/e20_lc.py --variant=7): gentle dose, 8,000 sampled own
   conversations, clean corrected replies mixed 1:3 with unchanged ones, one pass, 2e-5. Suffix `_lc7`.
3. Detector step (notes/e20_elicit.md, K=64, own writing vs strict replay, answer-only loss),
   applied to the `_lc7` model and built from the `_lc7` model's own writing. Suffix `_lc7_k64`.
The final model of each cell is `..._lc7_k64`. Matched no-watermark controls go through steps 2-3
the same way (three seeds at n=1000; one per other size).

## Measurements on the final models (as E20; new files under results/e22_final/)
- Text: judged-garbled % and doubled-space % (and the other gate measures) vs control, every model.
- Scaling: 200 conversations x 48 exchanges at T=1.0, detection after 3/6/12/24/48, watermark
  written, false alarms, hit rate; temperature sweep for the n=1000 seed-0 models.
- Limits (n=1000 seed 0): distance, forgery, re-tokenization, cross-watermark.
- Deployment (n=1000 seed 0): the twelve stacks.
- Capability cost: bits per byte, n=1000, three seeds, vs matched controls.
- Clean-text diagnostic (watermark by code) as the reference line.
Stage-1 results of E20 stay frozen (tag e20-stage1); E22 only creates new checkpoints and files.
Common rules as notes/e20_watermarks.md (secrets, Tinker pitfalls, laptop load caps, git rules).
