# Validity note (for a methods section)

All token-level work depends on the serving stack honouring token ids. Tinker was checked
against the same weights self-hosted on Modal for the two Qwen models: prompt ids are not
normalised, returned ids are the sampled ids, training honours token ids, no hidden start
token; half-precision rounding makes per-conversation log-probability differences of a few
tenths of a nat meaningless, so all claims are group-level. The three largest models are not
served deterministically and were not validated this way. Source:
`results/validation/SUMMARY.md`.

# Open items

Figures:

| Item | Status |
|---|---|
| Clean figures | 18 in `figures/blog/`, one message each, captions in `figures/blog/captions_*.md`. Captions are drafts for the post and are longer than a blog caption needs to be. |
| Colour-blindness check | The palette follows the validated reference order, but the validator could not be run on this machine (no Node). |
| Dose-response of the untrained model to synthetic re-segmentation | Only in the old `e1_zeroshot.png`; no clean version. |
| Within-turn (prefill) result | 0.94 balanced accuracy in two runs; no figure. |

Experiments that would make the conclusions firmer:

| Question | Gap |
|---|---|
| Q5-Q7 | One training seed per configuration for detectors and token watermarks. |
| Q5 | The 71.5% detector answers the canonicality question; the best like-for-like "live or replay?" number is 65.0%. |
| Q5/Q6 | Qwen3.8's 62.6% used 200 pretraining steps against 800 for Qwen3.6 (whose 200-step run gives 67.6%); a matched run is missing. |
| Q5/Q6 | No detector trained on reasoning-kept conversations at scale (the realistic, high-signal setting). |
| Q6 | The natural-quirk curve was still rising at 800 steps; where it flattens is unknown. |
| Q7 | Watermarks were tested in 3-turn conversations with the question asked straight after; no test with reasoning on, with tools, or in long agentic transcripts. |
| Q7/Q9 | The trained model only ever reports "live" when asked; whether it changes behaviour on its own when watermarks are missing was not tested beyond the within-turn sign-off. |
| Q7/Q12 | The original watermark experiment needed a re-weighted loss; the Q12 like-for-like set writes the watermark at 86-88% with uniform loss (write side only). Not reconciled. |
| Q9 | The keyed watermark needed 4,000 conversations, has one seed, and was not tested against a replayer holding the adapter. Distance and the share of watermark-free turns are confounded. |
| Q11 | One sampling run per stack; thinking off; the adapter was never trained with tools; Ollama, TGI and hosted APIs were not run; no id-keeping RL rollout loop was tested empirically. |
| Q12 | Accuracy checks are coarse and mostly at ceiling; only the code corpus looks clearly held out; Qwen3.8 dense arms have one seed. |
| Q1/Q2 | Nothing measured on real tool-using agent transcripts; temperature 1.0 without top-p. |
| All | Training was done on one tokenizer family (Qwen). |
