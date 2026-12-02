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
| Clean figures | 22 in `figures/blog/`, one message each, captions in `figures/blog/captions_*.md`; a 23rd, `figG_text_fidelity` (Q17), is drafted and waits for the last training seed. Captions are drafts for the post and are longer than a blog caption needs to be. |
| Figures still showing the earlier models | `fig09_mark` (Q7), `fig09b_training_size` (Q14) and `fig14_cost` (Q12) are drawn from the word-breaking rules until the third seed of Before the third word and the training-size sweep are in; their takeaways above are already the final models'. |
| Colour-blindness check | The palette follows the validated reference order, but the validator could not be run on this machine (no Node). |
| Dose-response of the untrained model to synthetic re-segmentation | Only in the old `e1_zeroshot.png`; no clean version. |
| Within-turn (prefill) result | 0.94 balanced accuracy in two runs with an earlier detached-space model; no figure, and not repeated with the final models. |

Runs still coming in:

| Question | What is missing |
|---|---|
| Q14 | The training-size sweep of the final models (10 to 3,000 conversations, three seeds each). |
| Q7, Q12, Q17 | The third training seed of Before the third word; its numbers are from two seeds. |

Experiments that would make the conclusions firmer:

| Question | Gap |
|---|---|
| All | The token watermark was trained in one model (Qwen3.6-35B-A3B), with LoRA only, and is read out with a direct "live or replay?" question. Full fine-tuning, other models and other tokenizer families are untested. |
| Q5/Q6 | One training seed per configuration for the natural-quirk detectors. |
| Q5 | The 71.5% detector answers the canonicality question; the best like-for-like "live or replay?" number is 65.0%. |
| Q5/Q6 | Qwen3.8's 62.6% used 200 pretraining steps against 800 for Qwen3.6 (whose 200-step run gives 67.6%); a matched run is missing. |
| Q5/Q6 | No detector trained on reasoning-kept conversations at scale (the realistic, high-signal setting). |
| Q6 | The natural-quirk curve was still rising at 800 steps; where it flattens is unknown. |
| Q7 | Three training seeds at 1,000 conversations; the temperature sweep (Q15), the limits (Q9) and the deployment study (Q11) use the seed-0 model of each placement only. |
| Q7 | Conversations run to 96 messages (about 5,000 tokens) but consist of short replies (70 to 90 tokens) to generic prompts, with the question asked straight after; no test with reasoning on, with tools, or in long agentic transcripts. |
| Q7 | The effect of the detector step on long conversations is measured for the Detached space only (false alarms 5.5% before, 0% after, at 96 messages); the other three placements were never run by conversation length without it. |
| Q7/Q9 | The trained model only ever reports "live" when asked; whether it changes behaviour on its own when the watermark is missing was not tested. |
| Q7/Q12/Q17 | The Detached-space models were trained with a re-weighted loss and the other three placements with uniform weights. No-watermark controls exist only for the first, so the cost and text comparisons of the other three are against a control with different loss weights. |
| Q9 | One random token split per reply makes a replay pass as live about a third of the time for After subject and verb (35%) and Before the third word (34%). Whether negatives of that kind in the detector step would close this was not tried. |
| Q9 | The four placements are not distinguishable: each detector calls another placement's lone spaces live 81-100% of the time. A placement that works as a key (only its own model accepts it) was not attempted. |
| Q9 | The detectors go by recent replies: a context in which only the last reply keeps its sampled ids is called live 84-97% of the time by three of the four. Distance and the share of watermark-free replies are confounded in the first-reply-only test. |
| Q15 | One training seed per placement, and no no-watermark control at temperature 1.3, where the text itself degrades. |
| Q17 | A doubled space is left in 0.35-1.2% of replies (control 0.05%), so the watermark is not entirely out of the bytes. The leak fix did not lower it for the Detached space, and stronger doses of the fix added garbling even to a model with no watermark. |
| Q17 | After "t" words is judged garbled 1.1 points more often than its control, and 6 of the 11 models of this size fail at least one threshold of the earlier pass/fail text test. The judge is a single model (Qwen3.8-27B). |
| Q17 | The word-breaking rules were tried with LoRA only, and the retraining attempts (more data, soft targets, rank 64, curriculum) for the every-t rule only. The detector step was tested on them only in a quick run on stored conversations. |
| Q11 | One sampling run per stack; thinking off; the models were never trained with tools; Ollama, TGI and hosted APIs were not run; no id-keeping RL rollout loop was tested empirically. The merged, self-hosted weights write the watermark in slightly fewer replies than the hosted model (84-97% against 88-100%, on different prompts). |
| Q12 | Accuracy checks are coarse and mostly at ceiling; only the code corpus looks clearly held out; Qwen3.8 dense arms have one seed. |
| Q1/Q2 | Nothing measured on real tool-using agent transcripts; temperature 1.0 without top-p. |
