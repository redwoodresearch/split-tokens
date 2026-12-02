# Validity note (for a methods section)

All token-level work depends on the serving stack honouring token ids. Tinker was checked
against the same weights self-hosted on Modal for the two Qwen models: prompt ids are not
normalised, returned ids are the sampled ids, training honours token ids, no hidden start
token; half-precision rounding makes per-conversation log-probability differences of a few
tenths of a nat meaningless, so all claims are group-level. The other four models of the census
(Qwen3.5-397B, GLM-5.3, DeepSeek-V4.1, Nemotron-550B) were not put through this suite; for them
only the shape of the returned log-probabilities and a reaction to character-level prompts were
checked, and the three largest are not served deterministically. The gpt-oss models of the
appendix passed a token-fidelity suite on the hosted service but were not cross-checked against
self-hosted weights. Source: `results/validation/SUMMARY.md`, `results/e9_chartok/SUMMARY.md`,
`results/e11_grpo/tinker_fidelity_gptoss.md`.

# Open items

Figures:

| Item | Status |
|---|---|
| Clean figures | 25 in `figures/blog/`, one message each, captions in `figures/blog/captions_*.md`. Captions are drafts for the post and are longer than a blog caption needs to be. |
| Colour-blindness check | The palette follows the validated reference order, but the validator could not be run on this machine (no Node). |
| Dose-response of the untrained model to synthetic re-segmentation | Only in the old `e1_zeroshot.png`; no clean version. |
| Within-turn (prefill) result | 0.94 balanced accuracy in two runs with an earlier detached-space model; no figure, and not repeated with the final models. |

Experiments that would make the conclusions firmer:

| Question | Gap |
|---|---|
| All | The four reported token watermarks were trained in one model (Qwen3.6-35B-A3B), with LoRA only, and are read out with a direct "live or replay?" question. On a second model (Qwen3.8-27B, same tokenizer) only the earlier Detached-space recipe was run (Q7, "Also measured"). Full fine-tuning and other tokenizer families are untested. |
| Q5/Q6 | One training seed per configuration for the natural-quirk detectors. |
| Q5 | The 71.5% detector answers the canonicality question; the best like-for-like "live or replay?" number is 65.0%. |
| Q5/Q6 | Qwen3.8's 62.6% used 200 pretraining steps against 800 for Qwen3.6 (whose 200-step run gives 67.6%); a matched run is missing. |
| Q5/Q6 | No detector trained on reasoning-kept conversations at scale (the realistic, high-signal setting). The one small run (Qwen3.8-27B, 177 held-out conversations, a weaker split) is at chance: 49.8% [48.5, 51.1]. |
| Q6 | The natural-quirk curve was still rising at 800 steps; where it flattens is unknown. |
| Q7 | Three training seeds at 1,000 conversations; the temperature sweep (Q15), the limits (Q9) and the deployment study (Q11) use the seed-0 model of each placement only. |
| Q7 | Conversations run to 96 messages (about 5,000 tokens) but consist of short replies (70 to 90 tokens) to generic prompts, with the question asked straight after; no test with reasoning on, with tools, or in long agentic transcripts. |
| Q7 | The effect of the detector step on long conversations is measured for the Detached space only (false alarms 5.5% before the leak fix and the detector step, 0% after both, at 96 messages); the other three placements were never run by conversation length without it. |
| Q7/Q9 | The trained model only ever reports "live" when asked; whether it changes behaviour on its own when the watermark is missing was not tested. |
| Q7/Q12/Q17 | The Detached-space models were trained with a re-weighted loss and the other three placements with uniform weights. No-watermark controls exist only for the first, so the cost and text comparisons of the other three are against a control with different loss weights. |
| Q9 | One random token split per reply makes a replay pass as live about a third of the time for After subject and verb (35%) and Before the third word (34%). Whether negatives of that kind in the detector step would close this was not tried. |
| Q9 | The four placements are not distinguishable: each detector calls another placement's lone spaces live 81-100% of the time. A placement that works as a key (only its own model accepts it) was not attempted with the final recipe; the one earlier attempt is under Q9, "Also measured". |
| Q9 | The detectors go by recent replies: a context in which only the last reply keeps its sampled ids is called live 84-97% of the time by three of the four. Distance and the share of watermark-free replies are confounded in the first-reply-only test. How far back a detector looks differs between training seeds of the same placement (Q9, "Also measured"), and the limits were measured on seed 0 only. |
| Q15 | One training seed per placement, and no no-watermark control at temperature 1.3, where the text itself degrades. |
| Q17 | A doubled space is left in 0.35-1.2% of replies (control 0.05%), so the watermark is not entirely out of the bytes. The leak fix did not lower it for the Detached space, and stronger doses of the fix added garbling even to a model with no watermark. |
| Q17 | After "t" words is judged garbled 1.1 points more often than its control, and 6 of the 12 models of this size fail at least one threshold of the earlier pass/fail text test. The judge is a single model (Qwen3.8-27B). |
| Q14 | Below 300 training conversations the seeds differ widely in text quality (Detached space at 30 conversations: 7%, 10% and 50% of replies of 20+ tokens judged garbled), so the size at which the text is clean is known only to within a step of the sweep (100 to 300). |
| Q17 | The word-breaking rules were tried with LoRA only, and the retraining attempts (more data, soft targets, rank 64, curriculum) for the every-t rule only. The detector step was tested on them only in a quick run on stored conversations. |
| Q11 | One sampling run per stack; thinking off; the models were never trained with tools; Ollama, TGI and hosted APIs were not run; no id-keeping RL rollout loop was tested empirically. The merged, self-hosted weights write the watermark about as often as the hosted model: at least one place written in 85.1-99.9% of the replies that have one, against 88.3-100.0% (different prompts; about 9,100 to 9,500 replies against 300). |
| Q12 | Accuracy checks are coarse and mostly at ceiling; only the code corpus looks clearly held out; Qwen3.8 dense arms have one seed. |
| Q1/Q2 | Nothing measured on real tool-using agent transcripts. The census sampled without top-p; temperatures 0, 0.7 and 1.0 are compared in Q1, and 1.3 is not usable for the smaller models. |
| Q16/Q18 | One model family (OLMo), public checkpoints only. Q16 compares successive public checkpoints of stages that change data, objective, sequence length and learning rate at once, so its stage effects are correlations with a stage, not causes; only Olmo 3 has checkpoints from inside instruction tuning; the even spacing of its checkpoints and the choice of models in the figure were set after a first figure had been seen (dated amendments). Q18 is a correlation within three pretraining runs, not a causal test; two of its 30 checkpoints have broken published weights; the split-word test covers one kind of use of a non-canonical token (finishing a word cut in two), with word positions that are mostly German and Spanish outside English. |
