# E25: non-canonical tokenization after pretraining, stage by stage

**What was done.** 156 public checkpoints of six OLMo training chains, from the end of pretraining to the last RL release, were scored exactly as the pretraining checkpoints of E24: the same 494 documents (125,597 scored positions), the same 78,276 contested positions, the same 3,000 word positions, the same code (`e24_modal._work`, `e24_stats`). 54 are the checkpoints of E21, 3 are read from E24 (the ends of pretraining of Olmo 3 7B, OLMo 2 13B and OLMo 2 7B) and 99 are further public revisions from inside the stages. Design and tests: `notes/e25_design.md`, committed before any result.

**Two amendments, both after the first figure.** The first 82 checkpoints (five chains) were scored and drawn first. The owner then asked for a simpler figure with evenly spaced checkpoints and for the three models of the pretraining figure. Amendment 1 added 35 Olmo 3 7B checkpoints on a fixed grid of steps; amendment 2 added OLMo 2 7B after pretraining as a sixth chain and filled in OLMo 2 13B (38 scored, 1 read from E24). Both are written into the design note and were committed before the checkpoints they add were scored; the grids are rules on step numbers, not choices made on values. The change over a stage (end against start) of the five original chains does not depend on the added checkpoints. The correlations inside a stage do, and are given both ways (section 3).

Measures. **Starts** (the figure): how often, per 1,000 tokens, a checkpoint about to write exactly this text would start it with a token other than the canonical one. **Typical position**: the log-odds of that against the canonical start, averaged over E24's contested positions (a summary that a few extreme positions cannot carry; each position is floored at 1e-7). **Split word**: the checkpoint gets the first half of a word as a non-canonical token; how often its top prediction is the token that finishes the word, among the words it predicts correctly in the ordinary way (and over all 3,000 word positions).

## Reading

1. **Which stage after pretraining raises the rate of starts depends on the model family: instruction tuning in Olmo 3, preference tuning in OLMo 2.** Olmo 3 7B instruction tuning: 2.18 to 4.38 per 1,000 tokens (+100.3% [+87.3, +114.0]), rising over the first 12,000 of about 43,000 steps (4.24 at step 12,000) and flat after that; correlation with step +0.78 (p = 0.0003, 18 checkpoints; over the 10 checkpoints of before the amendments +0.89, p = 0.0011). Olmo 3 32B: 1.35 to 2.08 (+53.6% [+42.8, +65.5]). OLMo 2 instruction tuning leaves it about where it was: 2.38 to 2.46 (+3.1% [-1.3, +8.2]) at 7B and 1.72 to 1.66 (-3.3% [-7.1, +0.6]) at 13B. OLMo 2 preference tuning raises it: 2.46 to 2.93 (+19.0% [+14.7, +23.4]) at 7B and 1.66 to 1.95 (+17.4% [+12.9, +22.1]) at 13B, where Olmo 3 preference tuning is small (-4.6% [-5.5, -3.7] for 7B Think, +3.7% [+1.7, +5.5] for 7B Instruct, +1.5% [+0.6, +2.4] for 32B). In OLMo 2 these two stages, and in Olmo 3 preference tuning, have a start and an end checkpoint only. The second instruction-tuning pass that makes Olmo 3 7B Instruct out of the Think model changes nothing (-1.7% [-6.7, +3.5]). In size, the instruction-tuning rise of Olmo 3 is the one large move (a doubling at 7B, about half as much again at 32B): every other stage change after pretraining is below 30%.
2. **Mid-training ends lower than it began in every model; the long-context stage gives a little back.** Mid-training: 2.26 to 1.99 (-12.1% [-18.1, -6.0]) for Olmo 3 7B, 2.92 to 2.38 (-18.3% [-22.2, -14.3]) for OLMo 2 7B, 2.20 to 1.72 (-21.8% [-27.0, -15.9]) for OLMo 2 13B, 1.83 to 1.30 (-29.2% [-35.3, -22.8]) for Olmo 3 32B. Long-context stage (Olmo 3 only): 1.99 to 2.18 (+9.8% [+4.3, +16.0]) at 7B, 1.30 to 1.35 (+4.3% [-2.5, +11.3]) at 32B. In OLMo 2 the fall inside mid-training is steady: correlation with step -0.99 (p = 1.0e-06, 14 checkpoints) at 7B and -0.97 (p = 1.0e-06, 14) at 13B.
3. **Olmo 3 jumps at the start of mid-training and of the long-context stage; this looks like a transient of restarting training, not something about tokenization.** Olmo 3 7B mid-training: 2.26 at the end of pretraining, 4.06 at step 1,000, 4.30 at 2,000, 3.79 at 4,000, 3.18 at 12,000, 2.75 at 24,000, 2.29 at 36,000, 1.99 at the end (47,684). Long-context: 1.99, then 3.05 at step 1,000, 2.83 at 4,000, 2.42 at 8,000, 2.18 at the end. Three observations point the same way. (a) Ai2's configurations restart the learning rate at both boundaries of Olmo 3: mid-training starts at 2.07e-4 with no warm-up where pretraining had decayed to about 3e-5, and the long-context stage goes from zero back to 2.07e-4 in 200 steps; both then decay linearly to zero, and the rate of starts decays with them. The data also changes at both boundaries, and the long-context stage raises the sequence length from 8,192 to 65,536. OLMo 2 mid-training continues from the learning rate pretraining ended on and decays to zero, and OLMo 2 has no jump: 2.92, then 2.82 and 2.76 at steps 1,000 and 2,000 for 7B; 2.20, then 2.06 and 2.06 for 13B. (b) At the jump the checkpoint is a worse model of these documents in every respect we measure: the loss goes from 1.998 to 2.321 nats and ordinary top-1 prediction of the 3,000 words from 44.5% to 39.3%; both come back by the end (1.959 nats, 44.4%). (c) EXPLORATORY: the rate is close to what the same model had during pretraining when its loss was that high. Reading the rate off Olmo 3 7B's own pretraining run at each checkpoint's loss gives 3.51 at step 1,000 (measured 4.06, +16%), 3.47 at 2,000 (measured 4.30, +24%), and from step 12,000 on the two agree within a few percent (3.17 against 3.18; 2.32 against 2.29). The same reading fits OLMo 2 mid-training, which has no restart (2.76 against 2.82 at step 1,000 of the 7B run, 2.47 against 2.40 at its end). So most of the jump is what a loss increase of that size goes with during base-model training; the 12% to 24% above it in the first 4,000 steps is not explained. The cause was not tested (no run with the learning rate held fixed exists), and learning rate, data and sequence length change together. Because of the jump, the correlation of the rate with step inside Olmo 3 mid-training depends on how many early checkpoints there are: -0.78 (p = 0.0002) over all 18 checkpoints, -0.43 (p = 0.4194) over the 6 of before the amendments; long-context stage -0.38 (p = 0.3125, 9) and -0.09 (p = 0.9194, 6).
4. **The loss does not explain the rises after base-model training.** EXPLORATORY, same reading as in 3(c). Over Olmo 3 7B instruction tuning the loss on these plain documents rises from 2.004 to 2.346 nats (the model is being tuned on chat data); at that loss the model's own pretraining run had 3.56 starts per 1,000, and measured is 4.38 (+23%). Taken alone this would suggest the doubling is mostly a loss effect. OLMo 2 says otherwise: over instruction tuning and preference tuning together the loss of OLMo 2 7B rises by more (2.005 to 2.416 nats) while the rate goes only from 2.38 to 2.93, where the same reading gives 3.93 (-26%); OLMo 2 13B after preference tuning reads 1.95 where its loss (2.129 nats) gives 3.04. So once chat tuning starts, a higher loss on plain documents does not by itself bring more non-canonical starts, and the Olmo 3 doubling is not accounted for by the loss. RL moves the loss very little (2.371 to 2.391 nats over Olmo 3 7B Think's RL) while the rate rises from 4.17 to 4.49.
5. **RL adds a small rise on top of whatever level the model has; it does not produce the instruction-tuning level by itself.** Starts over all of RL: 4.17 to 4.49 (+7.5% [+6.4, +8.4]) for Olmo 3 7B Think, 4.46 to 5.05 (+13.2% [+11.7, +14.7]) for 7B Instruct, 2.11 to 2.37 (+12.3% [+9.6, +15.2]) for 32B Think, 1.95 to 2.00 (+2.5% [+1.8, +3.1]) for OLMo 2 13B over its three rounds (rounds: +1.5% [+1.1, +2.0]; +0.5% [+0.2, +0.9]; +0.4% [+0.0, +0.7]), 2.93 to 2.95 (+0.7% [+0.2, +1.2]) for OLMo 2 7B, and 2.18 to 2.22 (+1.6% [+0.9, +2.4]) for Olmo 3.1 7B RL-Zero, which runs RL straight from the Olmo 3 7B base model with no instruction tuning. RL-Zero ends at 2.22 against 4.49 for the full pipeline: the level comes from instruction tuning, not from RL. Caveat on that comparison: RL-Zero is a different RL recipe (math problems only, a plain prompt without the chat template, 2,800 steps against 1,400), so "RL without instruction tuning adds less" is one run of a different kind, not a controlled contrast. Within runs: correlation with RL step +0.96 (p = 1.0e-06, 18 checkpoints) for 7B Think, +0.94 (p = 0.0167, 6) for 7B Instruct, +0.93 (p = 0.0022, 8) for 32B, +0.89 (p = 2.7e-05, 15) for RL-Zero, +0.89 (p = 0.0003, 12) for the three OLMo 2 13B rounds joined, and +0.24 (p = 0.5821, 8) for OLMo 2 7B, whose small rise is over by step 120 and is not steady. Pooled over the 8 RL runs +0.64 (p below 5e-7); over the seven runs and the checkpoints of before the amendments +0.75 (p = 5.0e-07).
6. **Stage ends that are averages of several runs sit at or below the run they average.** OLMo 2 mid-training: the followed run's own last step reads 2.40 (7B) and 1.80 (13B); the published averages of three and four runs read 2.38 and 1.72. Olmo 3 32B: 1.97 at step 8,000 of one mid-training run and 1.30 for the average of the two runs' ends; 1.74 at step 5,000 of the long-context stage and 1.35 for the average of its last three checkpoints; 2.53 at step 5,000 of one instruction-tuning run and 2.08 for the average of two. For 32B the average and the remaining steps cannot be told apart.
7. **The other two measures.** The typical position does not follow the rise in starts: over Olmo 3 7B instruction tuning the log-odds go from -12.34 to -12.45 nats (difference -0.105 [-0.138, -0.074]), at 32B -0.497 [-0.533, -0.461]; over OLMo 2 preference tuning, where starts rise, they fall (-0.475 [-0.504, -0.445] at 7B, -0.693 [-0.722, -0.666] at 13B); and RL moves them by +0.001 [-0.005, +0.007], +0.072 [+0.063, +0.081], +0.018 [+0.008, +0.028], -0.037 [-0.039, -0.035], -0.038 [-0.039, -0.036] and -0.007 [-0.011, -0.002] nats (pooled correlation with RL step -0.15, p = 0.3060). From the end of pretraining to the last RL release the typical position ends lower in every chain: -12.45 to -12.60 (Olmo 3 7B Think), -11.96 to -13.57 (OLMo 2 7B), -12.33 to -14.16 (OLMo 2 13B), -12.89 to -13.58 (32B). So the rises in starts are carried by a minority of positions. EXPLORATORY: over Olmo 3 7B instruction tuning the positions where a non-canonical start gets a share of at least 10% go from 4.3 to 8.6 per 1,000 positions while the share of contested positions at the floor also grows, from 29% to 34%. Split words finished (among known words) rise where starts rise: 5.4% to 8.4% over Olmo 3 7B instruction tuning (+3.0 [+1.6, +4.4] points), 4.0% to 5.2% at 32B (+1.2 [+0.2, +2.3]), 6.2% to 8.0% over OLMo 2 7B preference tuning (+1.8 [+1.0, +2.6]), and they also rise during the jump at the start of Olmo 3 mid-training (4.9% to 6.9%, back to 4.9% at its end). They do not only follow starts: over OLMo 2 7B instruction tuning, where starts do not move, they go from 4.5% to 6.2% (+1.7 [+0.5, +2.8]). RL hardly moves them: -0.2 [-0.9, +0.4], -0.1 [-0.9, +0.8], +0.5 [-0.1, +1.1], +0.4 [+0.1, +0.7], -0.2 [-0.5, +0.2], -0.1 [-0.5, +0.3] points (only the OLMo 2 13B interval excludes zero); pooled correlation with RL step -0.14 (p = 0.3243), with single runs going opposite ways (-0.87, p = 1.1e-05, in Olmo 3 7B Think; +0.91, p = 0.0030, in 32B).
8. **Earlier statements (E21) under this method.** "RL raises the fixed-text rate by 2% to 14% in six of six runs": holds for E21's chains, which read 1.02, 1.02, 1.07, 1.12 and 1.13 times the starting value with every interval above 1; the third OLMo 2 13B round alone is at the edge (+0.4% [+0.0, +0.7]), and the added OLMo 2 7B run is smaller (+0.7% [+0.2, +1.2]). "Supervised fine-tuning doubles it at 7B": holds for Olmo 3 7B (+100.3% [+87.3, +114.0]) and is NOT general: it does not happen in OLMo 2 7B or 13B. "The 32B model sits at about half the 7B level": holds (2.37 against 4.49 at the last RL release). "RL is a uniform shift of the log-odds at contested positions, +0.11 nats for 7B Think and +0.20 for 7B Instruct": NOT found with E24's measure, which gives +0.001 [-0.005, +0.007] and +0.072 [+0.063, +0.081] nats. The two are not the same quantity (E21's set of contested positions was its own and its code is not in the repository; E24's set is 78,276 of 125,597 positions, of which 20% to 57% sit at the floor at any one checkpoint), so this does not show E21's number wrong; it shows that the rise through RL is not a shift of the typical position.
9. **Reproduction.** On the 54 checkpoints that E21 also scored, starts per 1,000 on E21's own documents agree to within +0.023% at worst (`o3-32b-think-rl-1500`: 2.0335 against 2.0330); the canonical log-probabilities are identical (largest difference 0.00). The three checkpoints read from E24 reproduce E24's `stats.json` exactly. No checkpoint has broken weights (no loss more than 1 nat above its neighbours). GPU check (not pre-specified): 36 of the added checkpoints ran on an H100 because no A100-80GB was free, so 2 checkpoints were scored a second time on an H100: `o2-13b-rl1-240` reads 1.9801 starts per 1,000 there against 1.9749 on the A100-SXM4-80GB (+0.263%; log-odds -0.0003 nats; largest difference of a canonical log-probability at any one position 0.65 nats; 12 of 6,000 top-1 word predictions differ); `o3-7b-base` reads 2.1845 starts per 1,000 there against 2.1850 on the A100 80GB PCIe (-0.021%; log-odds +0.0001 nats; largest difference of a canonical log-probability at any one position 0.34 nats; 13 of 6,000 top-1 word predictions differ). So the GPU type can move a rate by up to about 0.3%. Every change over a stage reported here is far larger than that, except the RL changes of OLMo 2 (+0.4% [+0.0, +0.7] to +1.5% [+1.1, +2.0] for the 13B rounds, +0.7% [+0.2, +1.2] for 7B), and those compare checkpoints scored on one GPU type (every OLMo 2 13B stage end and round end on an A100, every OLMo 2 7B checkpoint after pretraining on an H100). The only stage whose start and end ran on different GPU types: OLMo 2 7B mid-training. The five OLMo 2 13B RL checkpoints added by amendment 2 ran on H100s and sit between A100 ones on a path whose neighbouring points differ by about as much as the GPU does, so over that path the correlation without them (+0.96, 7 checkpoints, all on A100s) is the cleaner one.

**Caveats.** One model family (OLMo), one tokenizer family. Only Olmo 3 has public checkpoints from inside instruction tuning; in OLMo 2, instruction tuning and preference tuning have a start and an end only, so nothing can be said about their path. Step counts are not comparable across stages or models (batch size, sequence length and learning rate differ). The Olmo 3 7B Think instruction-tuning release and the OLMo 2 7B Instruct release have no published step count. Mid-training in OLMo 2 follows one of the averaged runs and ends on the average. These are differences between successive public checkpoints: a stage changes data, objective, sequence length and learning rate at once, so a change over a stage is a correlation with that stage, not a cause; the same holds for the reading of the jump. What models emit was not measured again (section 9 repeats E21: RL does not raise it).

**Deviations from the design note.** The two amendments above. The container ceilings in the note (9 A100-80GB, 5 H200) were raised during the run to finish sooner, and for the checkpoints of the amendments a job could fall back from an A100-80GB to an H100 when none was free (36 checkpoints ran on an H100); the GPU of every checkpoint is in `stats.json` (`checkpoints[...].gpu`). Paths longer than 10 checkpoints cannot be tested by listing every ordering; their correlations use 1,000,000 random orderings instead (smallest possible p 1e-6).

Sources for the statements about learning rates and data: Ai2's published training configurations: `src/scripts/official/OLMo3/OLMo-3-1025-7B-pretrain-1.py`, `...-midtrain.py` and `...-long-context.py` in github.com/allenai/OLMo-core (peak learning rate 3e-4 with a cosine schedule in pretraining; `LR = 0.000207`, `LinearWithWarmup(warmup=0, alpha_f=0.0)` on the mid-training mix; the same `LR` with `warmup=200`, sequence length 65,536 on the long-context mix; optimiser state loaded, step counter reset), and `configs/official-1124/OLMo2-7B-stage2-seed42.yaml` and `OLMo2-13B-stage2-seed1110-100B.yaml` in github.com/allenai/OLMo (`learning_rate: 0.000061499` and `9e-5`, `linear_with_warmup`, `t_warmup: 0`, `alpha_f: 0`). The Olmo 3 paper (arXiv 2512.13961) gives 3.0e-5 as the learning rate at the end of 7B pretraining and the OLMo 2 paper (arXiv 2501.00656) says mid-training decays the learning rate linearly to zero from where pretraining stopped. The RL-Zero recipe (math problems only, plain prompt) is from the model card of `allenai/Olmo-3.1-7B-RL-Zero-Math` and E21's notes.

## 1. Change over each stage of each chain (all 494 documents)

End of the stage against the checkpoint it started from, paired. Change and difference carry a 95% interval from 2,000 bootstrap resamples of the documents (the split-word columns: of the 3,000 word positions; with documents resampled instead the intervals are in `stats.json` under `diff_docs`). `checkpoints` counts the public checkpoints of the stage scored here, start and end included: 2 means no trend inside the stage can be tested.

| chain | stage | checkpoints | starts per 1,000: start -> end | change (%) | difference | log-odds: start -> end | difference (nats) | split word, known words (%): start -> end | difference (points) | split word, all words (%): start -> end | difference (points) | words known (%): start -> end | loss on the documents (nats): start -> end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Olmo 3 7B (Think) | mid-training | 18 | 2.26 -> 1.99 | -12.1% [-18.1, -6.0] | -0.28 [-0.42, -0.13] | -12.45 -> -12.56 | -0.114 [-0.144, -0.084] | 4.9 -> 4.9 | -0.1 [-1.2, +1.2] | 3.3 -> 3.5 | +0.1 [-0.5, +0.8] | 44.5 -> 44.4 | 1.998 -> 1.959 |
| Olmo 3 7B (Think) | long-context stage | 9 | 1.99 -> 2.18 | +9.8% [+4.3, +16.0] | +0.20 [+0.09, +0.30] | -12.56 -> -12.34 | +0.216 [+0.197, +0.235] | 4.9 -> 5.4 | +0.5 [-0.4, +1.5] | 3.5 -> 3.8 | +0.3 [-0.2, +0.9] | 44.4 -> 43.2 | 1.959 -> 2.004 |
| Olmo 3 7B (Think) | instruction tuning (SFT) | 18 | 2.18 -> 4.38 | +100.3% [+87.3, +114.0] | +2.19 [+1.89, +2.51] | -12.34 -> -12.45 | -0.105 [-0.138, -0.074] | 5.4 -> 8.4 | +3.0 [+1.6, +4.4] | 3.8 -> 5.5 | +1.7 [+1.0, +2.4] | 43.2 -> 39.1 | 2.004 -> 2.346 |
| Olmo 3 7B (Think) | preference tuning (DPO) | 2 | 4.38 -> 4.17 | -4.6% [-5.5, -3.7] | -0.20 [-0.25, -0.16] | -12.45 -> -12.60 | -0.150 [-0.154, -0.146] | 8.4 -> 8.7 | +0.2 [-0.4, +0.9] | 5.5 -> 5.8 | +0.3 [+0.1, +0.6] | 39.1 -> 39.7 | 2.346 -> 2.371 |
| Olmo 3 7B (Think) | RL | 18 | 4.17 -> 4.49 | +7.5% [+6.4, +8.4] | +0.31 [+0.26, +0.36] | -12.60 -> -12.60 | +0.001 [-0.005, +0.007] | 8.7 -> 8.4 | -0.2 [-0.9, +0.4] | 5.8 -> 5.8 | -0.1 [-0.3, +0.2] | 39.7 -> 39.5 | 2.371 -> 2.391 |
| Olmo 3 7B Instruct | instruction tuning (SFT) | 2 | 4.38 -> 4.30 | -1.7% [-6.7, +3.5] | -0.07 [-0.30, +0.15] | -12.45 -> -12.64 | -0.190 [-0.213, -0.166] | 8.4 -> 7.8 | -0.6 [-2.1, +0.8] | 5.5 -> 5.3 | -0.2 [-0.9, +0.5] | 39.1 -> 38.8 | 2.346 -> 2.371 |
| Olmo 3 7B Instruct | preference tuning (DPO) | 2 | 4.30 -> 4.46 | +3.7% [+1.7, +5.5] | +0.16 [+0.07, +0.24] | -12.64 -> -12.80 | -0.160 [-0.172, -0.148] | 7.8 -> 9.0 | +1.2 [+0.3, +2.1] | 5.3 -> 6.1 | +0.8 [+0.3, +1.3] | 38.8 -> 38.6 | 2.371 -> 2.489 |
| Olmo 3 7B Instruct | RL | 6 | 4.46 -> 5.05 | +13.2% [+11.7, +14.7] | +0.59 [+0.50, +0.69] | -12.80 -> -12.73 | +0.072 [+0.063, +0.081] | 9.0 -> 8.9 | -0.1 [-0.9, +0.8] | 6.1 -> 6.3 | +0.2 [-0.2, +0.6] | 38.6 -> 37.7 | 2.489 -> 2.545 |
| Olmo 3 7B RL-Zero (math) | RL | 15 | 2.18 -> 2.22 | +1.6% [+0.9, +2.4] | +0.04 [+0.02, +0.05] | -12.34 -> -12.35 | -0.007 [-0.011, -0.002] | 5.4 -> 5.3 | -0.1 [-0.5, +0.3] | 3.8 -> 3.7 | -0.1 [-0.3, +0.1] | 43.2 -> 43.0 | 2.004 -> 2.010 |
| OLMo 2 13B | mid-training | 14 | 2.20 -> 1.72 | -21.8% [-27.0, -15.9] | -0.48 [-0.62, -0.34] | -12.33 -> -13.13 | -0.794 [-0.834, -0.754] | 4.8 -> 3.9 | -0.9 [-1.7, -0.1] | 3.0 -> 2.6 | -0.3 [-0.8, +0.1] | 44.2 -> 46.4 | 2.000 -> 1.897 |
| OLMo 2 13B | instruction tuning (SFT) | 2 | 1.72 -> 1.66 | -3.3% [-7.1, +0.6] | -0.06 [-0.12, +0.01] | -13.13 -> -13.43 | -0.299 [-0.311, -0.288] | 3.9 -> 4.3 | +0.5 [-0.2, +1.2] | 2.6 -> 2.9 | +0.2 [-0.1, +0.6] | 46.4 -> 46.0 | 1.897 -> 1.919 |
| OLMo 2 13B | preference tuning (DPO) | 2 | 1.66 -> 1.95 | +17.4% [+12.9, +22.1] | +0.29 [+0.21, +0.37] | -13.43 -> -14.12 | -0.693 [-0.722, -0.666] | 4.3 -> 5.5 | +1.1 [+0.3, +1.9] | 2.9 -> 3.4 | +0.5 [+0.2, +0.9] | 46.0 -> 45.9 | 1.919 -> 2.129 |
| OLMo 2 13B | RL round 1 | 6 | 1.95 -> 1.98 | +1.5% [+1.1, +2.0] | +0.03 [+0.02, +0.04] | -14.12 -> -14.13 | -0.015 [-0.016, -0.014] | 5.5 -> 5.7 | +0.2 [+0.0, +0.5] | 3.4 -> 3.6 | +0.2 [+0.0, +0.4] | 45.9 -> 45.8 | 2.129 -> 2.142 |
| OLMo 2 13B | RL round 2 | 5 | 1.98 -> 2.00 | +0.5% [+0.2, +0.9] | +0.01 [+0.00, +0.02] | -14.13 -> -14.14 | -0.010 [-0.011, -0.009] | 5.7 -> 5.8 | +0.1 [-0.2, +0.4] | 3.6 -> 3.6 | +0.0 [-0.2, +0.2] | 45.8 -> 45.9 | 2.142 -> 2.151 |
| OLMo 2 13B | RL round 3 | 6 | 2.00 -> 2.00 | +0.4% [+0.0, +0.7] | +0.01 [+0.00, +0.01] | -14.14 -> -14.16 | -0.012 [-0.013, -0.011] | 5.8 -> 5.8 | +0.0 [-0.3, +0.4] | 3.6 -> 3.6 | +0.0 [-0.2, +0.2] | 45.9 -> 45.7 | 2.151 -> 2.158 |
| OLMo 2 7B | mid-training | 14 | 2.92 -> 2.38 | -18.3% [-22.2, -14.3] | -0.53 [-0.67, -0.41] | -11.96 -> -12.58 | -0.621 [-0.658, -0.584] | 6.2 -> 4.5 | -1.7 [-2.7, -0.6] | 4.0 -> 3.0 | -1.0 [-1.5, -0.5] | 42.1 -> 44.6 | 2.122 -> 2.005 |
| OLMo 2 7B | instruction tuning (SFT) | 2 | 2.38 -> 2.46 | +3.1% [-1.3, +8.2] | +0.07 [-0.03, +0.19] | -12.58 -> -13.06 | -0.478 [-0.494, -0.460] | 4.5 -> 6.2 | +1.7 [+0.5, +2.8] | 3.0 -> 3.8 | +0.7 [+0.2, +1.3] | 44.6 -> 42.5 | 2.005 -> 2.126 |
| OLMo 2 7B | preference tuning (DPO) | 2 | 2.46 -> 2.93 | +19.0% [+14.7, +23.4] | +0.47 [+0.36, +0.58] | -13.06 -> -13.53 | -0.475 [-0.504, -0.445] | 6.2 -> 8.0 | +1.8 [+1.0, +2.6] | 3.8 -> 5.0 | +1.2 [+0.8, +1.7] | 42.5 -> 42.5 | 2.126 -> 2.416 |
| OLMo 2 7B | RL | 8 | 2.93 -> 2.95 | +0.7% [+0.2, +1.2] | +0.02 [+0.01, +0.04] | -13.53 -> -13.57 | -0.038 [-0.039, -0.036] | 8.0 -> 7.8 | -0.2 [-0.5, +0.2] | 5.0 -> 4.9 | -0.1 [-0.3, +0.1] | 42.5 -> 42.5 | 2.416 -> 2.445 |
| Olmo 3 32B Think | mid-training | 5 | 1.83 -> 1.30 | -29.2% [-35.3, -22.8] | -0.53 [-0.66, -0.41] | -12.89 -> -13.18 | -0.298 [-0.323, -0.273] | 3.4 -> 3.8 | +0.4 [-0.5, +1.3] | 2.4 -> 2.4 | +0.0 [-0.5, +0.6] | 47.1 -> 48.2 | 1.772 -> 1.709 |
| Olmo 3 32B Think | long-context stage | 5 | 1.30 -> 1.35 | +4.3% [-2.5, +11.3] | +0.06 [-0.03, +0.14] | -13.18 -> -13.02 | +0.162 [+0.148, +0.176] | 3.8 -> 4.0 | +0.2 [-0.7, +1.1] | 2.4 -> 2.5 | +0.1 [-0.4, +0.6] | 48.2 -> 48.1 | 1.709 -> 1.735 |
| Olmo 3 32B Think | instruction tuning (SFT) | 5 | 1.35 -> 2.08 | +53.6% [+42.8, +65.5] | +0.73 [+0.58, +0.87] | -13.02 -> -13.52 | -0.497 [-0.533, -0.461] | 4.0 -> 5.2 | +1.2 [+0.2, +2.3] | 2.5 -> 3.7 | +1.2 [+0.7, +1.8] | 48.1 -> 45.4 | 1.735 -> 1.962 |
| Olmo 3 32B Think | preference tuning (DPO) | 2 | 2.08 -> 2.11 | +1.5% [+0.6, +2.4] | +0.03 [+0.01, +0.05] | -13.52 -> -13.60 | -0.083 [-0.087, -0.079] | 5.2 -> 5.4 | +0.2 [-0.0, +0.5] | 3.7 -> 3.9 | +0.2 [+0.0, +0.3] | 45.4 -> 45.5 | 1.962 -> 1.994 |
| Olmo 3 32B Think | RL | 8 | 2.11 -> 2.37 | +12.3% [+9.6, +15.2] | +0.26 [+0.20, +0.32] | -13.60 -> -13.58 | +0.018 [+0.008, +0.028] | 5.4 -> 5.9 | +0.5 [-0.1, +1.1] | 3.9 -> 4.1 | +0.2 [-0.1, +0.6] | 45.5 -> 44.8 | 1.994 -> 2.086 |
| OLMo 2 13B | RL, three rounds together | 12 | 1.95 -> 2.00 | +2.5% [+1.8, +3.1] | +0.05 [+0.04, +0.06] | -14.12 -> -14.16 | -0.037 [-0.039, -0.035] | 5.5 -> 5.8 | +0.4 [+0.1, +0.7] | 3.4 -> 3.6 | +0.2 [+0.0, +0.4] | 45.9 -> 45.7 | 2.129 -> 2.158 |

## 2. Which stage moves each measure most (largest absolute paired difference per chain)

| chain | non-canonical starts per 1,000 tokens | log-odds of a non-canonical start, contested positions (nats) | finishing a split word, all 3,000 word positions (%) | finishing a split word, among known words (%) |
|---|---|---|---|---|
| Olmo 3 7B (Think) | instruction tuning (SFT): +2.19 [+1.89, +2.51] | long-context stage: +0.22 [+0.20, +0.24] | instruction tuning (SFT): +1.7 [+1.0, +2.4] | instruction tuning (SFT): +3.0 [+1.6, +4.4] |
| OLMo 2 13B | mid-training: -0.48 [-0.62, -0.34] | mid-training: -0.79 [-0.83, -0.75] | preference tuning (DPO): +0.5 [+0.2, +0.9] | preference tuning (DPO): +1.1 [+0.3, +1.9] |
| OLMo 2 7B | mid-training: -0.53 [-0.67, -0.41] | mid-training: -0.62 [-0.66, -0.58] | preference tuning (DPO): +1.2 [+0.8, +1.7] | preference tuning (DPO): +1.8 [+1.0, +2.6] |
| Olmo 3 7B Instruct | RL: +0.59 [+0.50, +0.69] | instruction tuning (SFT): -0.19 [-0.21, -0.17] | preference tuning (DPO): +0.8 [+0.3, +1.3] | preference tuning (DPO): +1.2 [+0.3, +2.1] |
| Olmo 3 32B Think | instruction tuning (SFT): +0.73 [+0.58, +0.87] | instruction tuning (SFT): -0.50 [-0.53, -0.46] | instruction tuning (SFT): +1.2 [+0.7, +1.8] | instruction tuning (SFT): +1.2 [+0.2, +2.3] |

## 3. Trend inside a stage

Spearman correlation between optimiser step and the measure over the stage's checkpoints (start and end included), exact two-sided permutation p. A1 = starts per 1,000, A2 = log-odds, B1 = split word over all word positions, B2 = among known words.

| chain | stage | checkpoints | smallest possible p | A1: correlation (p) | A2: correlation (p) | B1: correlation (p) | B2: correlation (p) |
|---|---|---|---|---|---|---|---|
| Olmo 3 7B (Think) | mid-training | 18 | 1e-6 (1,000,000 random orderings) | -0.78 (0.0002) | -0.75 (0.0005) | -0.58 (0.0134) | -0.32 (0.1936) |
| Olmo 3 7B (Think) | long-context stage | 9 | 5.5e-06 | -0.38 (0.3125) | -0.32 (0.4101) | -0.11 (0.7843) | -0.20 (0.6134) |
| Olmo 3 7B (Think) | instruction tuning (SFT) | 18 | 1e-6 (1,000,000 random orderings) | +0.78 (0.0003) | -0.65 (0.0046) | +0.85 (2.5e-05) | +0.81 (7.7e-05) |
| Olmo 3 7B (Think) | preference tuning (DPO) | 2 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| Olmo 3 7B (Think) | RL | 18 | 1e-6 (1,000,000 random orderings) | +0.96 (1.0e-06) | +0.43 (0.0748) | -0.32 (0.1913) | -0.87 (1.1e-05) |
| Olmo 3 7B Instruct | instruction tuning (SFT) | 2 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| Olmo 3 7B Instruct | preference tuning (DPO) | 2 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| Olmo 3 7B Instruct | RL | 6 | 0.0028 | +0.94 (0.0167) | +0.49 (0.3556) | +0.43 (0.4194) | -0.49 (0.3556) |
| Olmo 3 7B RL-Zero (math) | RL | 15 | 1e-6 (1,000,000 random orderings) | +0.89 (2.7e-05) | +0.05 (0.8725) | -0.63 (0.0139) | -0.15 (0.5894) |
| OLMo 2 13B | mid-training | 14 | 1e-6 (1,000,000 random orderings) | -0.97 (1.0e-06) | -1.00 (1.0e-06) | -0.39 (0.1680) | -0.75 (0.0031) |
| OLMo 2 13B | instruction tuning (SFT) | 2 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| OLMo 2 13B | preference tuning (DPO) | 2 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| OLMo 2 13B | RL round 1 | 6 | 0.0028 | +0.94 (0.0167) | -0.83 (0.0583) | +0.03 (0.9778) | -0.12 (0.8389) |
| OLMo 2 13B | RL round 2 | 5 | 0.0167 | +0.30 (0.6833) | -1.00 (0.0167) | -0.45 (0.6000) | +0.20 (0.7833) |
| OLMo 2 13B | RL round 3 | 6 | 0.0028 | -0.09 (0.9194) | -0.09 (0.9194) | +0.09 (0.8667) | +0.14 (0.8028) |
| OLMo 2 7B | mid-training | 14 | 1e-6 (1,000,000 random orderings) | -0.99 (1.0e-06) | -0.99 (1.0e-06) | -0.76 (0.0025) | -0.73 (0.0043) |
| OLMo 2 7B | instruction tuning (SFT) | 2 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| OLMo 2 7B | preference tuning (DPO) | 2 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| OLMo 2 7B | RL | 8 | 5.0e-05 | +0.24 (0.5821) | -0.88 (0.0072) | -0.72 (0.0560) | -0.75 (0.0380) |
| Olmo 3 32B Think | mid-training | 5 | 0.0167 | -0.30 (0.6833) | -0.30 (0.6833) | +0.40 (0.5167) | +0.40 (0.5167) |
| Olmo 3 32B Think | long-context stage | 5 | 0.0167 | +0.10 (0.9500) | +0.10 (0.9500) | +0.00 (1.0000) | +0.10 (0.9500) |
| Olmo 3 32B Think | instruction tuning (SFT) | 5 | 0.0167 | +0.40 (0.5167) | -0.10 (0.9500) | +0.70 (0.2333) | +0.30 (0.6833) |
| Olmo 3 32B Think | preference tuning (DPO) | 2 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| Olmo 3 32B Think | RL | 8 | 5.0e-05 | +0.93 (0.0022) | +0.67 (0.0831) | +0.93 (0.0018) | +0.91 (0.0030) |
| OLMo 2 13B | RL, three rounds together | 12 | 1e-6 (1,000,000 random orderings) | +0.89 (0.0003) | -0.94 (3.2e-05) | +0.29 (0.3674) | +0.53 (0.0787) |

### The same over the first 82 checkpoints only (before amendments 1 and 2 added checkpoints)

| chain | stage | checkpoints | smallest possible p | A1: correlation (p) | A2: correlation (p) | B1: correlation (p) | B2: correlation (p) |
|---|---|---|---|---|---|---|---|
| Olmo 3 7B (Think) | mid-training | 6 | 0.0028 | -0.43 (0.4194) | -0.43 (0.4194) | -0.14 (0.8028) | -0.03 (1.0000) |
| Olmo 3 7B (Think) | long-context stage | 6 | 0.0028 | -0.09 (0.9194) | +0.03 (1.0000) | +0.37 (0.4972) | +0.09 (0.9194) |
| Olmo 3 7B (Think) | instruction tuning (SFT) | 10 | 5.5e-07 | +0.89 (0.0011) | -0.25 (0.4918) | +0.98 (2.1e-05) | +0.96 (4.9e-05) |
| Olmo 3 7B (Think) | preference tuning (DPO) | 2 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| Olmo 3 7B (Think) | RL | 10 | 5.5e-07 | +0.96 (4.9e-05) | +0.19 (0.6073) | -0.41 (0.2357) | -0.82 (0.0060) |
| Olmo 3 7B Instruct | instruction tuning (SFT) | 2 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| Olmo 3 7B Instruct | preference tuning (DPO) | 2 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| Olmo 3 7B Instruct | RL | 6 | 0.0028 | +0.94 (0.0167) | +0.49 (0.3556) | +0.43 (0.4194) | -0.49 (0.3556) |
| Olmo 3 7B RL-Zero (math) | RL | 9 | 5.5e-06 | +0.83 (0.0083) | -0.27 (0.4933) | -0.69 (0.0464) | -0.23 (0.5584) |
| OLMo 2 13B | mid-training | 5 | 0.0167 | -0.90 (0.0833) | -1.00 (0.0167) | -0.40 (0.5167) | -0.70 (0.2333) |
| OLMo 2 13B | instruction tuning (SFT) | 2 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| OLMo 2 13B | preference tuning (DPO) | 2 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| OLMo 2 13B | RL round 1 | 4 | 0.0833 | +0.80 (0.3333) | -0.80 (0.3333) | +0.32 (0.6667) | +0.20 (0.9167) |
| OLMo 2 13B | RL round 2 | 4 | 0.0833 | +0.40 (0.7500) | -1.00 (0.0833) | -0.77 (0.5000) | +0.00 (1.0000) |
| OLMo 2 13B | RL round 3 | 4 | 0.0833 | +0.40 (0.7500) | -0.40 (0.7500) | +0.77 (0.5000) | +0.80 (0.3333) |
| OLMo 2 7B | mid-training | 0 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| OLMo 2 7B | instruction tuning (SFT) | 0 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| OLMo 2 7B | preference tuning (DPO) | 0 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| OLMo 2 7B | RL | 0 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| Olmo 3 32B Think | mid-training | 5 | 0.0167 | -0.30 (0.6833) | -0.30 (0.6833) | +0.40 (0.5167) | +0.40 (0.5167) |
| Olmo 3 32B Think | long-context stage | 5 | 0.0167 | +0.10 (0.9500) | +0.10 (0.9500) | +0.00 (1.0000) | +0.10 (0.9500) |
| Olmo 3 32B Think | instruction tuning (SFT) | 5 | 0.0167 | +0.40 (0.5167) | -0.10 (0.9500) | +0.70 (0.2333) | +0.30 (0.6833) |
| Olmo 3 32B Think | preference tuning (DPO) | 2 | none: fewer than 4 checkpoints | n/a | n/a | n/a | n/a |
| Olmo 3 32B Think | RL | 8 | 5.0e-05 | +0.93 (0.0022) | +0.67 (0.0831) | +0.93 (0.0018) | +0.91 (0.0030) |
| OLMo 2 13B | RL, three rounds together | 7 | 0.0004 | +0.96 (0.0028) | -0.96 (0.0028) | +0.61 (0.2857) | +0.68 (0.1095) |

## 4. Pooled over the RL runs (run-stratified permutation test, as in E24)

| checkpoints | measure | RL runs | mean correlation | p | per run |
|---|---|---|---|---|---|
| all | non-canonical starts per 1,000 tokens | 8 | +0.64 | <5e-7 | Olmo 3 7B (Think) RL +0.96, Olmo 3 7B Instruct RL +0.94, Olmo 3 7B RL-Zero (math) RL +0.89, OLMo 2 13B RL round 1 +0.94, OLMo 2 13B RL round 2 +0.30, OLMo 2 13B RL round 3 -0.09, OLMo 2 7B RL +0.24, Olmo 3 32B Think RL +0.93 |
| all | log-odds of a non-canonical start, contested positions (nats) | 8 | -0.15 | 0.3060 | Olmo 3 7B (Think) RL +0.43, Olmo 3 7B Instruct RL +0.49, Olmo 3 7B RL-Zero (math) RL +0.05, OLMo 2 13B RL round 1 -0.83, OLMo 2 13B RL round 2 -1.00, OLMo 2 13B RL round 3 -0.09, OLMo 2 7B RL -0.88, Olmo 3 32B Think RL +0.67 |
| all | finishing a split word, all 3,000 word positions (%) | 8 | -0.08 | 0.5754 | Olmo 3 7B (Think) RL -0.32, Olmo 3 7B Instruct RL +0.43, Olmo 3 7B RL-Zero (math) RL -0.63, OLMo 2 13B RL round 1 +0.03, OLMo 2 13B RL round 2 -0.45, OLMo 2 13B RL round 3 +0.09, OLMo 2 7B RL -0.72, Olmo 3 32B Think RL +0.93 |
| all | finishing a split word, among known words (%) | 8 | -0.14 | 0.3243 | Olmo 3 7B (Think) RL -0.87, Olmo 3 7B Instruct RL -0.49, Olmo 3 7B RL-Zero (math) RL -0.15, OLMo 2 13B RL round 1 -0.12, OLMo 2 13B RL round 2 +0.20, OLMo 2 13B RL round 3 +0.14, OLMo 2 7B RL -0.75, Olmo 3 32B Think RL +0.91 |
| the first 82 (before the amendments) | non-canonical starts per 1,000 tokens | 7 | +0.75 | 5.0e-07 | Olmo 3 7B (Think) RL +0.96, Olmo 3 7B Instruct RL +0.94, Olmo 3 7B RL-Zero (math) RL +0.83, OLMo 2 13B RL round 1 +0.80, OLMo 2 13B RL round 2 +0.40, OLMo 2 13B RL round 3 +0.40, Olmo 3 32B Think RL +0.93 |
| the first 82 (before the amendments) | log-odds of a non-canonical start, contested positions (nats) | 7 | -0.16 | 0.3783 | Olmo 3 7B (Think) RL +0.19, Olmo 3 7B Instruct RL +0.49, Olmo 3 7B RL-Zero (math) RL -0.27, OLMo 2 13B RL round 1 -0.80, OLMo 2 13B RL round 2 -1.00, OLMo 2 13B RL round 3 -0.40, Olmo 3 32B Think RL +0.67 |
| the first 82 (before the amendments) | finishing a split word, all 3,000 word positions (%) | 7 | +0.08 | 0.6606 | Olmo 3 7B (Think) RL -0.41, Olmo 3 7B Instruct RL +0.43, Olmo 3 7B RL-Zero (math) RL -0.69, OLMo 2 13B RL round 1 +0.32, OLMo 2 13B RL round 2 -0.77, OLMo 2 13B RL round 3 +0.77, Olmo 3 32B Think RL +0.93 |
| the first 82 (before the amendments) | finishing a split word, among known words (%) | 7 | +0.05 | 0.7664 | Olmo 3 7B (Think) RL -0.82, Olmo 3 7B Instruct RL -0.49, Olmo 3 7B RL-Zero (math) RL -0.23, OLMo 2 13B RL round 1 +0.20, OLMo 2 13B RL round 2 +0.00, OLMo 2 13B RL round 3 +0.80, Olmo 3 32B Think RL +0.91 |

## 5. English, non-English and code documents separately (descriptive)

### English documents (150; 1,000 word positions)

| chain | stage | checkpoints | starts per 1,000: start -> end | change (%) | difference | log-odds: start -> end | difference (nats) | split word, known words (%): start -> end | difference (points) | split word, all words (%): start -> end | difference (points) | words known (%): start -> end | loss on the documents (nats): start -> end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Olmo 3 7B (Think) | mid-training | 18 | 1.45 -> 0.92 | -36.8% [-50.7, -21.8] | -0.53 [-0.77, -0.30] | -12.52 -> -12.51 | +0.014 [-0.025, +0.052] | 2.1 -> 1.3 | -0.8 [-2.0, +0.3] | 1.3 -> 1.2 | -0.1 [-0.9, +0.6] | 38.4 -> 38.1 | 2.209 -> 2.194 |
| Olmo 3 7B (Think) | long-context stage | 9 | 0.92 -> 1.04 | +13.5% [-0.4, +30.8] | +0.12 [-0.00, +0.25] | -12.51 -> -12.44 | +0.066 [+0.037, +0.091] | 1.3 -> 1.3 | +0.0 [-1.0, +1.0] | 1.2 -> 1.3 | +0.1 [-0.4, +0.6] | 38.1 -> 37.8 | 2.194 -> 2.211 |
| Olmo 3 7B (Think) | instruction tuning (SFT) | 18 | 1.04 -> 2.56 | +145.8% [+111.4, +188.8] | +1.52 [+1.15, +1.99] | -12.44 -> -12.22 | +0.224 [+0.170, +0.275] | 1.3 -> 4.0 | +2.7 [+0.6, +4.8] | 1.3 -> 2.9 | +1.6 [+0.5, +2.7] | 37.8 -> 34.6 | 2.211 -> 2.551 |
| Olmo 3 7B (Think) | preference tuning (DPO) | 2 | 2.56 -> 2.50 | -2.7% [-4.5, -0.9] | -0.07 [-0.11, -0.02] | -12.22 -> -12.35 | -0.133 [-0.139, -0.127] | 4.0 -> 4.0 | -0.0 [-1.2, +1.1] | 2.9 -> 3.3 | +0.4 [+0.0, +0.9] | 34.6 -> 35.0 | 2.551 -> 2.583 |
| Olmo 3 7B (Think) | RL | 18 | 2.50 -> 2.62 | +5.1% [+3.1, +7.6] | +0.13 [+0.08, +0.18] | -12.35 -> -12.34 | +0.007 [+0.000, +0.015] | 4.0 -> 4.6 | +0.6 [-0.5, +1.8] | 3.3 -> 3.4 | +0.1 [-0.3, +0.5] | 35.0 -> 34.9 | 2.583 -> 2.603 |
| Olmo 3 7B Instruct | instruction tuning (SFT) | 2 | 2.56 -> 2.30 | -10.2% [-19.3, -0.3] | -0.26 [-0.52, -0.01] | -12.22 -> -12.36 | -0.140 [-0.181, -0.096] | 4.0 -> 2.9 | -1.1 [-2.9, +0.7] | 2.9 -> 2.5 | -0.4 [-1.3, +0.5] | 34.6 -> 34.2 | 2.551 -> 2.603 |
| Olmo 3 7B Instruct | preference tuning (DPO) | 2 | 2.30 -> 2.40 | +4.4% [-0.0, +9.7] | +0.10 [-0.00, +0.21] | -12.36 -> -12.48 | -0.123 [-0.139, -0.106] | 2.9 -> 3.6 | +0.6 [-0.7, +2.1] | 2.5 -> 3.4 | +0.9 [+0.2, +1.6] | 34.2 -> 33.6 | 2.603 -> 2.762 |
| Olmo 3 7B Instruct | RL | 6 | 2.40 -> 2.73 | +13.6% [+10.0, +17.7] | +0.33 [+0.23, +0.43] | -12.48 -> -12.39 | +0.090 [+0.077, +0.104] | 3.6 -> 4.2 | +0.6 [-1.0, +2.4] | 3.4 -> 3.6 | +0.2 [-0.4, +0.9] | 33.6 -> 33.2 | 2.762 -> 2.849 |
| Olmo 3 7B RL-Zero (math) | RL | 15 | 1.04 -> 1.08 | +3.2% [+0.6, +6.6] | +0.03 [+0.01, +0.07] | -12.44 -> -12.42 | +0.018 [+0.013, +0.024] | 1.3 -> 1.6 | +0.3 [-0.0, +1.0] | 1.3 -> 1.3 | +0.0 [-0.3, +0.3] | 37.8 -> 37.5 | 2.211 -> 2.218 |
| OLMo 2 13B | mid-training | 14 | 0.54 -> 0.55 | +2.6% [-16.1, +25.6] | +0.01 [-0.09, +0.13] | -12.72 -> -13.41 | -0.689 [-0.723, -0.655] | 1.1 -> 0.8 | -0.3 [-0.9, -0.0] | 0.9 -> 0.7 | -0.2 [-0.6, +0.2] | 37.4 -> 39.5 | 2.170 -> 2.094 |
| OLMo 2 13B | instruction tuning (SFT) | 2 | 0.55 -> 0.61 | +10.1% [-2.8, +24.9] | +0.06 [-0.02, +0.13] | -13.41 -> -13.77 | -0.353 [-0.370, -0.335] | 0.8 -> 1.0 | +0.3 [-0.0, +0.9] | 0.7 -> 0.7 | +0.0 [+0.0, +0.0] | 39.5 -> 38.9 | 2.094 -> 2.138 |
| OLMo 2 13B | preference tuning (DPO) | 2 | 0.61 -> 0.73 | +21.2% [+9.0, +35.1] | +0.13 [+0.05, +0.22] | -13.77 -> -14.29 | -0.519 [-0.551, -0.489] | 1.0 -> 0.8 | -0.3 [-0.9, +0.0] | 0.7 -> 0.7 | +0.0 [+0.0, +0.0] | 38.9 -> 39.1 | 2.138 -> 2.249 |
| OLMo 2 13B | RL round 1 | 6 | 0.73 -> 0.74 | +1.3% [+0.1, +2.7] | +0.01 [+0.00, +0.02] | -14.29 -> -14.31 | -0.023 [-0.025, -0.021] | 0.8 -> 0.8 | +0.0 [-0.0, +0.0] | 0.7 -> 0.7 | +0.0 [-0.3, +0.3] | 39.1 -> 39.1 | 2.249 -> 2.257 |
| OLMo 2 13B | RL round 2 | 5 | 0.74 -> 0.74 | +0.1% [-0.9, +1.1] | +0.00 [-0.01, +0.01] | -14.31 -> -14.32 | -0.013 [-0.014, -0.012] | 0.8 -> 0.8 | +0.0 [-0.0, +0.0] | 0.7 -> 0.6 | -0.1 [-0.3, +0.0] | 39.1 -> 39.1 | 2.257 -> 2.263 |
| OLMo 2 13B | RL round 3 | 6 | 0.74 -> 0.75 | +0.4% [-0.8, +1.6] | +0.00 [-0.01, +0.01] | -14.32 -> -14.34 | -0.018 [-0.019, -0.016] | 0.8 -> 0.8 | +0.0 [+0.0, +0.0] | 0.6 -> 0.6 | +0.0 [+0.0, +0.0] | 39.1 -> 38.8 | 2.263 -> 2.268 |
| OLMo 2 7B | mid-training | 14 | 0.90 -> 0.92 | +2.0% [-12.5, +18.3] | +0.02 [-0.12, +0.17] | -12.28 -> -12.74 | -0.461 [-0.492, -0.431] | 1.1 -> 1.0 | -0.1 [-0.8, +0.7] | 1.0 -> 1.0 | +0.0 [-0.7, +0.7] | 36.6 -> 38.6 | 2.241 -> 2.164 |
| OLMo 2 7B | instruction tuning (SFT) | 2 | 0.92 -> 1.05 | +14.2% [-1.6, +35.7] | +0.13 [-0.02, +0.28] | -12.74 -> -13.30 | -0.557 [-0.590, -0.522] | 1.0 -> 1.9 | +0.9 [-0.2, +2.0] | 1.0 -> 1.3 | +0.3 [-0.3, +1.0] | 38.6 -> 36.8 | 2.164 -> 2.337 |
| OLMo 2 7B | preference tuning (DPO) | 2 | 1.05 -> 1.30 | +23.6% [+11.9, +36.0] | +0.25 [+0.12, +0.39] | -13.30 -> -13.52 | -0.222 [-0.243, -0.203] | 1.9 -> 3.3 | +1.4 [+0.3, +2.7] | 1.3 -> 1.7 | +0.4 [+0.1, +0.8] | 36.8 -> 36.8 | 2.337 -> 2.562 |
| OLMo 2 7B | RL | 8 | 1.30 -> 1.31 | +1.3% [+0.1, +2.7] | +0.02 [+0.00, +0.03] | -13.52 -> -13.57 | -0.047 [-0.049, -0.044] | 3.3 -> 3.0 | -0.3 [-0.9, +0.0] | 1.7 -> 1.6 | -0.1 [-0.3, +0.0] | 36.8 -> 37.0 | 2.562 -> 2.595 |
| Olmo 3 32B Think | mid-training | 5 | 1.75 -> 0.61 | -65.4% [-76.4, -53.2] | -1.15 [-1.43, -0.88] | -12.97 -> -13.23 | -0.266 [-0.303, -0.231] | 0.5 -> 1.0 | +0.5 [-0.0, +1.2] | 0.7 -> 0.5 | -0.2 [-0.7, +0.3] | 39.8 -> 41.1 | 2.060 -> 2.021 |
| Olmo 3 32B Think | long-context stage | 5 | 0.61 -> 0.66 | +8.7% [-6.7, +30.0] | +0.05 [-0.05, +0.16] | -13.23 -> -13.06 | +0.175 [+0.144, +0.206] | 1.0 -> 1.0 | -0.0 [-0.7, +0.7] | 0.5 -> 0.6 | +0.1 [-0.2, +0.5] | 41.1 -> 41.5 | 2.021 -> 2.038 |
| Olmo 3 32B Think | instruction tuning (SFT) | 5 | 0.66 -> 1.28 | +93.2% [+58.7, +141.9] | +0.62 [+0.42, +0.82] | -13.06 -> -13.33 | -0.272 [-0.318, -0.228] | 1.0 -> 2.2 | +1.2 [-0.1, +2.5] | 0.6 -> 1.4 | +0.8 [+0.1, +1.5] | 41.5 -> 37.2 | 2.038 -> 2.307 |
| Olmo 3 32B Think | preference tuning (DPO) | 2 | 1.28 -> 1.28 | +0.1% [-1.7, +1.9] | +0.00 [-0.02, +0.02] | -13.33 -> -13.40 | -0.073 [-0.079, -0.066] | 2.2 -> 2.2 | +0.0 [-0.0, +0.1] | 1.4 -> 1.4 | +0.0 [+0.0, +0.0] | 37.2 -> 37.1 | 2.307 -> 2.352 |
| Olmo 3 32B Think | RL | 8 | 1.28 -> 1.46 | +14.2% [+10.4, +18.4] | +0.18 [+0.13, +0.24] | -13.40 -> -13.28 | +0.124 [+0.109, +0.139] | 2.2 -> 2.4 | +0.3 [-0.0, +0.9] | 1.4 -> 1.7 | +0.3 [+0.0, +0.7] | 37.1 -> 37.1 | 2.352 -> 2.447 |
| OLMo 2 13B | RL, three rounds together | 12 | 0.73 -> 0.75 | +1.7% [-0.1, +4.0] | +0.01 [-0.00, +0.03] | -14.29 -> -14.34 | -0.054 [-0.057, -0.051] | 0.8 -> 0.8 | +0.0 [-0.0, +0.0] | 0.7 -> 0.6 | -0.1 [-0.3, +0.0] | 39.1 -> 38.8 | 2.249 -> 2.268 |

### Non-English documents (294; 1,475 word positions)

| chain | stage | checkpoints | starts per 1,000: start -> end | change (%) | difference | log-odds: start -> end | difference (nats) | split word, known words (%): start -> end | difference (points) | split word, all words (%): start -> end | difference (points) | words known (%): start -> end | loss on the documents (nats): start -> end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Olmo 3 7B (Think) | mid-training | 18 | 2.38 -> 2.33 | -2.0% [-9.6, +5.5] | -0.05 [-0.24, +0.13] | -12.38 -> -12.52 | -0.137 [-0.178, -0.096] | 7.5 -> 8.0 | +0.4 [-1.3, +2.4] | 5.8 -> 6.2 | +0.3 [-0.7, +1.5] | 51.3 -> 51.1 | 1.860 -> 1.812 |
| Olmo 3 7B (Think) | long-context stage | 9 | 2.33 -> 2.52 | +8.1% [+1.6, +15.3] | +0.19 [+0.04, +0.34] | -12.52 -> -12.27 | +0.245 [+0.220, +0.270] | 8.0 -> 8.8 | +0.8 [-0.7, +2.5] | 6.2 -> 6.8 | +0.6 [-0.3, +1.6] | 51.1 -> 49.6 | 1.812 -> 1.869 |
| Olmo 3 7B (Think) | instruction tuning (SFT) | 18 | 2.52 -> 4.89 | +94.0% [+78.0, +110.6] | +2.37 [+1.95, +2.83] | -12.27 -> -12.50 | -0.227 [-0.265, -0.189] | 8.8 -> 13.0 | +4.2 [+1.9, +6.6] | 6.8 -> 9.0 | +2.2 [+1.0, +3.5] | 49.6 -> 44.5 | 1.869 -> 2.205 |
| Olmo 3 7B (Think) | preference tuning (DPO) | 2 | 4.89 -> 4.66 | -4.7% [-5.8, -3.6] | -0.23 [-0.29, -0.17] | -12.50 -> -12.65 | -0.152 [-0.157, -0.147] | 13.0 -> 13.4 | +0.5 [-0.5, +1.5] | 9.0 -> 9.4 | +0.4 [+0.0, +0.8] | 44.5 -> 44.9 | 2.205 -> 2.226 |
| Olmo 3 7B (Think) | RL | 18 | 4.66 -> 5.04 | +8.0% [+6.8, +9.3] | +0.37 [+0.30, +0.45] | -12.65 -> -12.65 | +0.002 [-0.005, +0.011] | 13.4 -> 12.8 | -0.6 [-1.8, +0.5] | 9.4 -> 9.2 | -0.2 [-0.7, +0.3] | 44.9 -> 44.4 | 2.226 -> 2.244 |
| Olmo 3 7B Instruct | instruction tuning (SFT) | 2 | 4.89 -> 4.97 | +1.6% [-4.9, +8.4] | +0.08 [-0.24, +0.42] | -12.50 -> -12.69 | -0.195 [-0.225, -0.165] | 13.0 -> 11.0 | -1.9 [-4.0, +0.2] | 9.0 -> 8.2 | -0.8 [-1.8, +0.2] | 44.5 -> 44.2 | 2.205 -> 2.228 |
| Olmo 3 7B Instruct | preference tuning (DPO) | 2 | 4.97 -> 5.22 | +5.0% [+2.6, +7.3] | +0.25 [+0.13, +0.37] | -12.69 -> -12.84 | -0.150 [-0.165, -0.135] | 11.0 -> 13.0 | +1.9 [+0.5, +3.4] | 8.2 -> 9.2 | +1.0 [+0.3, +1.8] | 44.2 -> 44.5 | 2.228 -> 2.317 |
| Olmo 3 7B Instruct | RL | 6 | 5.22 -> 5.88 | +12.7% [+10.9, +14.4] | +0.66 [+0.54, +0.80] | -12.84 -> -12.78 | +0.067 [+0.055, +0.080] | 13.0 -> 12.5 | -0.5 [-1.8, +0.8] | 9.2 -> 9.4 | +0.2 [-0.5, +0.9] | 44.5 -> 43.0 | 2.317 -> 2.357 |
| Olmo 3 7B RL-Zero (math) | RL | 15 | 2.52 -> 2.57 | +1.9% [+1.1, +2.7] | +0.05 [+0.03, +0.07] | -12.27 -> -12.29 | -0.018 [-0.025, -0.013] | 8.8 -> 8.4 | -0.4 [-1.0, +0.2] | 6.8 -> 6.5 | -0.3 [-0.7, +0.1] | 49.6 -> 49.5 | 1.869 -> 1.874 |
| OLMo 2 13B | mid-training | 14 | 2.62 -> 1.86 | -29.2% [-35.3, -22.8] | -0.77 [-0.96, -0.56] | -12.20 -> -13.10 | -0.899 [-0.951, -0.848] | 7.7 -> 6.3 | -1.4 [-3.0, +0.1] | 5.4 -> 4.9 | -0.5 [-1.4, +0.4] | 51.7 -> 54.8 | 1.869 -> 1.736 |
| OLMo 2 13B | instruction tuning (SFT) | 2 | 1.86 -> 1.80 | -3.1% [-7.4, +1.4] | -0.06 [-0.14, +0.02] | -13.10 -> -13.39 | -0.292 [-0.306, -0.277] | 6.3 -> 6.9 | +0.6 [-0.5, +1.9] | 4.9 -> 5.4 | +0.5 [-0.2, +1.3] | 54.8 -> 55.1 | 1.736 -> 1.741 |
| OLMo 2 13B | preference tuning (DPO) | 2 | 1.80 -> 2.17 | +20.4% [+14.7, +26.4] | +0.37 [+0.26, +0.47] | -13.39 -> -14.13 | -0.740 [-0.778, -0.703] | 6.9 -> 9.0 | +2.1 [+0.7, +3.6] | 5.4 -> 6.4 | +1.1 [+0.3, +2.0] | 55.1 -> 54.2 | 1.741 -> 1.987 |
| OLMo 2 13B | RL round 1 | 6 | 2.17 -> 2.20 | +1.6% [+1.0, +2.3] | +0.03 [+0.02, +0.05] | -14.13 -> -14.14 | -0.012 [-0.013, -0.011] | 9.0 -> 9.4 | +0.4 [+0.0, +0.9] | 6.4 -> 6.8 | +0.4 [+0.1, +0.8] | 54.2 -> 54.2 | 1.987 -> 2.001 |
| OLMo 2 13B | RL round 2 | 5 | 2.20 -> 2.21 | +0.7% [+0.2, +1.1] | +0.01 [+0.00, +0.02] | -14.14 -> -14.15 | -0.008 [-0.009, -0.007] | 9.4 -> 9.6 | +0.2 [-0.2, +0.8] | 6.8 -> 6.9 | +0.1 [-0.2, +0.4] | 54.2 -> 54.2 | 2.001 -> 2.010 |
| OLMo 2 13B | RL round 3 | 6 | 2.21 -> 2.22 | +0.4% [-0.0, +0.8] | +0.01 [-0.00, +0.02] | -14.15 -> -14.16 | -0.010 [-0.011, -0.009] | 9.6 -> 9.6 | +0.0 [-0.5, +0.5] | 6.9 -> 6.9 | +0.0 [-0.3, +0.3] | 54.2 -> 54.1 | 2.010 -> 2.018 |
| OLMo 2 7B | mid-training | 14 | 3.44 -> 2.60 | -24.5% [-29.2, -19.6] | -0.84 [-1.03, -0.66] | -11.84 -> -12.58 | -0.737 [-0.782, -0.692] | 9.9 -> 7.2 | -2.6 [-4.7, -0.9] | 7.2 -> 5.4 | -1.8 [-2.8, -0.8] | 49.4 -> 52.5 | 2.021 -> 1.866 |
| OLMo 2 7B | instruction tuning (SFT) | 2 | 2.60 -> 2.67 | +2.8% [-2.6, +9.2] | +0.07 [-0.07, +0.23] | -12.58 -> -13.03 | -0.450 [-0.471, -0.428] | 7.2 -> 9.6 | +2.3 [+0.5, +4.3] | 5.4 -> 6.6 | +1.2 [+0.2, +2.2] | 52.5 -> 50.2 | 1.866 -> 1.952 |
| OLMo 2 7B | preference tuning (DPO) | 2 | 2.67 -> 3.19 | +19.5% [+14.8, +24.9] | +0.52 [+0.39, +0.66] | -13.03 -> -13.57 | -0.540 [-0.580, -0.499] | 9.6 -> 12.0 | +2.4 [+1.0, +3.8] | 6.6 -> 8.7 | +2.0 [+1.2, +2.9] | 50.2 -> 50.4 | 1.952 -> 2.237 |
| OLMo 2 7B | RL | 8 | 3.19 -> 3.20 | +0.1% [-0.4, +0.7] | +0.00 [-0.01, +0.02] | -13.57 -> -13.60 | -0.034 [-0.036, -0.032] | 12.0 -> 11.8 | -0.1 [-0.7, +0.4] | 8.7 -> 8.6 | -0.1 [-0.5, +0.3] | 50.4 -> 50.4 | 2.237 -> 2.258 |
| Olmo 3 32B Think | mid-training | 5 | 1.78 -> 1.54 | -13.9% [-21.6, -5.7] | -0.25 [-0.40, -0.10] | -12.81 -> -13.13 | -0.317 [-0.352, -0.282] | 5.7 -> 6.2 | +0.5 [-1.2, +2.1] | 4.3 -> 4.6 | +0.3 [-0.7, +1.3] | 54.6 -> 55.9 | 1.586 -> 1.509 |
| Olmo 3 32B Think | long-context stage | 5 | 1.54 -> 1.60 | +4.4% [-3.9, +13.1] | +0.07 [-0.06, +0.20] | -13.13 -> -12.97 | +0.162 [+0.144, +0.180] | 6.2 -> 6.6 | +0.4 [-1.2, +2.0] | 4.6 -> 4.7 | +0.1 [-0.8, +1.0] | 55.9 -> 55.7 | 1.509 -> 1.540 |
| Olmo 3 32B Think | instruction tuning (SFT) | 5 | 1.60 -> 2.39 | +48.7% [+36.0, +62.2] | +0.78 [+0.57, +0.99] | -12.97 -> -13.59 | -0.623 [-0.669, -0.580] | 6.6 -> 7.9 | +1.3 [-0.3, +3.1] | 4.7 -> 6.4 | +1.8 [+0.7, +2.9] | 55.7 -> 53.2 | 1.540 -> 1.753 |
| Olmo 3 32B Think | preference tuning (DPO) | 2 | 2.39 -> 2.43 | +1.8% [+0.8, +2.8] | +0.04 [+0.02, +0.07] | -13.59 -> -13.68 | -0.085 [-0.090, -0.080] | 7.9 -> 8.2 | +0.3 [-0.1, +0.8] | 6.4 -> 6.7 | +0.3 [+0.1, +0.6] | 53.2 -> 53.6 | 1.753 -> 1.780 |
| Olmo 3 32B Think | RL | 8 | 2.43 -> 2.70 | +11.4% [+7.9, +15.4] | +0.28 [+0.19, +0.37] | -13.68 -> -13.69 | -0.015 [-0.027, -0.003] | 8.2 -> 8.8 | +0.5 [-0.4, +1.5] | 6.7 -> 6.9 | +0.2 [-0.4, +0.8] | 53.6 -> 52.7 | 1.780 -> 1.872 |
| OLMo 2 13B | RL, three rounds together | 12 | 2.17 -> 2.22 | +2.7% [+1.8, +3.6] | +0.06 [+0.04, +0.08] | -14.13 -> -14.16 | -0.030 [-0.032, -0.028] | 9.0 -> 9.6 | +0.6 [+0.2, +1.3] | 6.4 -> 6.9 | +0.5 [+0.1, +0.9] | 54.2 -> 54.1 | 1.987 -> 2.018 |

### Code documents (50; 525 word positions)

| chain | stage | checkpoints | starts per 1,000: start -> end | change (%) | difference | log-odds: start -> end | difference (nats) | split word, known words (%): start -> end | difference (points) | split word, all words (%): start -> end | difference (points) | words known (%): start -> end | loss on the documents (nats): start -> end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Olmo 3 7B (Think) | mid-training | 18 | 3.96 -> 3.11 | -21.5% [-34.3, -7.2] | -0.85 [-1.41, -0.28] | -12.71 -> -12.92 | -0.212 [-0.265, -0.155] | 0.5 -> 0.0 | -0.5 [-1.8, +0.0] | 0.2 -> 0.2 | +0.0 [-0.6, +0.5] | 37.0 -> 37.3 | 2.192 -> 2.139 |
| Olmo 3 7B (Think) | long-context stage | 9 | 3.11 -> 3.55 | +14.2% [+0.6, +30.1] | +0.44 [+0.02, +0.84] | -12.92 -> -12.60 | +0.314 [+0.277, +0.355] | 0.0 -> 0.5 | +0.5 [+0.0, +1.9] | 0.2 -> 0.2 | +0.0 [-0.5, +0.6] | 37.3 -> 35.6 | 2.139 -> 2.192 |
| Olmo 3 7B (Think) | instruction tuning (SFT) | 18 | 3.55 -> 6.66 | +87.6% [+63.0, +115.5] | +3.11 [+2.29, +3.93] | -12.60 -> -12.56 | +0.042 [-0.022, +0.101] | 0.5 -> 0.0 | -0.5 [-1.9, +0.0] | 0.2 -> 0.6 | +0.4 [-0.3, +1.3] | 35.6 -> 32.8 | 2.192 -> 2.571 |
| Olmo 3 7B (Think) | preference tuning (DPO) | 2 | 6.66 -> 6.21 | -6.7% [-9.2, -4.4] | -0.45 [-0.63, -0.28] | -12.56 -> -12.73 | -0.165 [-0.176, -0.154] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 0.6 -> 0.6 | +0.0 [+0.0, +0.0] | 32.8 -> 33.7 | 2.571 -> 2.608 |
| Olmo 3 7B (Think) | RL | 18 | 6.21 -> 6.69 | +7.7% [+5.4, +10.3] | +0.48 [+0.33, +0.63] | -12.73 -> -12.74 | -0.018 [-0.026, -0.009] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 0.6 -> 0.6 | +0.0 [+0.0, +0.0] | 33.7 -> 34.5 | 2.608 -> 2.633 |
| Olmo 3 7B Instruct | instruction tuning (SFT) | 2 | 6.66 -> 6.25 | -6.2% [-15.9, +3.3] | -0.41 [-1.05, +0.22] | -12.56 -> -12.81 | -0.247 [-0.312, -0.180] | 0.0 -> 5.3 | +5.3 [+2.4, +8.3] | 0.6 -> 2.5 | +1.9 [+0.5, +3.3] | 32.8 -> 32.6 | 2.571 -> 2.527 |
| Olmo 3 7B Instruct | preference tuning (DPO) | 2 | 6.25 -> 6.04 | -3.3% [-7.9, +1.1] | -0.21 [-0.49, +0.07] | -12.81 -> -13.10 | -0.293 [-0.317, -0.269] | 5.3 -> 4.2 | -1.0 [-2.9, +0.2] | 2.5 -> 2.5 | +0.0 [-0.7, +0.8] | 32.6 -> 31.6 | 2.527 -> 2.700 |
| Olmo 3 7B Instruct | RL | 6 | 6.04 -> 6.97 | +15.4% [+11.2, +19.9] | +0.93 [+0.66, +1.23] | -13.10 -> -13.03 | +0.069 [+0.054, +0.085] | 4.2 -> 4.8 | +0.6 [-0.1, +2.1] | 2.5 -> 2.9 | +0.4 [+0.0, +1.0] | 31.6 -> 31.6 | 2.700 -> 2.755 |
| Olmo 3 7B RL-Zero (math) | RL | 15 | 3.55 -> 3.52 | -1.0% [-2.5, +0.4] | -0.03 [-0.09, +0.01] | -12.60 -> -12.58 | +0.021 [+0.013, +0.028] | 0.5 -> 0.5 | +0.0 [-0.0, +0.0] | 0.2 -> 0.4 | +0.2 [+0.0, +0.6] | 35.6 -> 35.2 | 2.192 -> 2.195 |
| OLMo 2 13B | mid-training | 14 | 4.61 -> 4.37 | -5.2% [-15.2, +4.3] | -0.24 [-0.71, +0.21] | -12.43 -> -12.76 | -0.327 [-0.356, -0.298] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 0.2 -> 0.0 | -0.2 [-0.7, +0.0] | 35.8 -> 36.2 | 2.276 -> 2.272 |
| OLMo 2 13B | instruction tuning (SFT) | 2 | 4.37 -> 3.98 | -8.8% [-16.6, +0.1] | -0.38 [-0.76, +0.01] | -12.76 -> -13.01 | -0.245 [-0.269, -0.221] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 36.2 -> 34.1 | 2.272 -> 2.323 |
| OLMo 2 13B | preference tuning (DPO) | 2 | 3.98 -> 4.29 | +7.8% [-1.6, +17.8] | +0.31 [-0.06, +0.70] | -13.01 -> -13.73 | -0.725 [-0.775, -0.679] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 34.1 -> 35.2 | 2.323 -> 2.612 |
| OLMo 2 13B | RL round 1 | 6 | 4.29 -> 4.36 | +1.5% [+0.5, +2.4] | +0.06 [+0.02, +0.11] | -13.73 -> -13.75 | -0.016 [-0.019, -0.013] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 35.2 -> 35.0 | 2.612 -> 2.634 |
| OLMo 2 13B | RL round 2 | 5 | 4.36 -> 4.37 | +0.4% [-0.2, +1.2] | +0.02 [-0.01, +0.05] | -13.75 -> -13.77 | -0.019 [-0.021, -0.017] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 35.0 -> 35.2 | 2.634 -> 2.650 |
| OLMo 2 13B | RL round 3 | 6 | 4.37 -> 4.39 | +0.3% [-0.4, +1.0] | +0.01 [-0.02, +0.05] | -13.77 -> -13.78 | -0.014 [-0.016, -0.013] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 35.2 -> 35.4 | 2.650 -> 2.663 |
| OLMo 2 7B | mid-training | 14 | 5.74 -> 5.40 | -5.9% [-11.2, +0.3] | -0.34 [-0.66, +0.01] | -12.10 -> -12.28 | -0.186 [-0.211, -0.162] | 1.2 -> 0.0 | -1.2 [-3.0, +0.0] | 0.8 -> 0.2 | -0.6 [-1.3, +0.0] | 32.2 -> 33.7 | 2.358 -> 2.356 |
| OLMo 2 7B | instruction tuning (SFT) | 2 | 5.40 -> 5.32 | -1.5% [-10.2, +7.2] | -0.08 [-0.56, +0.39] | -12.28 -> -12.79 | -0.506 [-0.547, -0.466] | 0.0 -> 0.6 | +0.6 [+0.0, +2.1] | 0.2 -> 0.4 | +0.2 [-0.5, +0.9] | 33.7 -> 31.4 | 2.356 -> 2.532 |
| OLMo 2 7B | preference tuning (DPO) | 2 | 5.32 -> 6.12 | +14.9% [+5.2, +25.1] | +0.79 [+0.28, +1.31] | -12.79 -> -13.32 | -0.536 [-0.579, -0.496] | 0.6 -> 0.6 | +0.0 [-0.0, +0.0] | 0.4 -> 0.8 | +0.4 [+0.0, +1.0] | 31.4 -> 30.9 | 2.532 -> 3.038 |
| OLMo 2 7B | RL | 8 | 6.12 -> 6.25 | +2.1% [+0.9, +3.6] | +0.13 [+0.05, +0.22] | -13.32 -> -13.37 | -0.044 [-0.050, -0.040] | 0.6 -> 0.6 | +0.0 [+0.0, +0.0] | 0.8 -> 0.8 | +0.0 [+0.0, +0.0] | 30.9 -> 30.7 | 3.038 -> 3.108 |
| Olmo 3 32B Think | mid-training | 5 | 2.35 -> 1.93 | -18.1% [-28.7, -6.7] | -0.43 [-0.70, -0.16] | -13.19 -> -13.42 | -0.238 [-0.272, -0.202] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 0.2 -> 0.0 | -0.2 [-0.6, +0.0] | 39.6 -> 39.8 | 2.016 -> 1.967 |
| Olmo 3 32B Think | long-context stage | 5 | 1.93 -> 1.92 | -0.2% [-19.5, +18.5] | -0.00 [-0.38, +0.34] | -13.42 -> -13.28 | +0.142 [+0.112, +0.171] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 39.8 -> 39.2 | 1.967 -> 1.999 |
| Olmo 3 32B Think | instruction tuning (SFT) | 5 | 1.92 -> 2.65 | +37.6% [+16.4, +63.6] | +0.72 [+0.30, +1.18] | -13.28 -> -13.41 | -0.126 [-0.171, -0.083] | 0.0 -> 0.5 | +0.5 [+0.0, +1.5] | 0.0 -> 0.6 | +0.6 [+0.0, +1.2] | 39.2 -> 38.9 | 1.999 -> 2.172 |
| Olmo 3 32B Think | preference tuning (DPO) | 2 | 2.65 -> 2.70 | +1.9% [-1.2, +5.7] | +0.05 [-0.03, +0.15] | -13.41 -> -13.50 | -0.091 [-0.098, -0.084] | 0.5 -> 0.5 | +0.0 [-0.0, +0.0] | 0.6 -> 0.8 | +0.2 [+0.0, +0.6] | 38.9 -> 38.9 | 2.172 -> 2.206 |
| Olmo 3 32B Think | RL | 8 | 2.70 -> 3.09 | +14.5% [+8.1, +22.7] | +0.39 [+0.21, +0.55] | -13.50 -> -13.47 | +0.030 [+0.014, +0.046] | 0.5 -> 1.0 | +0.5 [+0.0, +1.7] | 0.8 -> 1.0 | +0.2 [-0.4, +0.8] | 38.9 -> 37.1 | 2.206 -> 2.288 |
| OLMo 2 13B | RL, three rounds together | 12 | 4.29 -> 4.39 | +2.2% [+1.1, +3.4] | +0.10 [+0.05, +0.15] | -13.73 -> -13.78 | -0.049 [-0.054, -0.045] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 0.0 -> 0.0 | +0.0 [+0.0, +0.0] | 35.2 -> 35.4 | 2.612 -> 2.663 |

## 6. Reproduction of E21

A1 on exactly the documents E21 scored for the checkpoint (all 494 at stage ends, 247 inside runs), E25 against E21's stored arrays; `stats file` = the number in E21's `stats_main.json` (`score`, parts `score_common` + `score_commonx`).

| checkpoint | documents | E25 | E21 arrays | E21 stats file | difference (%) | largest difference of a canonical log-probability |
|---|---|---|---|---|---|---|
| o3-7b-mid | 494 | 1.9897 | 1.9897 | 1.9897 | -0.000 | 0.000 |
| o3-7b-base | 494 | 2.1850 | 2.1850 | 2.1850 | -0.003 | 0.000 |
| o3-7b-think-sft-1000 | 247 | 2.0561 | 2.0561 | 2.0561 | +0.000 | 0.000 |
| o3-7b-think-sft-4000 | 247 | 2.8518 | 2.8518 | 2.8518 | +0.000 | 0.000 |
| o3-7b-think-sft-12000 | 247 | 3.9020 | 3.9020 | 3.9020 | +0.000 | 0.000 |
| o3-7b-think-sft-30000 | 247 | 4.1258 | 4.1258 | 4.1258 | +0.000 | 0.000 |
| o3-7b-think-sft | 494 | 4.3768 | 4.3769 | 4.3769 | -0.001 | 0.000 |
| o3-7b-think-dpo | 494 | 4.1742 | 4.1742 | 4.1742 | +0.001 | 0.000 |
| o3-7b-think-rl-100 | 247 | 3.7578 | 3.7578 | 3.7578 | -0.000 | 0.000 |
| o3-7b-think-rl-200 | 247 | 3.8169 | 3.8170 | 3.8170 | -0.002 | 0.000 |
| o3-7b-think-rl-400 | 247 | 3.8625 | 3.8627 | 3.8627 | -0.004 | 0.000 |
| o3-7b-think-rl-600 | 247 | 3.8902 | 3.8902 | 3.8902 | +0.000 | 0.000 |
| o3-7b-think-rl-800 | 247 | 3.9594 | 3.9594 | 3.9594 | +0.000 | 0.000 |
| o3-7b-think-rl-1000 | 247 | 4.0159 | 4.0159 | 4.0159 | -0.000 | 0.000 |
| o3-7b-think-rl-1200 | 247 | 4.0480 | 4.0479 | 4.0479 | +0.003 | 0.000 |
| o3-7b-think-rl-1375 | 247 | 4.0102 | 4.0101 | 4.0101 | +0.000 | 0.000 |
| o3-7b-think-rl-final | 494 | 4.4857 | 4.4857 | 4.4857 | +0.000 | 0.000 |
| o3-7b-inst-sft | 494 | 4.3046 | 4.3047 | 4.3047 | -0.002 | 0.000 |
| o3-7b-inst-dpo | 494 | 4.4617 | 4.4616 | 4.4616 | +0.002 | 0.000 |
| o3-7b-inst-rl-100 | 247 | 4.0993 | 4.0992 | 4.0992 | +0.002 | 0.000 |
| o3-7b-inst-rl-200 | 247 | 4.2843 | 4.2844 | 4.2844 | -0.002 | 0.000 |
| o3-7b-inst-rl-300 | 247 | 4.3674 | 4.3675 | 4.3675 | -0.000 | 0.000 |
| o3-7b-inst-rl-400 | 247 | 4.3371 | 4.3372 | 4.3372 | -0.001 | 0.000 |
| o3-7b-inst-rl-final | 494 | 5.0524 | 5.0523 | 5.0523 | +0.002 | 0.000 |
| o3-7b-rlzero-200 | 247 | 1.8650 | 1.8650 | 1.8650 | +0.001 | 0.000 |
| o3-7b-rlzero-400 | 247 | 1.8659 | 1.8659 | 1.8659 | -0.002 | 0.000 |
| o3-7b-rlzero-800 | 247 | 1.8575 | 1.8575 | 1.8575 | +0.000 | 0.000 |
| o3-7b-rlzero-1200 | 247 | 1.8830 | 1.8830 | 1.8830 | -0.001 | 0.000 |
| o3-7b-rlzero-1600 | 247 | 1.8809 | 1.8809 | 1.8809 | +0.000 | 0.000 |
| o3-7b-rlzero-2000 | 247 | 1.8883 | 1.8883 | 1.8883 | +0.000 | 0.000 |
| o3-7b-rlzero-2400 | 247 | 1.8990 | 1.8990 | 1.8990 | +0.001 | 0.000 |
| o3-7b-rlzero-final | 494 | 2.2203 | 2.2203 | 2.2203 | +0.000 | 0.000 |
| o2-13b-base | 494 | 1.7214 | 1.7214 | 1.7214 | +0.001 | 0.000 |
| o2-13b-sft | 494 | 1.6648 | 1.6647 | 1.6647 | +0.001 | 0.000 |
| o2-13b-dpo | 494 | 1.9545 | 1.9545 | 1.9545 | -0.000 | 0.000 |
| o2-13b-rl1-240 | 247 | 1.6860 | 1.6861 | 1.6861 | -0.003 | 0.000 |
| o2-13b-rl1-final | 494 | 1.9847 | 1.9847 | 1.9847 | -0.002 | 0.000 |
| o2-13b-rl1-780 | 247 | 1.6939 | 1.6939 | 1.6939 | +0.000 | 0.000 |
| o2-13b-rl2-60 | 247 | 1.6998 | 1.7000 | 1.7000 | -0.010 | 0.000 |
| o2-13b-rl2-final | 494 | 1.9955 | 1.9955 | 1.9955 | +0.001 | 0.000 |
| o2-13b-rl2-780 | 247 | 1.6975 | 1.6975 | 1.6975 | -0.001 | 0.000 |
| o2-13b-rl3-180 | 247 | 1.7124 | 1.7124 | 1.7124 | +0.001 | 0.000 |
| o2-13b-rl3-final | 494 | 2.0029 | 2.0029 | 2.0029 | +0.000 | 0.000 |
| o2-13b-rl3-780 | 247 | 1.7111 | 1.7111 | 1.7111 | +0.000 | 0.000 |
| o3-32b-base | 494 | 1.3545 | 1.3546 | 1.3546 | -0.006 | 0.000 |
| o3-32b-think-sft | 494 | 2.0806 | 2.0804 | 2.0804 | +0.009 | 0.000 |
| o3-32b-think-dpo | 494 | 2.1120 | 2.1118 | 2.1118 | +0.013 | 0.000 |
| o3-32b-think-rl-250 | 247 | 1.8081 | 1.8083 | 1.8083 | -0.008 | 0.000 |
| o3-32b-think-rl-500 | 247 | 1.8155 | 1.8157 | 1.8157 | -0.008 | 0.000 |
| o3-32b-think-rl-750 | 494 | 2.1455 | 2.1453 | 2.1453 | +0.010 | 0.000 |
| o3-32b-think-rl-1000 | 247 | 1.8357 | 1.8359 | 1.8359 | -0.011 | 0.000 |
| o3-32b-think-rl-1500 | 247 | 2.0335 | 2.0330 | 2.0330 | +0.023 | 0.000 |
| o3-32b-think-rl-2000 | 247 | 2.0312 | 2.0313 | 2.0313 | -0.001 | 0.000 |
| o3-32b-think-rl-final | 494 | 2.3717 | 2.3719 | 2.3719 | -0.010 | 0.000 |

## 7. Broken weights

None: no checkpoint has a loss more than 1 nat above its neighbours on its path.

## 8. Every checkpoint, all 494 documents

Value [95% bootstrap interval over documents]. One table per stage of each chain, from the checkpoint the stage started from to its published end.

### Olmo 3 7B Think: mid-training

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-1025-7B @ stage1-step1413814 (start) | 0 | 1.998 | 2.26 [2.02, 2.52] | 1.86 / 0.41 | -12.45 [-12.51, -12.38] | 4.9 [3.8, 6.1] | 3.3 [2.6, 4.1] | 44.5 | 11.2 | 2.26 |
| Olmo-3-1025-7B @ stage2-step1000 | 1000 | 2.321 | 4.06 [3.68, 4.44] | 3.20 / 0.86 | -11.20 [-11.28, -11.13] | 6.9 [5.5, 8.3] | 5.0 [4.1, 5.9] | 39.3 | 11.3 | 3.51 |
| Olmo-3-1025-7B @ stage2-step2000 | 2000 | 2.299 | 4.30 [3.91, 4.70] | 3.42 / 0.88 | -11.15 [-11.23, -11.08] | 7.1 [5.6, 8.6] | 5.1 [4.3, 6.0] | 38.6 | 11.5 | 3.47 |
| Olmo-3-1025-7B @ stage2-step3000 | 3000 | 2.265 | 3.90 [3.55, 4.27] | 3.05 / 0.85 | -11.22 [-11.29, -11.14] | 6.1 [4.7, 7.5] | 4.9 [4.1, 5.7] | 39.5 | 11.9 | 3.41 |
| Olmo-3-1025-7B @ stage2-step4000 | 4000 | 2.257 | 3.79 [3.42, 4.16] | 3.05 / 0.75 | -11.21 [-11.28, -11.14] | 6.4 [5.0, 8.0] | 4.7 [3.9, 5.5] | 39.9 | 12.3 | 3.39 |
| Olmo-3-1025-7B @ stage2-step7000 | 7000 | 2.205 | 3.54 [3.20, 3.91] | 2.85 / 0.69 | -11.42 [-11.49, -11.34] | 6.8 [5.4, 8.2] | 4.7 [3.9, 5.5] | 40.9 | 12.1 | 3.30 |
| Olmo-3-1025-7B @ stage2-step8000 | 8000 | 2.203 | 3.45 [3.13, 3.79] | 2.78 / 0.67 | -11.48 [-11.55, -11.41] | 6.3 [5.0, 7.7] | 4.8 [3.9, 5.7] | 41.0 | 11.4 | 3.30 |
| Olmo-3-1025-7B @ stage2-step12000 | 12000 | 2.163 | 3.18 [2.86, 3.52] | 2.57 / 0.61 | -11.58 [-11.66, -11.51] | 6.0 [4.6, 7.4] | 4.2 [3.3, 5.0] | 40.3 | 11.3 | 3.17 |
| Olmo-3-1025-7B @ stage2-step16000 | 16000 | 2.133 | 3.00 [2.70, 3.33] | 2.36 / 0.65 | -11.69 [-11.77, -11.62] | 6.4 [5.0, 7.9] | 4.7 [3.8, 5.7] | 41.6 | 12.4 | 2.99 |
| Olmo-3-1025-7B @ stage2-step18000 | 18000 | 2.119 | 2.98 [2.68, 3.31] | 2.36 / 0.62 | -11.78 [-11.85, -11.71] | 6.9 [5.5, 8.4] | 4.6 [3.7, 5.5] | 41.5 | 12.2 | 2.91 |
| Olmo-3-1025-7B @ stage2-step20000 | 20000 | 2.099 | 2.73 [2.45, 3.02] | 2.20 / 0.54 | -11.78 [-11.86, -11.72] | 6.4 [5.1, 7.8] | 4.4 [3.5, 5.3] | 42.2 | 12.1 | 2.79 |
| Olmo-3-1025-7B @ stage2-step24000 | 24000 | 2.080 | 2.75 [2.47, 3.04] | 2.18 / 0.57 | -11.94 [-12.01, -11.87] | 6.5 [5.1, 7.9] | 4.8 [3.9, 5.7] | 42.2 | 12.7 | 2.68 |
| Olmo-3-1025-7B @ stage2-step28000 | 28000 | 2.054 | 2.50 [2.23, 2.79] | 1.97 / 0.53 | -12.03 [-12.10, -11.96] | 7.0 [5.5, 8.4] | 4.6 [3.8, 5.5] | 43.3 | 12.9 | 2.54 |
| Olmo-3-1025-7B @ stage2-step32000 | 32000 | 2.033 | 2.44 [2.18, 2.72] | 1.93 / 0.52 | -12.18 [-12.24, -12.11] | 6.1 [4.8, 7.4] | 4.1 [3.3, 4.9] | 43.2 | 12.1 | 2.43 |
| Olmo-3-1025-7B @ stage2-step36000 | 36000 | 2.010 | 2.29 [2.04, 2.54] | 1.79 / 0.49 | -12.22 [-12.29, -12.16] | 6.7 [5.4, 8.0] | 4.1 [3.3, 4.9] | 43.6 | 12.3 | 2.32 |
| Olmo-3-1025-7B @ stage2-step40000 | 40000 | 1.990 | 2.21 [1.97, 2.48] | 1.75 / 0.46 | -12.35 [-12.41, -12.28] | 5.5 [4.3, 6.6] | 3.7 [3.0, 4.5] | 44.5 | 12.3 | 2.23 |
| Olmo-3-1025-7B @ stage2-step44000 | 44000 | 1.970 | 2.08 [1.84, 2.34] | 1.64 / 0.44 | -12.49 [-12.56, -12.43] | 4.9 [3.8, 6.1] | 3.5 [2.8, 4.2] | 44.8 | 11.4 | 2.14 |
| Olmo-3-1025-7B @ stage2-step47684 (end of stage) | 47684 | 1.959 | 1.99 [1.75, 2.25] | 1.57 / 0.42 | -12.56 [-12.62, -12.50] | 4.9 [3.7, 6.1] | 3.5 [2.7, 4.2] | 44.4 | 11.9 | 2.09 |

### Olmo 3 7B Think: long-context stage

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-1025-7B @ stage2-step47684 (start) | 0 | 1.959 | 1.99 [1.75, 2.25] | 1.57 / 0.42 | -12.56 [-12.62, -12.50] | 4.9 [3.7, 6.1] | 3.5 [2.7, 4.2] | 44.4 | 11.9 | 2.09 |
| Olmo-3-1025-7B @ stage3-step1000 | 1000 | 2.101 | 3.05 [2.77, 3.36] | 2.52 / 0.54 | -11.75 [-11.82, -11.68] | 7.1 [5.6, 8.5] | 4.6 [3.8, 5.4] | 42.3 | 12.1 | 2.80 |
| Olmo-3-1025-7B @ stage3-step2000 | 2000 | 2.102 | 2.88 [2.58, 3.19] | 2.35 / 0.53 | -11.87 [-11.93, -11.80] | 6.7 [5.4, 8.2] | 4.9 [4.1, 5.8] | 42.6 | 12.0 | 2.81 |
| Olmo-3-1025-7B @ stage3-step3000 | 3000 | 2.104 | 3.00 [2.71, 3.31] | 2.43 / 0.58 | -11.70 [-11.77, -11.64] | 7.0 [5.5, 8.6] | 4.8 [3.9, 5.6] | 42.0 | 12.2 | 2.82 |
| Olmo-3-1025-7B @ stage3-step4000 | 4000 | 2.099 | 2.83 [2.55, 3.13] | 2.32 / 0.51 | -11.84 [-11.91, -11.78] | 7.2 [5.6, 8.7] | 4.8 [4.0, 5.6] | 42.2 | 12.4 | 2.79 |
| Olmo-3-1025-7B @ stage3-step6000 | 6000 | 2.066 | 2.68 [2.41, 2.96] | 2.18 / 0.50 | -11.98 [-12.05, -11.92] | 7.0 [5.5, 8.6] | 5.0 [4.1, 5.9] | 42.6 | 12.3 | 2.61 |
| Olmo-3-1025-7B @ stage3-step8000 | 8000 | 2.042 | 2.42 [2.17, 2.68] | 1.96 / 0.45 | -12.18 [-12.24, -12.12] | 6.6 [5.3, 8.0] | 4.5 [3.6, 5.3] | 42.8 | 12.3 | 2.48 |
| Olmo-3-1025-7B @ stage3-step10000 | 10000 | 2.023 | 2.29 [2.06, 2.56] | 1.87 / 0.42 | -12.22 [-12.28, -12.16] | 5.4 [4.2, 6.8] | 3.8 [3.0, 4.6] | 42.9 | 12.0 | 2.38 |
| Olmo-3-1025-7B @ main (end of stage) | 11921 | 2.004 | 2.18 [1.96, 2.44] | 1.79 / 0.39 | -12.34 [-12.41, -12.28] | 5.4 [4.1, 6.8] | 3.8 [3.0, 4.6] | 43.2 | 12.1 | 2.29 |

### Olmo 3 7B Think: instruction tuning (SFT) (released after step 43,000; its own step count is not published)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-1025-7B @ main (start) | 0 | 2.004 | 2.18 [1.96, 2.44] | 1.79 / 0.39 | -12.34 [-12.41, -12.28] | 5.4 [4.1, 6.8] | 3.8 [3.0, 4.6] | 43.2 | 12.1 | 2.29 |
| Olmo-3-7B-Think-SFT @ step1000 | 1000 | 2.038 | 2.39 [2.16, 2.65] | 2.00 / 0.40 | -12.25 [-12.31, -12.18] | 6.0 [4.7, 7.4] | 4.1 [3.3, 4.9] | 42.5 | 12.2 | 2.46 |
| Olmo-3-7B-Think-SFT @ step2000 | 2000 | 2.105 | 2.81 [2.54, 3.11] | 2.37 / 0.44 | -12.09 [-12.16, -12.03] | 6.4 [5.0, 7.8] | 4.4 [3.6, 5.3] | 41.9 | 12.9 | 2.83 |
| Olmo-3-7B-Think-SFT @ step4000 | 4000 | 2.150 | 3.26 [2.95, 3.59] | 2.77 / 0.49 | -12.00 [-12.07, -11.93] | 6.7 [5.3, 8.2] | 4.4 [3.5, 5.3] | 40.7 | 11.7 | 3.09 |
| Olmo-3-7B-Think-SFT @ step7000 | 7000 | 2.214 | 3.70 [3.33, 4.08] | 3.11 / 0.59 | -11.97 [-12.04, -11.90] | 7.7 [6.1, 9.4] | 5.0 [4.1, 6.0] | 40.3 | 12.0 | 3.32 |
| Olmo-3-7B-Think-SFT @ step8000 | 8000 | 2.224 | 3.78 [3.42, 4.17] | 3.19 / 0.59 | -12.03 [-12.10, -11.96] | 7.6 [6.0, 9.2] | 5.0 [4.1, 5.9] | 40.5 | 12.0 | 3.34 |
| Olmo-3-7B-Think-SFT @ step12000 | 12000 | 2.275 | 4.24 [3.83, 4.67] | 3.59 / 0.65 | -11.86 [-11.94, -11.80] | 7.1 [5.7, 8.6] | 4.8 [4.0, 5.6] | 39.8 | 12.0 | 3.43 |
| Olmo-3-7B-Think-SFT @ step16000 | 16000 | 2.302 | 4.34 [3.92, 4.78] | 3.73 / 0.61 | -11.91 [-11.98, -11.85] | 6.2 [4.8, 7.7] | 4.7 [3.9, 5.5] | 38.7 | 11.8 | 3.48 |
| Olmo-3-7B-Think-SFT @ step19000 | 19000 | 2.306 | 4.43 [4.00, 4.86] | 3.81 / 0.62 | -11.95 [-12.02, -11.89] | 7.6 [6.1, 9.3] | 5.1 [4.2, 6.0] | 38.6 | 12.1 | 3.48 |
| Olmo-3-7B-Think-SFT @ step20000 | 20000 | 2.293 | 4.55 [4.10, 5.00] | 3.92 / 0.63 | -11.87 [-11.94, -11.80] | 8.4 [6.7, 10.1] | 5.6 [4.6, 6.6] | 39.5 | 12.9 | 3.46 |
| Olmo-3-7B-Think-SFT @ step24000 | 24000 | 2.347 | 4.31 [3.88, 4.74] | 3.63 / 0.68 | -12.34 [-12.41, -12.28] | 7.0 [5.5, 8.6] | 5.0 [4.1, 5.9] | 38.9 | 11.8 | 3.57 |
| Olmo-3-7B-Think-SFT @ step28000 | 28000 | 2.351 | 4.38 [3.95, 4.83] | 3.67 / 0.71 | -12.35 [-12.42, -12.28] | 7.5 [5.9, 9.2] | 5.2 [4.2, 6.1] | 39.0 | 12.4 | 3.58 |
| Olmo-3-7B-Think-SFT @ step30000 | 30000 | 2.349 | 4.58 [4.11, 5.07] | 3.88 / 0.70 | -12.30 [-12.38, -12.23] | 8.3 [6.6, 10.1] | 5.4 [4.5, 6.4] | 38.2 | 12.9 | 3.57 |
| Olmo-3-7B-Think-SFT @ step32000 | 32000 | 2.355 | 4.44 [3.99, 4.91] | 3.75 / 0.69 | -12.35 [-12.43, -12.29] | 8.0 [6.3, 9.7] | 5.3 [4.3, 6.3] | 39.0 | 12.2 | 3.59 |
| Olmo-3-7B-Think-SFT @ step36000 | 36000 | 2.351 | 4.37 [3.94, 4.84] | 3.66 / 0.71 | -12.44 [-12.51, -12.37] | 7.9 [6.2, 9.5] | 5.1 [4.2, 5.9] | 38.9 | 12.2 | 3.57 |
| Olmo-3-7B-Think-SFT @ step40000 | 40000 | 2.347 | 4.40 [3.94, 4.88] | 3.70 / 0.70 | -12.43 [-12.50, -12.36] | 8.1 [6.4, 9.7] | 5.4 [4.5, 6.3] | 39.2 | 12.5 | 3.57 |
| Olmo-3-7B-Think-SFT @ step43000 | 43000 | 2.346 | 4.38 [3.92, 4.85] | 3.67 / 0.71 | -12.45 [-12.52, -12.38] | 8.4 [6.7, 10.1] | 5.5 [4.6, 6.4] | 39.2 | 12.5 | 3.56 |
| Olmo-3-7B-Think-SFT @ main (end of stage) |  | 2.346 | 4.38 [3.92, 4.85] | 3.66 / 0.71 | -12.45 [-12.52, -12.38] | 8.4 [6.8, 10.1] | 5.5 [4.6, 6.4] | 39.1 | 12.6 | 3.56 |

### Olmo 3 7B Think: preference tuning (DPO)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-7B-Think-SFT @ main (start) | 0 | 2.346 | 4.38 [3.92, 4.85] | 3.66 / 0.71 | -12.45 [-12.52, -12.38] | 8.4 [6.8, 10.1] | 5.5 [4.6, 6.4] | 39.1 | 12.6 | 3.56 |
| Olmo-3-7B-Think-DPO @ main (end of stage) |  | 2.371 | 4.17 [3.73, 4.63] | 3.39 / 0.78 | -12.60 [-12.67, -12.53] | 8.7 [6.9, 10.4] | 5.8 [4.9, 6.8] | 39.7 | 12.8 | 3.63 |

### Olmo 3 7B Think: RL

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-7B-Think-DPO @ main (start) | 0 | 2.371 | 4.17 [3.73, 4.63] | 3.39 / 0.78 | -12.60 [-12.67, -12.53] | 8.7 [6.9, 10.4] | 5.8 [4.9, 6.8] | 39.7 | 12.8 | 3.63 |
| Olmo-3-7B-Think @ step_0025 | 25 | 2.371 | 4.17 [3.72, 4.64] | 3.39 / 0.78 | -12.60 [-12.67, -12.53] | 8.9 [7.2, 10.5] | 5.8 [4.8, 6.7] | 39.8 | 12.9 | 3.63 |
| Olmo-3-7B-Think @ step_0050 | 50 | 2.371 | 4.18 [3.73, 4.64] | 3.40 / 0.78 | -12.60 [-12.67, -12.53] | 8.8 [7.1, 10.5] | 5.7 [4.8, 6.7] | 39.7 | 12.7 | 3.63 |
| Olmo-3-7B-Think @ step_0100 | 100 | 2.372 | 4.20 [3.75, 4.67] | 3.42 / 0.78 | -12.59 [-12.67, -12.53] | 8.8 [7.1, 10.4] | 5.8 [4.9, 6.8] | 39.5 | 12.9 | 3.63 |
| Olmo-3-7B-Think @ step_0200 | 200 | 2.375 | 4.27 [3.81, 4.74] | 3.49 / 0.77 | -12.59 [-12.66, -12.52] | 8.9 [7.1, 10.5] | 5.8 [4.8, 6.7] | 39.5 | 12.9 | 3.63 |
| Olmo-3-7B-Think @ step_0300 | 300 | 2.375 | 4.29 [3.83, 4.77] | 3.52 / 0.77 | -12.59 [-12.66, -12.52] | 8.6 [6.9, 10.2] | 5.7 [4.8, 6.7] | 39.6 | 12.8 | 3.64 |
| Olmo-3-7B-Think @ step_0400 | 400 | 2.377 | 4.31 [3.85, 4.79] | 3.54 / 0.77 | -12.59 [-12.66, -12.52] | 8.6 [7.0, 10.3] | 5.8 [4.8, 6.7] | 39.7 | 12.9 | 3.64 |
| Olmo-3-7B-Think @ step_0500 | 500 | 2.379 | 4.30 [3.84, 4.78] | 3.53 / 0.77 | -12.60 [-12.67, -12.53] | 8.6 [6.9, 10.3] | 5.8 [4.8, 6.7] | 39.4 | 12.8 | 3.65 |
| Olmo-3-7B-Think @ step_0600 | 600 | 2.381 | 4.34 [3.87, 4.82] | 3.57 / 0.77 | -12.60 [-12.67, -12.53] | 8.7 [7.0, 10.4] | 5.9 [4.9, 6.8] | 39.5 | 12.9 | 3.65 |
| Olmo-3-7B-Think @ step_0700 | 700 | 2.382 | 4.41 [3.94, 4.89] | 3.64 / 0.76 | -12.59 [-12.66, -12.52] | 8.6 [6.9, 10.4] | 5.8 [4.8, 6.8] | 39.4 | 12.9 | 3.65 |
| Olmo-3-7B-Think @ step_0800 | 800 | 2.382 | 4.41 [3.95, 4.90] | 3.65 / 0.76 | -12.58 [-12.66, -12.51] | 8.4 [6.8, 10.1] | 5.7 [4.8, 6.7] | 39.5 | 12.7 | 3.65 |
| Olmo-3-7B-Think @ step_0900 | 900 | 2.382 | 4.45 [3.98, 4.93] | 3.69 / 0.76 | -12.58 [-12.65, -12.51] | 8.3 [6.7, 10.0] | 5.7 [4.8, 6.7] | 39.6 | 12.9 | 3.65 |
| Olmo-3-7B-Think @ step_1000 | 1000 | 2.385 | 4.48 [4.00, 4.97] | 3.72 / 0.76 | -12.58 [-12.65, -12.51] | 8.4 [6.8, 10.1] | 5.8 [4.8, 6.7] | 39.5 | 13.0 | 3.66 |
| Olmo-3-7B-Think @ step_1100 | 1100 | 2.384 | 4.50 [4.02, 4.99] | 3.74 / 0.75 | -12.58 [-12.65, -12.50] | 8.2 [6.6, 9.9] | 5.6 [4.7, 6.6] | 39.5 | 12.8 | 3.66 |
| Olmo-3-7B-Think @ step_1200 | 1200 | 2.386 | 4.51 [4.03, 5.01] | 3.76 / 0.75 | -12.58 [-12.65, -12.51] | 8.3 [6.7, 10.0] | 5.7 [4.8, 6.6] | 39.4 | 12.8 | 3.66 |
| Olmo-3-7B-Think @ step_1300 | 1300 | 2.387 | 4.48 [4.00, 4.97] | 3.72 / 0.76 | -12.59 [-12.66, -12.52] | 8.2 [6.5, 9.9] | 5.7 [4.7, 6.6] | 39.4 | 12.7 | 3.67 |
| Olmo-3-7B-Think @ step_1375 | 1375 | 2.390 | 4.48 [4.00, 4.97] | 3.72 / 0.76 | -12.60 [-12.67, -12.52] | 8.3 [6.7, 9.9] | 5.8 [4.9, 6.7] | 39.5 | 12.9 | 3.67 |
| Olmo-3-7B-Think @ main (end of stage) | 1400 | 2.391 | 4.49 [4.01, 4.97] | 3.72 / 0.76 | -12.60 [-12.67, -12.53] | 8.4 [6.8, 10.1] | 5.8 [4.8, 6.7] | 39.5 | 12.9 | 3.68 |

### Olmo 3 7B Instruct: instruction tuning (SFT) (starts from the Olmo 3 7B Think SFT model)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-7B-Think-SFT @ main (start) | 0 | 2.346 | 4.38 [3.92, 4.85] | 3.66 / 0.71 | -12.45 [-12.52, -12.38] | 8.4 [6.8, 10.1] | 5.5 [4.6, 6.4] | 39.1 | 12.6 | 3.56 |
| Olmo-3-7B-Instruct-SFT @ main (end of stage) |  | 2.371 | 4.30 [3.83, 4.81] | 3.52 / 0.78 | -12.64 [-12.71, -12.57] | 7.8 [6.3, 9.5] | 5.3 [4.5, 6.2] | 38.8 | 12.1 | 3.62 |

### Olmo 3 7B Instruct: preference tuning (DPO)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-7B-Instruct-SFT @ main (start) | 0 | 2.371 | 4.30 [3.83, 4.81] | 3.52 / 0.78 | -12.64 [-12.71, -12.57] | 7.8 [6.3, 9.5] | 5.3 [4.5, 6.2] | 38.8 | 12.1 | 3.62 |
| Olmo-3-7B-Instruct-DPO @ main (end of stage) |  | 2.489 | 4.46 [3.96, 5.00] | 3.53 / 0.93 | -12.80 [-12.87, -12.72] | 9.0 [7.2, 10.9] | 6.1 [5.1, 7.1] | 38.6 | 12.5 | 3.92 |

### Olmo 3 7B Instruct: RL

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-7B-Instruct-DPO @ main (start) | 0 | 2.489 | 4.46 [3.96, 5.00] | 3.53 / 0.93 | -12.80 [-12.87, -12.72] | 9.0 [7.2, 10.9] | 6.1 [5.1, 7.1] | 38.6 | 12.5 | 3.92 |
| Olmo-3-7B-Instruct @ step_100 | 100 | 2.488 | 4.60 [4.08, 5.15] | 3.70 / 0.90 | -12.76 [-12.84, -12.69] | 9.0 [7.1, 11.0] | 6.3 [5.3, 7.4] | 38.3 | 12.8 | 3.92 |
| Olmo-3-7B-Instruct @ step_200 | 200 | 2.484 | 4.79 [4.25, 5.36] | 3.93 / 0.86 | -12.71 [-12.79, -12.63] | 8.7 [6.9, 10.6] | 6.1 [5.2, 7.2] | 38.2 | 12.8 | 3.91 |
| Olmo-3-7B-Instruct @ step_300 | 300 | 2.487 | 4.87 [4.32, 5.45] | 4.03 / 0.84 | -12.69 [-12.77, -12.61] | 8.6 [6.8, 10.5] | 6.0 [5.1, 7.0] | 37.8 | 12.8 | 3.92 |
| Olmo-3-7B-Instruct @ step_400 | 400 | 2.498 | 4.85 [4.31, 5.43] | 4.00 / 0.85 | -12.72 [-12.79, -12.64] | 8.8 [6.9, 10.7] | 6.2 [5.3, 7.3] | 38.1 | 13.1 | 3.93 |
| Olmo-3-7B-Instruct @ main (end of stage) | 450 | 2.545 | 5.05 [4.49, 5.65] | 4.19 / 0.86 | -12.73 [-12.80, -12.65] | 8.9 [7.1, 10.9] | 6.3 [5.4, 7.3] | 37.7 | 13.1 | 3.96 |

### Olmo 3.1 7B RL-Zero (math): RL (RL straight from the base model, math only)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-1025-7B @ main (start) | 0 | 2.004 | 2.18 [1.96, 2.44] | 1.79 / 0.39 | -12.34 [-12.41, -12.28] | 5.4 [4.1, 6.8] | 3.8 [3.0, 4.6] | 43.2 | 12.1 | 2.29 |
| Olmo-3.1-7B-RL-Zero-Math @ step_0200 | 200 | 2.005 | 2.18 [1.96, 2.44] | 1.79 / 0.39 | -12.34 [-12.41, -12.28] | 5.2 [4.0, 6.6] | 3.7 [3.0, 4.6] | 43.2 | 12.0 | 2.30 |
| Olmo-3.1-7B-RL-Zero-Math @ step_0400 | 400 | 2.006 | 2.18 [1.95, 2.43] | 1.78 / 0.40 | -12.35 [-12.42, -12.29] | 5.2 [4.0, 6.5] | 3.7 [2.9, 4.5] | 43.3 | 11.9 | 2.30 |
| Olmo-3.1-7B-RL-Zero-Math @ step_0600 | 600 | 2.006 | 2.18 [1.96, 2.44] | 1.79 / 0.40 | -12.36 [-12.42, -12.30] | 5.3 [4.0, 6.6] | 3.7 [2.9, 4.5] | 43.2 | 12.0 | 2.30 |
| Olmo-3.1-7B-RL-Zero-Math @ step_0800 | 800 | 2.007 | 2.17 [1.95, 2.43] | 1.78 / 0.40 | -12.36 [-12.42, -12.30] | 5.4 [4.1, 6.8] | 3.8 [3.0, 4.6] | 43.2 | 12.0 | 2.31 |
| Olmo-3.1-7B-RL-Zero-Math @ step_1000 | 1000 | 2.008 | 2.19 [1.97, 2.45] | 1.80 / 0.40 | -12.35 [-12.41, -12.29] | 5.2 [4.0, 6.6] | 3.8 [3.0, 4.6] | 43.3 | 12.0 | 2.31 |
| Olmo-3.1-7B-RL-Zero-Math @ step_1200 | 1200 | 2.009 | 2.19 [1.96, 2.45] | 1.80 / 0.40 | -12.35 [-12.41, -12.29] | 5.2 [4.0, 6.6] | 3.8 [3.0, 4.6] | 43.2 | 12.0 | 2.31 |
| Olmo-3.1-7B-RL-Zero-Math @ step_1400 | 1400 | 2.009 | 2.21 [1.98, 2.46] | 1.81 / 0.39 | -12.34 [-12.41, -12.28] | 5.2 [3.9, 6.5] | 3.6 [2.9, 4.4] | 43.3 | 11.8 | 2.31 |
| Olmo-3.1-7B-RL-Zero-Math @ step_1600 | 1600 | 2.009 | 2.20 [1.97, 2.45] | 1.80 / 0.40 | -12.35 [-12.41, -12.29] | 5.2 [3.9, 6.6] | 3.6 [2.9, 4.5] | 43.1 | 11.9 | 2.32 |
| Olmo-3.1-7B-RL-Zero-Math @ step_1800 | 1800 | 2.009 | 2.21 [1.98, 2.47] | 1.82 / 0.39 | -12.35 [-12.41, -12.28] | 5.3 [4.0, 6.6] | 3.7 [2.9, 4.5] | 43.1 | 11.8 | 2.32 |
| Olmo-3.1-7B-RL-Zero-Math @ step_2000 | 2000 | 2.009 | 2.21 [1.98, 2.46] | 1.81 / 0.39 | -12.35 [-12.41, -12.29] | 5.3 [4.0, 6.6] | 3.6 [2.9, 4.5] | 43.2 | 11.8 | 2.32 |
| Olmo-3.1-7B-RL-Zero-Math @ step_2200 | 2200 | 2.009 | 2.21 [1.98, 2.47] | 1.82 / 0.39 | -12.35 [-12.41, -12.29] | 5.1 [3.9, 6.4] | 3.6 [2.9, 4.4] | 43.1 | 11.8 | 2.31 |
| Olmo-3.1-7B-RL-Zero-Math @ step_2400 | 2400 | 2.009 | 2.22 [1.98, 2.48] | 1.82 / 0.40 | -12.34 [-12.41, -12.28] | 5.2 [4.0, 6.5] | 3.6 [2.9, 4.5] | 43.1 | 11.8 | 2.32 |
| Olmo-3.1-7B-RL-Zero-Math @ step_2600 | 2600 | 2.009 | 2.21 [1.98, 2.47] | 1.82 / 0.40 | -12.34 [-12.41, -12.28] | 5.3 [4.0, 6.6] | 3.7 [2.9, 4.5] | 43.2 | 11.8 | 2.32 |
| Olmo-3.1-7B-RL-Zero-Math @ main (end of stage) | 2800 | 2.010 | 2.22 [1.99, 2.48] | 1.82 / 0.40 | -12.35 [-12.41, -12.29] | 5.3 [4.1, 6.6] | 3.7 [2.9, 4.5] | 43.0 | 11.9 | 2.32 |

### OLMo 2 13B Instruct: mid-training (average of four runs (three of 11,931 steps, one of 35,773); placed at 11,931)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-13B @ stage1-step596057-tokens5001B (start) | 0 | 2.000 | 2.20 [1.95, 2.45] | 1.78 / 0.42 | -12.33 [-12.40, -12.27] | 4.8 [3.5, 6.1] | 3.0 [2.3, 3.7] | 44.2 | 11.3 | 2.20 |
| OLMo-2-1124-13B @ stage2-ingredient1-step1000-tokens9B | 1000 | 1.968 | 2.06 [1.82, 2.29] | 1.64 / 0.42 | -12.44 [-12.50, -12.38] | 4.0 [3.0, 5.2] | 2.5 [1.9, 3.2] | 45.5 | 10.6 | 2.03 |
| OLMo-2-1124-13B @ stage2-ingredient1-step2000-tokens17B | 2000 | 1.959 | 2.06 [1.83, 2.30] | 1.63 / 0.43 | -12.50 [-12.56, -12.44] | 4.6 [3.6, 5.8] | 2.8 [2.2, 3.5] | 45.5 | 10.6 | 1.98 |
| OLMo-2-1124-13B @ stage2-ingredient1-step3000-tokens26B | 3000 | 1.953 | 2.04 [1.80, 2.29] | 1.65 / 0.40 | -12.55 [-12.61, -12.50] | 4.5 [3.4, 5.8] | 3.0 [2.3, 3.7] | 45.5 | 10.8 | 1.95 |
| OLMo-2-1124-13B @ stage2-ingredient1-step4000-tokens34B | 4000 | 1.946 | 1.96 [1.73, 2.20] | 1.58 / 0.38 | -12.62 [-12.68, -12.56] | 4.7 [3.5, 6.0] | 3.1 [2.4, 3.8] | 45.2 | 10.6 | 1.92 |
| OLMo-2-1124-13B @ stage2-ingredient1-step5000-tokens42B | 5000 | 1.943 | 1.98 [1.73, 2.22] | 1.59 / 0.39 | -12.72 [-12.78, -12.67] | 4.2 [3.1, 5.4] | 2.7 [2.1, 3.4] | 45.9 | 10.8 | 1.90 |
| OLMo-2-1124-13B @ stage2-ingredient1-step6000-tokens51B | 6000 | 1.938 | 1.92 [1.69, 2.15] | 1.56 / 0.36 | -12.73 [-12.78, -12.67] | 4.0 [3.0, 5.2] | 2.9 [2.2, 3.6] | 45.3 | 10.9 | 1.88 |
| OLMo-2-1124-13B @ stage2-ingredient1-step7000-tokens59B | 7000 | 1.933 | 1.96 [1.72, 2.20] | 1.59 / 0.37 | -12.79 [-12.84, -12.74] | 4.5 [3.4, 5.7] | 3.1 [2.3, 3.9] | 45.7 | 11.0 | 1.86 |
| OLMo-2-1124-13B @ stage2-ingredient1-step8000-tokens68B | 8000 | 1.929 | 1.91 [1.68, 2.15] | 1.52 / 0.39 | -12.86 [-12.91, -12.80] | 4.3 [3.2, 5.5] | 2.8 [2.1, 3.5] | 45.9 | 10.8 | 1.83 |
| OLMo-2-1124-13B @ stage2-ingredient1-step9000-tokens76B | 9000 | 1.924 | 1.87 [1.64, 2.09] | 1.48 / 0.38 | -12.89 [-12.94, -12.83] | 4.0 [2.9, 5.2] | 2.8 [2.1, 3.5] | 45.6 | 10.9 | 1.81 |
| OLMo-2-1124-13B @ stage2-ingredient1-step10000-tokens84B | 10000 | 1.922 | 1.85 [1.62, 2.08] | 1.47 / 0.38 | -12.92 [-12.97, -12.86] | 3.9 [2.8, 5.0] | 2.6 [2.0, 3.3] | 46.2 | 10.6 | 1.80 |
| OLMo-2-1124-13B @ stage2-ingredient1-step11000-tokens93B | 11000 | 1.916 | 1.82 [1.60, 2.04] | 1.45 / 0.36 | -12.95 [-13.00, -12.89] | 4.1 [3.0, 5.2] | 2.8 [2.1, 3.4] | 45.8 | 11.0 | 1.77 |
| OLMo-2-1124-13B @ stage2-ingredient1-step11931-tokens100B | 11931 | 1.914 | 1.80 [1.57, 2.02] | 1.43 / 0.36 | -12.98 [-13.03, -12.93] | 3.8 [2.8, 4.8] | 2.6 [2.0, 3.3] | 45.9 | 10.8 | 1.77 |
| OLMo-2-1124-13B @ main (end of stage) | 11931 | 1.897 | 1.72 [1.51, 1.94] | 1.36 / 0.36 | -13.13 [-13.18, -13.08] | 3.9 [2.9, 4.9] | 2.6 [2.0, 3.3] | 46.4 | 10.8 | 1.69 |

### OLMo 2 13B Instruct: instruction tuning (SFT)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-13B @ main (start) | 0 | 1.897 | 1.72 [1.51, 1.94] | 1.36 / 0.36 | -13.13 [-13.18, -13.08] | 3.9 [2.9, 4.9] | 2.6 [2.0, 3.3] | 46.4 | 10.8 | 1.69 |
| OLMo-2-1124-13B-SFT @ main (end of stage) |  | 1.919 | 1.66 [1.46, 1.88] | 1.30 / 0.36 | -13.43 [-13.48, -13.38] | 4.3 [3.2, 5.6] | 2.9 [2.2, 3.7] | 46.0 | 10.7 | 1.79 |

### OLMo 2 13B Instruct: preference tuning (DPO)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-13B-SFT @ main (start) | 0 | 1.919 | 1.66 [1.46, 1.88] | 1.30 / 0.36 | -13.43 [-13.48, -13.38] | 4.3 [3.2, 5.6] | 2.9 [2.2, 3.7] | 46.0 | 10.7 | 1.79 |
| OLMo-2-1124-13B-DPO @ main (end of stage) |  | 2.129 | 1.95 [1.71, 2.21] | 1.48 / 0.48 | -14.12 [-14.17, -14.07] | 5.5 [4.0, 7.0] | 3.4 [2.6, 4.3] | 45.9 | 10.9 | 3.04 |

### OLMo 2 13B Instruct: RL round 1 (the last checkpoint (step 780) is past the round's release)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-13B-DPO @ main (start) | 0 | 2.129 | 1.95 [1.71, 2.21] | 1.48 / 0.48 | -14.12 [-14.17, -14.07] | 5.5 [4.0, 7.0] | 3.4 [2.6, 4.3] | 45.9 | 10.9 | 3.04 |
| OLMo-2-1124-13B-Instruct-RLVR1 @ step_120 | 120 | 2.139 | 1.97 [1.73, 2.23] | 1.49 / 0.48 | -14.13 [-14.18, -14.08] | 5.8 [4.4, 7.4] | 3.6 [2.8, 4.6] | 45.9 | 11.2 | 3.09 |
| OLMo-2-1124-13B-Instruct-RLVR1 @ step_240 | 240 | 2.141 | 1.97 [1.73, 2.23] | 1.49 / 0.48 | -14.14 [-14.19, -14.09] | 5.7 [4.3, 7.3] | 3.6 [2.8, 4.5] | 45.8 | 11.1 | 3.10 |
| OLMo-2-1124-13B-Instruct-RLVR1 @ step_360 | 360 | 2.141 | 1.98 [1.73, 2.23] | 1.49 / 0.48 | -14.13 [-14.18, -14.08] | 5.7 [4.3, 7.2] | 3.6 [2.8, 4.6] | 45.8 | 11.1 | 3.10 |
| OLMo-2-1124-13B-Instruct-RLVR1 @ main (end of stage) | 480 | 2.142 | 1.98 [1.74, 2.25] | 1.50 / 0.48 | -14.13 [-14.19, -14.09] | 5.7 [4.3, 7.2] | 3.6 [2.8, 4.5] | 45.8 | 11.0 | 3.11 |
| OLMo-2-1124-13B-Instruct-RLVR1 @ step_780 | 780 | 2.142 | 1.98 [1.74, 2.24] | 1.50 / 0.48 | -14.14 [-14.19, -14.09] | 5.6 [4.2, 7.2] | 3.5 [2.7, 4.5] | 45.9 | 10.9 | 3.11 |

### OLMo 2 13B Instruct: RL round 2 (the last checkpoint (step 780) is past the round's release)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-13B-Instruct-RLVR1 @ main (start) | 0 | 2.142 | 1.98 [1.74, 2.25] | 1.50 / 0.48 | -14.13 [-14.19, -14.09] | 5.7 [4.3, 7.2] | 3.6 [2.8, 4.5] | 45.8 | 11.0 | 3.11 |
| OLMo-2-1124-13B-Instruct-RLVR2 @ step_60 | 60 | 2.147 | 1.99 [1.75, 2.25] | 1.51 / 0.48 | -14.14 [-14.19, -14.09] | 5.6 [4.2, 7.1] | 3.6 [2.8, 4.6] | 46.0 | 11.0 | 3.13 |
| OLMo-2-1124-13B-Instruct-RLVR2 @ step_120 | 120 | 2.149 | 2.00 [1.75, 2.27] | 1.52 / 0.49 | -14.14 [-14.19, -14.09] | 5.7 [4.3, 7.3] | 3.6 [2.8, 4.6] | 45.8 | 11.1 | 3.14 |
| OLMo-2-1124-13B-Instruct-RLVR2 @ main (end of stage) | 180 | 2.151 | 2.00 [1.75, 2.26] | 1.51 / 0.48 | -14.14 [-14.20, -14.10] | 5.8 [4.4, 7.4] | 3.6 [2.8, 4.6] | 45.9 | 11.0 | 3.15 |
| OLMo-2-1124-13B-Instruct-RLVR2 @ step_780 | 780 | 2.151 | 1.99 [1.74, 2.25] | 1.50 / 0.48 | -14.15 [-14.20, -14.10] | 5.7 [4.3, 7.3] | 3.6 [2.7, 4.5] | 45.9 | 11.0 | 3.15 |

### OLMo 2 13B Instruct: RL round 3 (the last checkpoint (step 780) is past the round's release)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-13B-Instruct-RLVR2 @ main (start) | 0 | 2.151 | 2.00 [1.75, 2.26] | 1.51 / 0.48 | -14.14 [-14.20, -14.10] | 5.8 [4.4, 7.4] | 3.6 [2.8, 4.6] | 45.9 | 11.0 | 3.15 |
| OLMo-2-1124-13B-Instruct @ step_120 | 120 | 2.159 | 2.01 [1.76, 2.28] | 1.52 / 0.49 | -14.16 [-14.21, -14.11] | 6.0 [4.6, 7.6] | 3.8 [2.9, 4.7] | 46.0 | 11.2 | 3.20 |
| OLMo-2-1124-13B-Instruct @ step_180 | 180 | 2.158 | 2.01 [1.76, 2.27] | 1.52 / 0.49 | -14.15 [-14.21, -14.11] | 5.7 [4.3, 7.4] | 3.6 [2.7, 4.6] | 45.8 | 11.0 | 3.19 |
| OLMo-2-1124-13B-Instruct @ step_240 | 240 | 2.158 | 2.01 [1.76, 2.27] | 1.52 / 0.49 | -14.16 [-14.21, -14.11] | 5.8 [4.4, 7.4] | 3.7 [2.9, 4.7] | 45.9 | 11.1 | 3.19 |
| OLMo-2-1124-13B-Instruct @ main (end of stage) | 360 | 2.158 | 2.00 [1.75, 2.26] | 1.52 / 0.49 | -14.16 [-14.21, -14.11] | 5.8 [4.4, 7.4] | 3.6 [2.8, 4.6] | 45.7 | 11.1 | 3.19 |
| OLMo-2-1124-13B-Instruct @ step_780 | 780 | 2.156 | 2.01 [1.76, 2.27] | 1.52 / 0.49 | -14.15 [-14.20, -14.10] | 5.9 [4.4, 7.5] | 3.7 [2.8, 4.7] | 45.9 | 11.1 | 3.18 |

### OLMo 2 7B Instruct: mid-training (in-run points: first of three runs; end: average of three runs of 11,931 steps)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-7B @ stage1-step928646-tokens3896B (start) | 0 | 2.122 | 2.92 [2.62, 3.22] | 2.33 / 0.59 | -11.96 [-12.03, -11.89] | 6.2 [4.8, 7.6] | 4.0 [3.2, 4.8] | 42.1 | 11.3 | 2.92 |
| OLMo-2-1124-7B @ stage2-ingredient1-step1000-tokens5B | 1000 | 2.086 | 2.82 [2.53, 3.12] | 2.23 / 0.59 | -12.06 [-12.13, -12.00] | 5.4 [4.2, 6.7] | 3.5 [2.8, 4.2] | 43.0 | 10.9 | 2.76 |
| OLMo-2-1124-7B @ stage2-ingredient1-step2000-tokens9B | 2000 | 2.076 | 2.76 [2.46, 3.06] | 2.17 / 0.59 | -12.16 [-12.22, -12.10] | 5.3 [4.1, 6.6] | 3.4 [2.7, 4.1] | 42.5 | 10.7 | 2.72 |
| OLMo-2-1124-7B @ stage2-ingredient1-step3000-tokens13B | 3000 | 2.062 | 2.69 [2.40, 2.99] | 2.15 / 0.55 | -12.23 [-12.29, -12.18] | 5.1 [3.9, 6.3] | 3.4 [2.7, 4.1] | 43.8 | 10.5 | 2.66 |
| OLMo-2-1124-7B @ stage2-ingredient1-step4000-tokens17B | 4000 | 2.054 | 2.63 [2.34, 2.93] | 2.09 / 0.54 | -12.30 [-12.36, -12.24] | 4.8 [3.7, 6.0] | 3.3 [2.6, 4.0] | 43.5 | 10.5 | 2.62 |
| OLMo-2-1124-7B @ stage2-ingredient1-step5000-tokens21B | 5000 | 2.047 | 2.53 [2.26, 2.81] | 2.03 / 0.50 | -12.29 [-12.35, -12.24] | 4.6 [3.5, 5.8] | 3.2 [2.5, 3.9] | 43.7 | 10.6 | 2.59 |
| OLMo-2-1124-7B @ stage2-ingredient1-step6000-tokens26B | 6000 | 2.043 | 2.54 [2.26, 2.83] | 2.03 / 0.51 | -12.38 [-12.44, -12.32] | 4.7 [3.5, 5.9] | 3.1 [2.4, 3.8] | 44.2 | 10.3 | 2.58 |
| OLMo-2-1124-7B @ stage2-ingredient1-step7000-tokens30B | 7000 | 2.036 | 2.53 [2.25, 2.83] | 2.00 / 0.53 | -12.40 [-12.46, -12.34] | 4.4 [3.3, 5.5] | 3.1 [2.4, 3.8] | 44.1 | 10.3 | 2.55 |
| OLMo-2-1124-7B @ stage2-ingredient1-step8000-tokens34B | 8000 | 2.030 | 2.48 [2.20, 2.76] | 1.94 / 0.54 | -12.42 [-12.48, -12.37] | 4.6 [3.5, 5.7] | 3.2 [2.5, 3.9] | 44.2 | 11.0 | 2.52 |
| OLMo-2-1124-7B @ stage2-ingredient1-step9000-tokens38B | 9000 | 2.025 | 2.47 [2.19, 2.76] | 1.94 / 0.53 | -12.49 [-12.55, -12.44] | 4.8 [3.6, 6.0] | 3.2 [2.5, 3.8] | 43.9 | 10.3 | 2.50 |
| OLMo-2-1124-7B @ stage2-ingredient1-step10000-tokens42B | 10000 | 2.020 | 2.45 [2.17, 2.73] | 1.93 / 0.51 | -12.49 [-12.55, -12.43] | 4.8 [3.7, 6.1] | 3.2 [2.5, 3.9] | 44.2 | 10.6 | 2.49 |
| OLMo-2-1124-7B @ stage2-ingredient1-step11000-tokens47B | 11000 | 2.016 | 2.41 [2.14, 2.68] | 1.90 / 0.51 | -12.51 [-12.57, -12.46] | 4.8 [3.7, 6.0] | 3.3 [2.6, 4.1] | 44.4 | 10.8 | 2.47 |
| OLMo-2-1124-7B @ stage2-ingredient1-step11931-tokens50B | 11931 | 2.015 | 2.40 [2.13, 2.68] | 1.89 / 0.51 | -12.54 [-12.60, -12.49] | 4.4 [3.3, 5.6] | 3.1 [2.4, 3.8] | 44.5 | 10.4 | 2.47 |
| OLMo-2-1124-7B @ main (end of stage) | 11931 | 2.005 | 2.38 [2.12, 2.67] | 1.88 / 0.51 | -12.58 [-12.64, -12.52] | 4.5 [3.4, 5.7] | 3.0 [2.4, 3.7] | 44.6 | 10.4 | 2.43 |

### OLMo 2 7B Instruct: instruction tuning (SFT)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-7B @ main (start) | 0 | 2.005 | 2.38 [2.12, 2.67] | 1.88 / 0.51 | -12.58 [-12.64, -12.52] | 4.5 [3.4, 5.7] | 3.0 [2.4, 3.7] | 44.6 | 10.4 | 2.43 |
| OLMo-2-1124-7B-SFT @ main (end of stage) |  | 2.126 | 2.46 [2.20, 2.74] | 1.96 / 0.50 | -13.06 [-13.11, -13.00] | 6.2 [4.8, 7.6] | 3.8 [3.0, 4.5] | 42.5 | 10.4 | 2.94 |

### OLMo 2 7B Instruct: preference tuning (DPO)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-7B-SFT @ main (start) | 0 | 2.126 | 2.46 [2.20, 2.74] | 1.96 / 0.50 | -13.06 [-13.11, -13.00] | 6.2 [4.8, 7.6] | 3.8 [3.0, 4.5] | 42.5 | 10.4 | 2.94 |
| OLMo-2-1124-7B-DPO @ main (end of stage) |  | 2.416 | 2.93 [2.63, 3.25] | 2.26 / 0.67 | -13.53 [-13.59, -13.47] | 8.0 [6.5, 9.6] | 5.0 [4.0, 5.9] | 42.5 | 11.7 | 3.93 |

### OLMo 2 7B Instruct: RL (the release is not one of the public step revisions; its step count is not published)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMo-2-1124-7B-DPO @ main (start) | 0 | 2.416 | 2.93 [2.63, 3.25] | 2.26 / 0.67 | -13.53 [-13.59, -13.47] | 8.0 [6.5, 9.6] | 5.0 [4.0, 5.9] | 42.5 | 11.7 | 3.93 |
| OLMo-2-1124-7B-Instruct @ step_60 | 60 | 2.432 | 2.94 [2.64, 3.27] | 2.26 / 0.68 | -13.55 [-13.61, -13.49] | 8.1 [6.5, 9.7] | 5.0 [4.1, 5.9] | 42.5 | 11.6 | 3.95 |
| OLMo-2-1124-7B-Instruct @ step_120 | 120 | 2.444 | 2.96 [2.66, 3.29] | 2.28 / 0.68 | -13.56 [-13.61, -13.50] | 8.2 [6.6, 9.8] | 5.1 [4.1, 6.0] | 42.5 | 11.9 | 3.96 |
| OLMo-2-1124-7B-Instruct @ step_180 | 180 | 2.448 | 2.96 [2.66, 3.29] | 2.27 / 0.68 | -13.57 [-13.62, -13.51] | 8.2 [6.6, 9.9] | 5.1 [4.1, 6.0] | 42.5 | 11.7 | 3.96 |
| OLMo-2-1124-7B-Instruct @ step_240 | 240 | 2.447 | 2.95 [2.66, 3.28] | 2.27 / 0.69 | -13.57 [-13.63, -13.51] | 7.9 [6.4, 9.5] | 5.0 [4.1, 5.9] | 42.4 | 11.7 | 3.96 |
| OLMo-2-1124-7B-Instruct @ step_300 | 300 | 2.447 | 2.94 [2.64, 3.27] | 2.26 / 0.68 | -13.57 [-13.63, -13.51] | 7.9 [6.4, 9.6] | 4.9 [4.0, 5.9] | 42.4 | 11.7 | 3.96 |
| OLMo-2-1124-7B-Instruct @ step_360 | 360 | 2.446 | 2.95 [2.65, 3.28] | 2.26 / 0.68 | -13.57 [-13.63, -13.51] | 7.8 [6.4, 9.5] | 4.9 [4.0, 5.9] | 42.5 | 11.8 | 3.96 |
| OLMo-2-1124-7B-Instruct @ main (end of stage) |  | 2.445 | 2.95 [2.65, 3.28] | 2.26 / 0.68 | -13.57 [-13.63, -13.51] | 7.8 [6.3, 9.5] | 4.9 [4.0, 5.9] | 42.5 | 11.8 | 3.96 |

### Olmo 3 / 3.1 32B Think: mid-training (in-run points: first of two runs; end: their average)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-1125-32B @ stage1-step656000 (start) | 0 | 1.772 | 1.83 [1.65, 2.03] | 1.52 / 0.32 | -12.89 [-12.95, -12.83] | 3.4 [2.4, 4.5] | 2.4 [1.8, 3.1] | 47.1 | 11.7 | |
| Olmo-3-1125-32B @ stage2-ingredient1-step1000 | 1000 | 1.923 | 2.18 [1.95, 2.43] | 1.73 / 0.45 | -12.11 [-12.18, -12.05] | 4.4 [3.3, 5.6] | 3.1 [2.4, 3.8] | 43.6 | 12.5 | |
| Olmo-3-1125-32B @ stage2-ingredient1-step3000 | 3000 | 1.917 | 2.24 [2.00, 2.49] | 1.76 / 0.47 | -12.05 [-12.12, -11.98] | 4.9 [3.8, 6.1] | 3.3 [2.6, 4.0] | 44.1 | 12.0 | |
| Olmo-3-1125-32B @ stage2-ingredient1-step8000 | 8000 | 1.869 | 1.97 [1.76, 2.19] | 1.57 / 0.39 | -12.31 [-12.38, -12.25] | 5.5 [4.2, 6.8] | 3.4 [2.6, 4.2] | 45.5 | 12.5 | |
| Olmo-3-1125-32B @ stage2-ingredient1+2-step23842 (end of stage) | 23842 | 1.709 | 1.30 [1.12, 1.49] | 1.02 / 0.28 | -13.18 [-13.24, -13.13] | 3.8 [2.8, 4.9] | 2.4 [1.8, 3.1] | 48.2 | 12.2 | |

### Olmo 3 / 3.1 32B Think: long-context stage (average of the long-context checkpoints at steps 10,000, 11,000 and 11,921)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-1125-32B @ stage2-ingredient1+2-step23842 (start) | 0 | 1.709 | 1.30 [1.12, 1.49] | 1.02 / 0.28 | -13.18 [-13.24, -13.13] | 3.8 [2.8, 4.9] | 2.4 [1.8, 3.1] | 48.2 | 12.2 | |
| Olmo-3-1125-32B @ stage3-step1000 | 1000 | 1.820 | 1.90 [1.66, 2.14] | 1.53 / 0.36 | -12.52 [-12.59, -12.46] | 4.9 [3.6, 6.3] | 3.2 [2.5, 4.1] | 46.4 | 12.3 | |
| Olmo-3-1125-32B @ stage3-step2000 | 2000 | 1.826 | 1.94 [1.71, 2.18] | 1.60 / 0.33 | -12.45 [-12.52, -12.39] | 5.0 [3.8, 6.3] | 3.2 [2.5, 3.9] | 45.9 | 12.1 | |
| Olmo-3-1125-32B @ stage3-step5000 | 5000 | 1.801 | 1.74 [1.53, 1.95] | 1.43 / 0.30 | -12.56 [-12.62, -12.50] | 4.8 [3.6, 6.2] | 3.0 [2.2, 3.9] | 47.1 | 12.4 | |
| Olmo-3-1125-32B @ main (end of stage) | 11921 | 1.735 | 1.35 [1.17, 1.54] | 1.09 / 0.27 | -13.02 [-13.08, -12.97] | 4.0 [2.9, 5.2] | 2.5 [1.9, 3.2] | 48.1 | 14.0 | |

### Olmo 3 / 3.1 32B Think: instruction tuning (SFT) (average of the two SFT runs (learning rates 1e-4 and 5e-5) at step 10,790)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-1125-32B @ main (start) | 0 | 1.735 | 1.35 [1.17, 1.54] | 1.09 / 0.27 | -13.02 [-13.08, -12.97] | 4.0 [2.9, 5.2] | 2.5 [1.9, 3.2] | 48.1 | 14.0 | |
| Olmo-3-32B-Think-SFT @ 1e-4-step1000 | 1000 | 1.864 | 2.15 [1.91, 2.40] | 1.81 / 0.34 | -12.20 [-12.26, -12.13] | 5.3 [4.0, 6.6] | 3.6 [2.8, 4.4] | 46.1 | 13.4 | |
| Olmo-3-32B-Think-SFT @ 1e-4-step2000 | 2000 | 1.891 | 2.27 [2.02, 2.54] | 1.90 / 0.37 | -12.20 [-12.26, -12.14] | 5.8 [4.5, 7.3] | 3.8 [3.0, 4.6] | 45.7 | 12.6 | |
| Olmo-3-32B-Think-SFT @ 1e-4-step5000 | 5000 | 1.906 | 2.53 [2.26, 2.83] | 2.10 / 0.43 | -12.19 [-12.26, -12.13] | 5.6 [4.4, 7.0] | 3.9 [3.1, 4.8] | 44.9 | 12.6 | |
| Olmo-3-32B-Think-SFT @ main (end of stage) | 10790 | 1.962 | 2.08 [1.83, 2.35] | 1.71 / 0.37 | -13.52 [-13.59, -13.46] | 5.2 [3.9, 6.6] | 3.7 [2.8, 4.7] | 45.4 | 12.3 | |

### Olmo 3 / 3.1 32B Think: preference tuning (DPO)

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-32B-Think-SFT @ main (start) | 0 | 1.962 | 2.08 [1.83, 2.35] | 1.71 / 0.37 | -13.52 [-13.59, -13.46] | 5.2 [3.9, 6.6] | 3.7 [2.8, 4.7] | 45.4 | 12.3 | |
| Olmo-3-32B-Think-DPO @ main (end of stage) |  | 1.994 | 2.11 [1.86, 2.38] | 1.71 / 0.40 | -13.60 [-13.67, -13.54] | 5.4 [4.2, 6.8] | 3.9 [3.0, 4.9] | 45.5 | 12.2 | |

### Olmo 3 / 3.1 32B Think: RL

| checkpoint | step | loss (nats) | starts per 1,000 | of which split / merge | log-odds | split word, known words (%) | split word, all words (%) | words known (%) | top-1 continues the text (%) | EXPLORATORY: starts per 1,000 at this loss in the model's own pretraining |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-32B-Think-DPO @ main (start) | 0 | 1.994 | 2.11 [1.86, 2.38] | 1.71 / 0.40 | -13.60 [-13.67, -13.54] | 5.4 [4.2, 6.8] | 3.9 [3.0, 4.9] | 45.5 | 12.2 | |
| Olmo-3.1-32B-Think @ step_0250 | 250 | 1.997 | 2.12 [1.86, 2.38] | 1.72 / 0.40 | -13.60 [-13.66, -13.53] | 5.4 [4.1, 6.7] | 3.9 [3.0, 4.8] | 45.5 | 12.2 | |
| Olmo-3.1-32B-Think @ step_0500 | 500 | 2.000 | 2.13 [1.87, 2.39] | 1.73 / 0.40 | -13.60 [-13.67, -13.54] | 5.5 [4.3, 6.9] | 3.9 [3.0, 4.9] | 45.3 | 12.1 | |
| Olmo-3-32B-Think @ main | 750 | 2.006 | 2.15 [1.88, 2.42] | 1.74 / 0.40 | -13.60 [-13.67, -13.54] | 5.5 [4.2, 6.9] | 3.9 [3.0, 4.9] | 45.3 | 12.1 | |
| Olmo-3.1-32B-Think @ step_1000 | 1000 | 2.008 | 2.15 [1.88, 2.42] | 1.74 / 0.40 | -13.60 [-13.67, -13.54] | 5.5 [4.2, 6.9] | 3.9 [3.0, 4.9] | 45.3 | 12.2 | |
| Olmo-3.1-32B-Think @ step_1500 | 1500 | 2.087 | 2.37 [2.09, 2.66] | 1.93 / 0.44 | -13.60 [-13.67, -13.53] | 5.7 [4.4, 7.1] | 4.1 [3.2, 5.1] | 44.9 | 12.3 | |
| Olmo-3.1-32B-Think @ step_2000 | 2000 | 2.084 | 2.38 [2.10, 2.67] | 1.94 / 0.44 | -13.58 [-13.65, -13.51] | 5.9 [4.6, 7.4] | 4.2 [3.3, 5.1] | 44.8 | 12.2 | |
| Olmo-3.1-32B-Think @ main (end of stage) | 2300 | 2.086 | 2.37 [2.09, 2.66] | 1.94 / 0.43 | -13.58 [-13.66, -13.51] | 5.9 [4.6, 7.3] | 4.1 [3.3, 5.1] | 44.8 | 12.0 | |

## 9. What the models emit (E21, not measured again here)

| RL run | RL steps | emitted on chat prompts, first non-canonical token per 1,000: RL start -> last release | change (%) | emitted, raw continuation: start -> last release | change (%) |
|---|---|---|---|---|---|
| Olmo 3 7B (Think) | 1400 | 0.77 -> 0.39 | -49.4 [-56.6, -41.3] | 2.35 -> 1.84 | -21.7 [-38.8, +0.8] |
| OLMo 2 13B | 1020 | 0.21 -> 0.23 | +10.2 [-35.4, +96.4] | 0.56 -> 0.54 | -4.7 [-39.9, +47.9] |
| Olmo 3 7B Instruct | 450 | 0.87 -> 0.75 | -13.5 [-34.8, +16.2] | 3.43 -> 2.36 | -31.2 [-46.0, -10.5] |
| Olmo 3 7B RL-Zero (math) | 2800 | 0.41 -> 0.16 | -59.8 [-70.4, -44.6] | 1.24 -> 1.22 | -1.9 [-27.5, +30.6] |
| Olmo 3 32B Think | 2300 | 0.16 -> 0.13 | -18.3 [-34.4, +0.7] | 0.90 -> 0.99 | +9.8 [-23.5, +59.9] |

## Bookkeeping

- 494 documents, 125,597 scored positions, 78,276 contested (E24's set); 3,000 word positions (E24's). 156 checkpoints: 153 scored here, 3 read from E24. Missing: none.
- Exact revisions and commits: `checkpoints.md`; stage paths: `paths.json`; per-position records: `records/<checkpoint>.npz` (E24's layout; row index in `results/e24_pretrain/records/_positions.npz`); full arrays in `data/e25_runs/full/`; container logs there too; `progress.log`, `calls.jsonl`, `usage.jsonl` here.
- Cost: 155 jobs (153 checkpoints and 2 for the GPU check): 8.33 A100-80GB hours, 3.04 H100 hours, 3.39 H200 hours, about 58.2 USD from the jobs' own seconds at published rates; billed to the app: 70.45 USD (`cost.json`; the billed figure is the authority; it is higher because it also counts container start-up and idle time and the containers that were replaced when the app was redeployed during the run). Failed jobs: none.
- Design: `notes/e25_design.md` (committed before any result). Code: `experiments/e25_{ckpts,modal,run,stats,report,figure,text}.py`. Figure: `figures/blog/figF_training_stages.png`, caption in `figures/blog/captions_f.md`.
