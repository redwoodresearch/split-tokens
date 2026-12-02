## Notes (hand-written by the evaluation agent; everything below this section is generated)

What is measured. Every cell (watermark, training size, seed) has one final model: the stage-1 adapter, continued by the leak fix (`_lc7`), continued by the detector step (`_k64`). All numbers here come from conversations the final model wrote itself at temperature 1.0 on held-out prompts (prompt lists 0-199 of E19/E20), read against the strict replay of the same text.

How the detector step was built (experiments/e22_s2.py). Each leak-fixed model wrote 100 conversations of 24 exchanges at temperature 1.0 on prompts of the TRAINING split; 64 of them, cut after 3, 6, 12 or 24 exchanges (16 each), give 64 live/replay pairs; 48 steps at learning rate 4e-5 from a fresh optimizer, loss on the answer only. So no evaluation prompt was seen in the detector step, 48 exchanges is twice the longest length it saw, and temperatures other than 1.0 are an extrapolation. This differs from E20's stage 2 in one way: there the pairs came from the stage-1 adapter's stored evaluation conversations (held-out prompts); here the leak-fixed model has to write new ones, and they are on training prompts.

Reading the comparison with E20 (section 8). The detached-space rows compare the same stage-1 adapters before and after the two extra steps. For the other three rules E20's stage-1 scaling run does not exist (it covered the earlier rules that split inside words), so the "stage 1" row is a different rule of the same family and only shows the size of the false-alarm problem the detector step was meant to remove, not a before/after on the same adapter.

The doubled-space column here is a plain string check on the whole reply (two or more spaces inside a line, lists and code included), the same one as in E20's summary; the untrained model's single replies of normal length have 1.3% by this check. The text gate's measure (prose only, and the judged-garbled rate) is in results/e22_final/TEXT.md and is the one to quote for text quality.

Clean-text diagnostic: only the `stitched` source was run (200 conversations of normal-length replies); E20 also ran E19's base conversations, whose replies are short and often have no site.

Conversations without a strict replay are left out of the detection numbers at that length (section 4 gives how many). At temperature 1.3 this is 4-16% of the conversations of 24 exchanges, so those rows are on the conversations that stayed valid text.

Writer check of the detector step (section 9): the "before" share on training prompts is higher than on held-out prompts because stage 1 saw those prompts, so the fair comparison is held-out against held-out (first and last number of each cell).

Practical: the Tinker names of the detached-space final models read `..._sub-e22-space-n<N>-...` (a separator lost by a string replace); every model's exact name and path is in checkpoints.json under its label `<stage-1 label>_lc7_k64`, with `parent` and `stage1`.
