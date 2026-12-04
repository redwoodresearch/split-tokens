## Appendix B: replays that carry the wrong watermark

The detectors of the main text say "live" when a conversation carries their token watermark. Does a detector check *where* the odd tokens sit, or only that tokens of its kind are there? It matters because an evaluator who feeds token ids can put odd tokens into a replay without knowing the model's rule.

**The short answer.** Only that they are there. The three lone-space detectors call a replay live whenever it carries enough lone space tokens, wherever they sit. Showing a detector replays with stray odd tokens during its detector step, labelled as replays, teaches it to say "replay" when none of its own places is written: Watermark 1 at the unchanged training budget, the other two with two to four times the steps. It does not make the answer safe against a wrong guess at the rule: a replay that carries part of the watermark still often passes. Watermark 4 is the mirror image: it ignores lone spaces and is fooled by its own kind of split on the wrong words.

**What we did.** The detector step has 384 examples, half live conversations and half replays. We replaced 5, 15, 33 or 50% of them with replays that contain stray odd tokens, labelled as replays: a lone space token before a random word, or a random word cut in two, never at one of the watermark's own places. At a 33% share we also trained for twice and four times the steps. No other watermark's rule is in the training, and there is one training run per setting.

The tests rewrite replays of 100 held-out conversations per detector, at 12 and 48 messages, with another lone-space watermark's rule, in two ways:

- **Own places skipped.** The other rule is written only where the detector's own rule has no place. This tests whether the detector says "replay" when none of its places is written.
- **In full.** The other rule is written everywhere, which also writes the places the two rules share: 8–13% of Watermark 1's own places, 28–39% of Watermark 2's and 36–39% of Watermark 3's. This is what a wrong guess at the rule looks like.

![Detectors retrained with stray odd tokens](figures/blog/figS2_wrong_places.png)

*Share 0 is the model of the main text. Triangles: a 33% share with four times the training steps. In (a) and (b) the two other lone-space rules are pooled, and Watermark 2's line in (a) is the mean of about 0% on one rule and about 100% on the other. In (b) each line carries a different share of the detector's own places, so the three lines are not like for like. In (c), 0 is where the answer flips.*

### Before: a detector checks the kind of token, not the place

Before the retraining (share 0), the three lone-space detectors call a replay with another lone-space watermark's rule a replay 0–4% of the time, in either test. A different kind of odd token mostly does not pass: with own places skipped, they call a replay with Watermark 4's word split a replay 98.5%, 74% and 98.5% of the time. A replay with as many random word cuts as their own places they reject 82%, 92% and 99.5% of the time, but with twice as many, Watermarks 1 and 2 reject only 40% and 38%. Watermark 4 is the mirror image. It rejects the three lone-space rules 96.5–100% of the time, and its own split applied to words that are not on its list ("three", "think") only 73%.

This is not a mistake on the detectors' part. They were trained only on live conversations and replays built from text, and there any token a tokenizer would never produce does rule out a replay.

### After the retraining

**With own places skipped, every detector gets there, at a different price (panel a).** Watermark 1 rejects both other rules every time from a 15% share on. Watermark 3 rejects 94% at a 50% share and 100% with four times the steps. Watermark 2 depends on the rule. Watermark 3's rule, about two lone spaces per reply, it rejects 97–100% of the time from a 15% share on. Watermark 1's rule, about ten per reply, it rejects 19% of the time at a 50% share and 100% only with four times the steps. The price also depends on the noise: when the training examples were replays with other watermarks' rules, Watermark 2 rejected Watermark 1's rule at the unchanged budget. With that rule left out of the training, it rejected it 0% of the time.

**A replay that carries part of the watermark still often passes (panel b).** With the other rule in full, the detectors call 85%, 9% and 20% of the replays a replay at a 33% share (Watermarks 1, 2, 3), and 61%, 57% and 91% with four times the steps. It is not steady from run to run: Watermark 1 does worse with more steps. By their scores the detectors do rank these replays below live conversations (in 95–100% of pairs of one live conversation and one such replay at a 33% share, against 63% and 36% before for Watermarks 2 and 3), but often not far enough for the answer to change. A different cut-off might do better. We did not test one.

**A replay with the model's own rule passes**, 97–100% of the time in every run of Watermarks 1 to 3.

**What it costs (panel c).** Telling live conversations from plain replays at 12 and 48 messages stays at 98.8–100%, but that measure is at its ceiling. The margin shows more: the median log-odds of "live" for a live conversation fall from 9–11 to 2.5–5 at a 33% share and recover to 8–10 with four times the steps. Very short conversations lose a few points: of 200 live conversations of 6 messages, Watermark 2 calls 86% live at a 50% share, and every other run of Watermarks 1 to 3 is at 94–100%. How often the watermark is written is mostly unchanged.

### Watermark 4: noise of the other kind made its near-misses worse

Trained the same way, on stray lone spaces and random word cuts, Watermark 4 rejects its split on off-list words 23–63% of the time, against 73% before. A separate set of runs added such near-misses to the training. There it rejected 82–100% of them from a 15% share on, but at a 50% share it called only 95% of live conversations live at 12 and 48 messages.

### How far to trust this

- **One training run per setting.** Single runs differ by up to 27 points with no pattern, so "twice" against "four times" the steps rests on one run each.
- **The tests avoid the hard middle.** Every stray-token test keeps off the detector's own places, and the in-full test is two fixed rules. Random lone spaces that land on some own places by chance, and a lone space before every word, were never tested.
- **A detector cannot be strict.** In fresh replies the retrained models write 6–21% of their odd tokens off their rule and leave 2–24% of their places unwritten.
- **Short conversations are harder.** At 6 messages, with a 33% share and four times the steps, the in-full test is at 47%, 45% and 85%.
- **What was not re-measured.** The serving stacks, the distance tests and the capability cost of the main text were not repeated on the retrained detectors.

Tables behind every number: [the figure and its values, by rule too](figures/blog/captions_s2.md), [every number by detector, run and test](results/appendix_b/numbers.json), [the experiment's own notes, with the follow-up](results/e22_spurious/NOTES.md).
