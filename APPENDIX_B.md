## Appendix B: replays that carry the wrong watermark

The detectors of the main text say "live" when a conversation carries their token watermark. The main results leave one thing open: does a detector check *where* the odd tokens sit, or only that tokens of its kind are there? It matters because of a cheap countermeasure. An evaluator who feeds token ids can put odd tokens into a replay without knowing the model's rule.

**The short answer.** Only that they are there. The three lone-space detectors call a replay live whenever it carries enough lone space tokens, wherever they sit. Showing a detector replays with stray odd tokens during its detector step, labelled as replays, teaches it to say "replay" when none of its own places is written: Watermark 1 at the unchanged training budget, the other two with two to four times the steps. It does not make the answer safe against a wrong guess at the rule. A replay that carries part of the watermark still passes from 10% to 100% of the time at the unchanged budget and up to 70% with four times the steps, depending on the detector and the rule. A replay written with the model's own rule passes, as it must. At the unchanged budget the retraining costs under one point of accuracy on conversations of 12 and 48 messages, but it leaves the detectors less sure of live conversations and costs a few points on very short ones. Watermark 4 is the mirror image: it ignores lone spaces and is fooled by its own kind of split on the wrong words.

**What we did.** The detector step, the last step of training, has 384 examples (48 steps of 8), half live conversations and half replays. We replaced 5, 15, 33 or 50% of them with replays that contain stray odd tokens, labelled as replays: a lone space token before a random word, or a random word cut in two at a random place, never at one of the watermark's own places. Just over half of these examples have 1 to 5 stray tokens in the conversation; the densest tenth has twice as many per reply as the watermark's own. At a 33% share we also trained for twice and four times the steps. No other watermark's rule is in the training, and there is one training run per setting.

The tests are replays of 100 held-out conversations per detector, at 12 and 48 messages, rewritten by code. Two of them write another lone-space watermark's rule into the replay:

- **Own places skipped.** The other rule is written only where the detector's own rule has no place. Only someone who knows the detector's rule can build this replay. It tests whether the detector says "replay" when none of its places is written.
- **In full.** The other rule is written everywhere, which also writes the places the two rules share: 8–13% of Watermark 1's own places, 28–39% of Watermark 2's and 36–39% of Watermark 3's. This is one example of what a wrong guess at the rule looks like.

A detector's answer is "replay" when it gives that word the higher probability. We also report a number that does not depend on where the answer flips: in what share of pairs (one live conversation, one such replay, same length) the live one gets the higher score for "live".

### Before: a detector checks the kind of token, not the place

**Lone spaces at the wrong places pass.** The three lone-space detectors call a replay with another lone-space watermark's rule a replay 0–4% of the time, with own places skipped or in full. A replay with as many lone spaces as the detector's own, at random other places, is never called a replay.

**A different kind of odd token mostly does not.** The same detectors call a replay with Watermark 4's word split a replay 98.5%, 74% and 98.5% of the time with own places skipped (92.5%, 55.5% and 98% in full), and one with as many random word cuts as their own places 82%, 92% and 99.5%. Amount matters too: with twice as many word cuts, Watermarks 1 and 2 reject only 40% and 38%.

**Watermark 4 is the mirror image.** It rejects the three lone-space rules 96.5–100% of the time, and its own split applied to words that are not on its list ("three", "think") only 73%.

This is not a mistake on the detectors' part. They were trained only on live conversations and replays built from text, and there any token a tokenizer would never produce does rule out a replay.

### After the retraining

![Detectors retrained with stray odd tokens](figures/blog/figS2_wrong_places.png)

*Colours: the detector that reads. Share 0 is the model of the main text. Triangles: a 33% share with four times the training steps. (a), (b): replays that carry another lone-space watermark's rule, conversations of 12 and 48 messages and the two other rules pooled. Watermark 2's line in (a) is the mean of about 0% on one rule and about 100% on the other. In (b) each line carries a different share of the detector's own places (8–39% by rule). (c): live conversations; 0 is where the answer flips. One training run per point.*

**With own places skipped, every detector gets there, at a different price (panel a).** Watermark 1 rejects both other rules every time from a 15% share on. Watermark 3 rejects 73% at a 33% share, 94% at 50%, and 98.5% and 100% with twice and four times the steps. Watermark 2's line sits near 50% because it averages two rules. Watermark 3's rule, about two lone spaces per reply, it rejects 97–100% of the time from a 15% share on. Watermark 1's rule, about ten per reply, it rejects 2% of the time at a 33% share, 19% at 50%, 66% with twice the steps and 100% with four times. Density may be the reason, though Watermark 3 shows no such pattern.

**That is with this noise.** In a follow-up the training examples were replays with other watermarks' rules, and Watermark 2 then rejected Watermark 1's rule at the unchanged budget. Trained on the other two rules alone (with twice the steps) it rejected it 0% of the time; in the five other cases where a lone-space rule was left out, it was rejected 83–100% of the time.

**A replay that carries part of the watermark still often passes (panel b).** With the other rule in full, the detectors call 85%, 9% and 20% of the replays a replay at a 33% share (Watermarks 1, 2, 3), and 61%, 57% and 91% with four times the steps. By rule the range is wider: 0–91% at a 33% share and 30–100% with four times the steps. It is not steady from run to run: Watermark 1 does worse with more steps.

**By the score, the detectors do tell these replays from live conversations.** At a 33% share a live conversation gets the higher score in 100%, 95% and 99.7% of pairs, and with four times the steps in 99.9–100%. Before the retraining it was 63% and 36% for Watermarks 2 and 3. (Watermark 1 was already at 99.9%, probably because the other rules bring fewer lone spaces than its own.) For Watermark 3 at a 33% share, the median log-odds of "live" are +5.1 for a live conversation, +1.8 for a replay with the other rule in full and −1.2 with own places skipped. So the retrained detector scores a replay with part of its watermark below a live conversation, but often not far enough for its answer to change. A different cut-off might do better. We did not test one.

**A replay with the model's own rule passes.** Replays with the detector's own rule written by code are called live 99.8–100% of the time in every run of Watermarks 1 to 3, except Watermark 2 at a 50% share (97%). A detector cannot reject its own watermark, so whoever knows the rule can forge it.

**What it costs (panel c).** Telling live conversations from plain replays at 12 and 48 messages stays at 99.5–100% in every run but one (Watermark 2 at a 50% share, 98.8%), but that measure is at its ceiling. The margin shows more: the median log-odds of "live" for a live conversation fall from 9–11 to 2.5–5 at a 33% share and recover to 8–10 with four times the steps. Part of the fall may be the training mix, since at a 33% share there are two replay examples for every live one. It cannot be all of it, because the runs with more steps have the same mix. Very short conversations lose a few points: of 200 live conversations of 6 messages, Watermark 2 calls 86% live at a 50% share and 94% with a 33% share and twice the steps; every other run of Watermarks 1 to 3 is at 96.5–100%. Writing is mostly unchanged: Watermark 1 writes 97% of its places before and 97–98% after, Watermark 2 80% before and 80–82% after (76% in the run with four times the steps), Watermark 3 80% before and 85–88% after.

### Watermark 4: noise of the other kind made its near-misses worse

Trained the same way, on stray lone spaces and random word cuts, Watermark 4 rejects its split on off-list words 23–63% of the time, against 73% before. A separate set of runs added such near-misses to the training. There it rejected 82–100% of them from a 15% share on, but at a 50% share it called only 95% of live conversations live at 12 and 48 messages (normal detection 97.6%), and 91% at 6 messages.

### How far to trust this

- **One training run per setting.** Single runs differ by up to 27 points with no pattern (Watermark 4's near-misses: 46%, 39%, 63%, 36% by share), so "twice" against "four times" the steps rests on one run each. More steps also means more passes over the same 64 pairs of conversations. The intervals in the tables cover the test conversations only.
- **The tests avoid the hard middle.** Every stray-token test keeps off the detector's own places, and the in-full test is two fixed rules. Random lone spaces that land on some own places by chance, and a lone space before every word, were never tested. Training never mixed own places with strays either.
- **A detector cannot be strict.** In fresh replies the retrained models write 6–8% (Watermark 1), 19–21% (Watermark 2) and 16–20% (Watermark 3) of their odd tokens off their rule, and leave 2–24% of their places unwritten.
- **Short conversations are harder.** At 6 messages, with a 33% share and four times the steps, the own-places-skipped test is at 100%, 89% and 99.5%, and the in-full test at 47%, 45% and 85%.
- **What was not re-measured.** The live test conversations were written by the model of the main text; on 100 fresh 6-message conversations of its own, each retrained detector called 94–100 live (91–99 for Watermark 4 trained with near-misses). The serving stacks, the distance tests and the capability cost of the main text were not repeated on the retrained detectors.

Tables behind every number: [the figure and its values, by rule too](figures/blog/captions_s2.md), [every number by detector, run and test](results/appendix_b/numbers.json), [the experiment's own notes, with the follow-up](results/e22_spurious/NOTES.md).
