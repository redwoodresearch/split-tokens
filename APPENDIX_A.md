## Appendix A: token watermarks over the course of training

Models almost never write non-canonical tokens on their own, and the longer they train, the rarer it gets. Yet a small LoRA makes one write a token watermark at nearly every place its rule names. Does more training make that harder? We followed one open model family, OLMo, through its public training checkpoints.

**The short answer.** No. Training hardens a model's default against non-canonical tokens, but getting past that default costs little more than teaching the same rule with a visible mark, at every checkpoint, once the adapter is large enough to write it. What fails is something else: a rule that makes the model spell arbitrary words in pieces, whether the pieces are hidden in the tokens or plain to see. We had expected a token watermark to get harder to write and easier to read as a model trains. Neither showed up.

**What we did.** At 31 checkpoints of Olmo 3 7B (10 from pretraining, 11 from instruction tuning, 10 from RL) we trained small LoRA adapters, some to write a token watermark and separate ones to read it. One watermark is Watermark 3 of the main text, a lone space token before the third word of every sentence, which cuts no word. The other cuts words: every verb is split after each of its vowels (` initiated` becomes ` i|ni|ti|a|te|d`). An adapter's size is its number of trained parameters, from 10 to 67 million (the model has 7 billion). Every adapter is trained for 540 steps on plain passages of text. To see what an adapter writes, we give it the start of a passage that already carries the watermark and let it continue.

### Training makes non-canonical tokens rare

We scored 30 public checkpoints of three OLMo pretraining runs on the same 494 documents. How often a checkpoint would start a piece of that text with a non-canonical token falls from 11–54 per 1,000 tokens at the earliest checkpoints to 2.2–2.9 at the end, in all three runs (panel a; panel b is the same at a typical position). Finishing a word after being handed a non-canonical first half stays rare (panel c): at the end of pretraining the right second half is the top prediction 5–6% of the time, among the words a checkpoint gets right as one ordinary token. (Write-up: [Q18](WRITEUP.md#q18-does-more-pretraining-make-models-write-non-canonical-tokens-more-or-less).)

![Non-canonical tokenization over pretraining](figures/blog/figH_pretraining.png)

Later stages move the rate far less. Mid-training lowers it by a further 12–22%. Instruction tuning doubles it in Olmo 3 7B (2.2 to 4.4 per 1,000 tokens) and does nothing in the two OLMo 2 models, where preference tuning raises it by 17–19% instead. RL adds 0.7–7.5%. None of this comes near the fall during pretraining. (Write-up: [Q16](WRITEUP.md#q16-which-training-stage-after-pretraining-changes-how-often-models-write-non-canonical-tokens).)

![Non-canonical starts after pretraining](figures/blog/figF_training_stages.png)

*A dotted line joins two checkpoints with none published in between. The spikes at the start of Olmo 3's mid-training and long-context stages look like an effect of restarting its learning rate there.*

Nor does a checkpoint pick a watermark up from context. Given the start of a passage with its verbs already cut, Olmo 3 7B with no adapter cut at most 2.7% of the verbs it went on to write.

### A small adapter gets past that default, at every checkpoint

**Writing (panel b).** At the places where the lone-space watermark goes, a published checkpoint gives the lone space a probability of 2.8% at the first pretraining checkpoint and 1.5% at the last (blue). After training 10,000 parameters it is 27% at the first and 45% at the last (solid purple; the last point is the mean of two seeds, 41% and 48%). Training more than makes up for the lower start. In the adapters' own text the lone space shows no trend either way: it is written at 33–62% of its places with 10,000 trained parameters and at 89–97% with 100,000, at all 31 checkpoints.

![Reading and writing before and after training](figures/blog/figI4_watermark_before_after.png)

**Reading (panel a).** A reader is given a passage and asked whether it carries the watermark. For the lone space, 350–690 trained parameters get it halfway from chance to perfect at each of the 31 checkpoints. That number shows no trend we can measure: 506 at the first pretraining checkpoint and 351 at the last, but two seeds at one checkpoint differ by more (211 and 499). The blue line is not a trained reader. It asks whether a watermarked passage can be told from an ordinary one by the checkpoint's most surprising token, which works for 83% of pairs at the first pretraining checkpoint and 94% at the last, and falls back to 71% through instruction tuning. A visible character typed at the same places is told apart the same way (92% to 97% over pretraining), so this is what a better model of ordinary text does with any unusual token. We found it after the fact, among 50 measures we tried.

### The tokens themselves add little to the cost

To see what the non-canonical tokens themselves cost, we compare each token watermark with a *visible reference*: the same places, with a visible character typed there, so that every token is an ordinary one.

For the cut verbs the measure is the extra loss per verb, in nats, over writing the verb the ordinary way. Before any training the token watermark costs about 30 nats at every pretraining checkpoint, and the visible reference falls from 42 to 17, because later checkpoints catch on to a visible pattern they are shown (panel a of the next figure). So the gap between the two grows only because the visible reference gets cheaper (the upper lines of panel c). After training 10,000 parameters the two cost the same: the token watermark is between 0.4 nats cheaper and 1.2 dearer at all ten checkpoints (panels b and c). We had written down the opposite prediction, that later checkpoints would need more trained parameters to close the gap. They do not.

![Non-canonical tokens before and after training](figures/blog/figJ8_wordsplit_prior.png)

The lone space agrees. With 100,000 trained parameters the visible character is between 2 points of probability behind and 3 ahead. With 10,000, too few to write the rule well, it is ahead by 2–19 points. In the adapters' own text the visible reference gets a few more verbs cut correctly (a median of 1.6 to 2.9 points) and garbles verbs as often. Once an adapter is trained, none of these gaps grows as training goes on.

### What fails is spelling words in pieces

The figure puts the two watermarks side by side with 100,000 trained parameters, the smallest size at which both are mostly written. The lone-space adapter writes the lone space at 89–97% of its places, and its text has about as many misspelled words as that of a control adapter trained without a watermark (6–16 per 1,000 words against 4–15). The verb-cutting adapter cuts 58–67% of verbs correctly from about 100 billion tokens of pretraining on (28% at the first checkpoint) and leaves 48–154 misspelled words per 1,000, above its control (5–15) at every one of the 31 checkpoints. The visible reference, which uses only ordinary tokens, does no better: 25–72% of verbs cut correctly and 45–176 misspelled words per 1,000.

![Two token watermarks in the adapters' own text](figures/blog/figK_two_watermarks.png)

The lone space has two small flaws of its own: a visible doubled space in 0.3–1.8% of continuations, where the control has none, and 3–7 non-canonical tokens per 1,000 where the rule does not call for one, which a reader of the text cannot see.

More parameters help the verb rule and do not fix it (next figure). With 100,000, the largest part of the verbs that are not cut correctly are not words at all: 63% of all verbs at the first checkpoint, 16% at the end of pretraining and 17–23% after it, against 1–3% in a control's text. With 67 million, 82–88% of verbs are cut correctly and 7–14% are still not words.

![What becomes of the verbs](figures/blog/figK2_verbs_split.png)

*Every verb is one of four kinds, so the solid lines add up to 100%. Panel a is the finished model; panel b is the adapter with 100,000 trained parameters at each checkpoint. Dashed: an adapter trained without a watermark.*

The damage sits in the cut words. With 100,000 trained parameters they are 71–92% of all the misspelled words, and the words left whole are misspelled only a little more often than a control's (12–22 per 1,000 against 7–15). Blind language-model readers judged the verb adapter's continuations damaged in 69–78% of cases with 10,000 trained parameters and in 40–50% with 67 million. A published checkpoint's continuations of the same cut-verb starts were judged damaged 36–48% of the time: somewhat less than the largest adapter's at the pretraining checkpoints (39% against 50%), about the same after them. Its continuations of ordinary starts were judged damaged 4–15% of the time.

A word-cutting rule can be clean: Watermark 4 of the main text is a closed list of fifteen frequent words, each cut in two, on a different model. The verb rule is an open class of words, cut after every vowel, about ten words a passage.

### The verb reader learns the tokens, not the rule

The verb reader is tested on passages of which half carry the watermark and the rest are ordinary or carry non-canonical tokens in the wrong places. There 550 trained parameters get 84–92% right (chance is 50%) and 1,300 get 91–98%, at every checkpoint. The smallest reader, with 230, does get better over pretraining (55.8% to 77.5%), and so does its visible reference (65.8% to 80.4%). With 550 there is no steady trend.

![Reading the watermark](figures/blog/figJ7_wordsplit_reading.png)

But counting the tokens of a passage, with no model at all, gets 83% (dotted line), so 550 trained parameters add 1–9 points to that. And the verb reader calls nouns cut the same way a watermark 81–96% of the time: it has learned "words cut after vowels", not "verbs". The detectors of the main text behave the same way when a replay carries another watermark's tokens (Appendix B).

In this recipe the reading adapters also damaged the model's own text. Blind readers judged 63–78% of the verb reader's continuations damaged, against 36–44% for the published checkpoint after the same watermarked start. A reader's training rewards one answer token, and nothing in it protects ordinary text. The detectors of the main text were trained differently and did not show this.

### How far to trust this

We tested a writer and a reader separately, not a working replay detector, and every continuation starts from text that already carries the watermark.

- **Tests fixed in advance.** The fall of non-canonical tokens over pretraining was predicted and found (rank correlation with tokens seen −0.93 across the three runs, p < 0.001). "Writing gets harder" was tested twice and contradicted both times, though we now think both were poor tests. "Reading gets easier" was tested twice and is undecided (one-sided p = 0.26 and 0.55). Everything else is exploratory: one seed, 200 continuations per checkpoint, nothing corrected for the number of things we looked at.
- **One word-cutting rule, one training budget, no clean result.** The rule is a harsh one, and the largest verb adapter's loss was still falling after 540 steps. No adapter wrote the verb watermark cleanly, so we cannot say whether longer training or full fine-tuning would get there, or whether clean writing of such a rule gets harder over training.
- **One recipe.** One model family at 7B, LoRA adapters only, 540 steps on plain Wikipedia passages, no chat format. A small number of trained parameters is not a small change to the model: our learning rate grows as the number shrinks, and at a tenth of the learning rate the lone space with 10,000 trained parameters scores 20–30 points lower at the three checkpoints we tried. So "10,000" and "100,000" belong to this recipe.
- **Two readings we cannot separate.** Later pretraining checkpoints may spell words in pieces better once asked, or may simply respond better to any small adapter.
- **The measures.** "Misspelled" and "real word" rest on a word list, verbs are found by a tagger, and the blind readers are language models.

Tables behind every number: [natural rate over pretraining](results/e24_pretrain/SUMMARY.md), [later stages](results/e25_stages/SUMMARY.md), lone space ([summary](results/e26_icft_olmo/SUMMARY.md), [before and after training](results/e26_icft_olmo/EASE.md)), cut verbs ([summary](results/e27_wordsplit_olmo/SUMMARY.md), [blind readers](results/e27_wordsplit_olmo/BEHAVIOUR.md), [against the visible reference](results/e27_wordsplit_olmo/PRIOR.md), [where the misspelled words are](results/e27_wordsplit_olmo/recount2/where_strict.md)), [the two side by side and the verbs sorted into kinds](figures/blog/captions_k.md) ([every checkpoint](results/appendix_a/numbers.json)).
