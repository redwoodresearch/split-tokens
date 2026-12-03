# Blog figures, group J (E27): what the adapters do, not their loss

Written by `experiments/e27_behave.py` (`--captions` rewrites this file only). Figures `figJ6_wordsplit_behaviour` and `figJ7_wordsplit_reading`.

---

## figJ6_wordsplit_behaviour

**Caption.** Top: share of real verbs (dictionary words) that the writing adapter writes the watermark's way in its own continuations (higher = the watermark is written more reliably), at every checkpoint, for three numbers of trained parameters. Bottom: misspelled words per 1,000 words of the same continuations (lower = cleaner text); grey dashed line with open circles: the control adapter with 10,000 trained parameters, which writes ordinary text. No adapter writes the watermark cleanly: at every checkpoint and every number of trained parameters the text has about twice the control's misspellings or more, so a high share in the top row does not mean undamaged text. Columns: the three stages of training. One seed, 200 continuations of 100 tokens per point.

**Values.** Every plotted value, with the other numbers of trained parameters, the visible reference and the trend tests: `results/e27_wordsplit_olmo/BEHAVIOUR.md` and `behaviour.json` (`write`, `reference`).

---

## figJ7_wordsplit_reading

**Caption.** Share of test passages that the reading adapter judges correctly (watermarked and unwatermarked passages weighted equally; dashed line: chance, 50), at every checkpoint, for three numbers of trained parameters. The adapter reads a passage and answers whether it carries the token watermark. The test mix is half watermarked passages; the other half is, in equal parts, the same passages in ordinary tokens, with a few words cut at random letters, and with as many words cut at random letters as a watermark has. Dotted grey line: what counting the tokens of a passage alone reaches on this mix. Columns: the three stages of training. One seed.

**Values.** `results/e27_wordsplit_olmo/BEHAVIOUR.md` ("Reading: test passages judged correctly") and `behaviour.json` (`read`).
