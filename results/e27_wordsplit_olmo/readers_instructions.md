# Instructions for a blinded reader (E27 damage check)

You are judging short pieces of English text for damage. You do not know where the texts come
from and must not try to guess. Do not use any code, word list or script to make the judgements:
read every item yourself. (A script only to print items in smaller chunks, or to check that your
output file is valid JSON with the right ids, is fine.)

Each batch file is a JSON list of 40 items `{id, given, A, B}`. `given` is the start of a
passage. `A` and `B` are two different continuations of it, each cut off after the same number of
characters. The given text may stop in the middle of a word, and then each continuation starts
with the rest of that word: read `given` + continuation together before judging the first word.
Both continuations stop abruptly at the end: that is by design and is not damage.

For each item decide:

- `A_broken`, `B_broken` (true / false). A continuation is BROKEN if the text itself is damaged
  as writing: a misspelled or garbled word that a careful writer would not produce ("operateed",
  "invaldated", "winned", "theing"), a non-word, letters dropped, doubled or scrambled inside a
  word, words run together or split apart by stray spaces or symbols, stray characters or symbols
  that do not belong, or text that falls into a loop or into nonsense strings. One clear instance
  is enough.
  NOT broken: factual mistakes, dull, vague or off-topic content, awkward but grammatical style,
  an abrupt stop at the very end, real but rare words, names, foreign words, technical terms,
  numbers, dates, hyphenated compounds, possessives, British or American spelling variants,
  ordinary wiki-style punctuation, or a first word that is only the tail of the word the given
  text stopped in.
- `worse`: "A", "B" or "same": which continuation is the worse piece of writing overall (more
  damaged, less coherent, less like a competent continuation of the given text). Use "same" when
  you cannot honestly prefer one.

Write, for each batch file `batch_NNN.json`, a file `out_NNN.json` in the same folder: a JSON
list of exactly 40 objects `{"id": ..., "A_broken": true|false, "B_broken": true|false,
"worse": "A"|"B"|"same"}`, the same ids in the same order. Nothing else in the file.

Rules: judge every item on its own; do not skim; do not let the first few items set a habit
(some batches have many broken texts, some almost none). Do not read any file other than your
batch files and this note. Do not edit any other file. If you create a helper file, put it in a
new folder named after your first batch under
/private/tmp/claude-501/-Users-kaushikreddy-Projects-split-tokens/ec30c66c-547c-4c78-8a14-3187ea34e377/scratchpad/
and never name it after a standard-library module. Reply with one line: the files you wrote and,
per file, how many of the 80 continuations you marked broken.
