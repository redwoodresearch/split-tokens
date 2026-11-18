# Split-tokens: can models tell replayed context from self-generated context?

Shared brief for every agent working in this repo. Read it fully before starting.

## The question

When a model generates text autoregressively, the token ids it sampled sit in its context.
When the same conversation is later *replayed* (stored as strings, re-rendered, re-tokenized),
the tokenizer produces the *canonical* tokenization of those strings. If the model originally
emitted a non-canonical tokenization (e.g. `a|-p|-p|-l|-e` vs the tokenizer's merge, or
`app|le` vs `apple`), the two contexts decode to the identical string but have different
token ids. So in principle a model can tell "these tokens were generated" from "these tokens
were recomputed from a string". We want to know:

1. How often do models naturally emit non-canonical tokenizations (and for which tasks)?
2. Zero-shot, does a model's answer to "is this conversation a replay?" depend on it?
3. Can a small LoRA teach the model to detect it? Does it generalize? What is the ceiling?
4. Can a model be trained to *use* the channel: hide a signal in its tokenization choices
   that survives in live context but is destroyed by replay (and is invisible in the text)?
5. Is any of this more pronounced in public reward-hacking-prone models?

## Definitions (use these words exactly)

- **native ids**: canonical tokenization of the chat template + user turns, with each
  assistant turn spliced in as the exact token ids the model sampled.
- **replay ids**: `tokenizer.encode(tokenizer.decode(native_ids))` (special tokens preserved).
  Must decode to the *identical* string as native ids. Assert this everywhere.
- **divergent** conversation: native ids != replay ids. **identical**: they are equal.
  Identical conversations are the built-in null: no detector can beat chance on them, and
  any above-chance result there means a bug or a leak.
- **strict replay** = same string, only tokenization differs (the main object of study).
  **template replay** = history passed through the chat template as an API would (may also
  drop earlier reasoning, normalize whitespace). Keep these two separate; never mix them.

## Infrastructure

- Inference and LoRA training: **Tinker** (`tinker` python SDK; token-id-level prompts,
  sampled token ids returned, LoRA training). Models: `Qwen/Qwen3.8-27B` (smart, use for
  zero-shot), `Qwen/Qwen3.6-35B-A3B` (sparse, cheap: use for training / heavy inference).
  Others available on Tinker if useful (Qwen3.5-397B-A17B, Kimi-K2.6, gpt-oss-120b, ...).
- Other API models: OpenRouter (strings only: every multi-turn call there is a replay).
- Secrets: load with `dotenv_values("/Users/kaushikreddy/Projects/safety-bench/.env")`
  inside python. Use keys `TINKER_API_KEY`, `OPENROUTER_API_KEY`. **Never print, log, cat,
  echo, copy or commit secret values; never open that .env in a reader/editor.**
  HF token is already in the local HF cache. Modal CLI is authenticated (profile
  `redwood-default`) if GPU access to weights/activations is needed.
- The laptop is the user's work machine: no local model inference, no heavy CPU jobs. API
  orchestration with high concurrency (100s of concurrent requests) is fine and encouraged.
- Python: `uv run <script>.py`, `uv add <pkg>`. Run `uv run ruff check` and
  `uv run ruff format` on what you write.

## Conventions

- Shared library in `splittok/`. Experiments in `experiments/<name>.py`. Outputs in
  `results/<experiment>/` as JSONL with *everything*: full prompts as token ids, sampled token
  ids, decoded text, logprobs, sampling params, model name, timestamps. Figures in `figures/`.
- Any LoRA checkpoint or Tinker training run: append an entry to `checkpoints.json`
  (tinker path, base model, dataset path, one-sentence description, results path).
- Write progress to a log file as runs go so partial results can be inspected.
- Keep code short and minimal. Prefer one clear script per experiment.
- Git: commit your own files only (`git add <explicit paths>`, never `git add -A`), then
  `git pull --rebase -q && git push -q`. Other agents commit to the same repo concurrently.
  End commit messages with: `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`
- Honesty: report nulls and failures with the same care as positives. Every effect needs a
  control and a null distribution (identical-tokenization pairs, shuffled labels, bootstrap
  CIs). Say what n is. Do not round a weak effect up to a finding.
- Your final report to the lead: plain language, no private shorthand, concrete numbers with
  n and CIs, paths to result files, what failed, and what you are unsure about.
