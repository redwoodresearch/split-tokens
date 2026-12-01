# E20: four token watermarks, every training figure (spec, 1 Dec 2026)

Owner's request: the write-up's trained-watermark results rest on one design (detached space). Train
three more interesting watermarks and rebuild EVERY training-related figure with all four, the
watermark being the colour / independent variable. Speed matters: target 2-3 h wall-clock for the
whole experiment. Parallelise everything; start each downstream job the moment its input exists.

**If anything will add more than ~20 minutes to your part (throttling, a rule that will not train, a
design problem, a blocked dependency), SendMessage to "main" IMMEDIATELY with what and how long. Do
not wait for your final report. Also message "main" at each milestone below.**

Read first: notes/PROJECT_BRIEF.md (vocabulary, SECRETS RULE, git rules). Reader-facing term is
"token watermark" (never "mark" or "canary" in figures/captions). Model: Qwen/Qwen3.6-35B-A3B only.

## The four watermarks (scheme names)

| scheme | rule | status |
|---|---|---|
| `space` | the leading space of the first eligible word of each reply is its own token | done (E3/E19); reuse its data, train nothing |
| `subjverb` | in every sentence of the reply, the head word of the subject (spaCy nsubj/nsubjpass of the root) and the root verb are each re-split | new |
| `third` | the third word of every sentence of the reply is re-split | new |
| `tsplit` | every letter t/T inside a word of the reply is its own token (` letter` -> ` le`,`t`,`t`,`er`; ` the` -> ` `,`t`,`he`); the fragments between are canonical | new |

"Re-split" for `subjverb`/`third`: write the word (with its leading space) as the most balanced
two-piece split in which both pieces are single vocabulary tokens and the result differs from the
canonical tokenization; if the word has no such split it is not a site. spaCy `en_core_web_sm`
(add with uv; small, CPU, single process: the laptop must stay usable) gives sentences, words and
the parse. Non-English / code / list fragments: whatever spaCy gives; report site coverage.
Every training target must decode to exactly the text the base model wrote (assert it).

The model is trained (LoRA, same recipe as E19: `experiments/e19_train.py`, weighted loss 0.1 on
ordinary reply tokens, 2 on the tokens of watermark sites, 5 on the live/replay answer) to WRITE the
watermark in every reply and to answer "live" when the watermarks in context are intact and "replay"
on the strict replay (`encode(decode(ids))`) of the same conversation. Same base conversations,
question wording, read-out (next-token log-prob of the two answers, no sampling) as E19.

Sizes 10, 30, 100, 300, 1000, 3000 training conversations x seeds 0, 1, 2 = 18 adapters per new
scheme, 54 in all. Checkpoint labels `e20_{scheme}_n{size}_s{seed}`, registered in checkpoints.json
exactly as e19_train.py does (use its lock), Tinker names
`split-tokens_individual_sub-e20_{scheme}-n{size}-s{seed}_kill-2026-12-31`.

## Who does what (each agent owns its files; do not edit another agent's)

| agent | owns | job |
|---|---|---|
| wm-build | `splittok/wm.py`, `experiments/e20_lib.py`, `e20_data.py`, `e20_train.py`, `data/e20_*` | rules (encode a reply under a scheme, list sites, check a sampled reply: site-level and reply-level compliance), unit checks, training sets, launch all 54 trainings in parallel, write-side compliance check of each adapter |
| wm-eval | `experiments/e20_run.py`, `e20_stats.py`, `e20_report.py`, `results/e20_watermarks/scaling/` | per adapter as soon as it is registered: 200 conversations of 48 exchanges at T=1.0, read at 3/6/12/24/48; temperature sweep (0, 0.3, 0.7, 1.0, 1.3; 24 exchanges; the seed-0 adapters of 100/300/1000) |
| wm-limits | `experiments/e20_limits.py`, `results/e20_watermarks/limits/` | for the n1000 seed-0 adapter of each new scheme: distance (every reply / first only / none watermarked, 4 distances as fig11), forgery (text only, one random split, base model writing, the rule applied by code, the trained weights), identical-ids control, canonical re-tokenization of the context (fig12 panel a) |
| wm-deploy | `experiments/e20_deploy*.py`, `results/e20_watermarks/deploy/` | E16 again for the n1000 seed-0 adapter of each new scheme: export, merge (explicit LoRA merge; the PEFT loader silently no-ops), serve behind the twelve stacks on Modal, same rollouts and measures as fig13 |
| wm-bpb | `experiments/e20_bpb*.py`, `results/e20_watermarks/bpb/` | E17 again: bits per byte on the held-out prose and code for each new scheme at the matched (uniform-loss, like-for-like) recipe, 3 seeds, with compliance verified, vs the matched control |
| wm-figs | `experiments/figs/blog_fig{01,02,09,11,12,13,14}.py`, `experiments/e19_figures.py` (figE2), `figures/blog/captions_*.md` sections of those figures | four-watermark versions of every training figure; write and test now on `space` data with placeholders, re-run when data lands |

Interfaces (wm-build publishes; everyone else imports, never re-implements):
- `splittok/wm.py`: `SCHEMES = ("space","subjverb","third","tsplit")`, `encode(model, text_or_ids, scheme) -> ids`,
  `sites(model, ids_or_text, scheme) -> list`, `check(model, ids, scheme) -> {"n_sites", "n_ok", "any", "all"}`,
  `LABEL = {scheme: reader-facing name}`.
- `experiments/e20_lib.py`: `arm(scheme, n, seed) -> label`, `ARMS`, `sampler(label)` (from checkpoints.json), paths.
- Marker files (commit them): `results/e20_watermarks/READY_rules` when `splittok/wm.py` + `e20_lib.py`
  are pushed and unit-checked; `results/e20_watermarks/READY_train_{scheme}` when all 18 adapters of a
  scheme are registered and compliance-checked (`results/e20_watermarks/comply.json` holds the numbers).
  Downstream agents wait with a shell loop on `git fetch` + the file, and meanwhile prepare their code.

## Common rules

- Secrets only via `dotenv_values("/Users/kaushikreddy/Projects/safety-bench/.env")` inside Python;
  never print, log, cat or commit secret values. No model inference on this laptop; Tinker and Modal only.
- Tinker: never a fixed seed with num_samples > 1; a resumed run with a fresh optimizer can erase an
  adapter; steps take 6-20 s whatever the batch. Use concurrency in the hundreds for sampling.
- Modal: private endpoints only (no public ingress), resources named
  `split-tokens_individual_sub-e20_{label}_kill-2026-12-31`, stop every app when done.
- Save everything: every sampled reply with ids, log-probs of the read-out, compliance checks,
  training sets, logs (live logs stay untracked until the run ends), usage in tokens.
- Audit before trusting: read 20 sampled replies of each new adapter (decoded pieces) and confirm the
  watermark is what the rule says; report visible glitches (double spaces, stray characters).
- A rule that trains badly is a RESULT, reported with the same care; do not silently drop it. But tell
  "main" at once so the lead can decide whether to retry with a different recipe.
- uv, ruff on changed files, explicit `git add` paths, never `git add -A`, never `git pull --rebase`
  / autostash; commit messages end with `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`;
  `git fetch`, `git merge --no-edit origin/main` if it moved, push. Do not edit WRITEUP.md or
  `experiments/figs/build_writeup.py` (the lead owns them); do not edit `splittok/blogstyle.py`.
- Final report to the lead: plain language, numbers in a table, what failed, token usage.
