# validation/

Independent checks that the Tinker API really operates on the token ids we send and returns the
token ids the model sampled, plus a self-hosted ground truth (plain Hugging Face transformers on a
Modal GPU). Nothing here imports `splittok/`. Verdicts and numbers: `results/validation/SUMMARY.md`.

## Self-hosted path (`modal_hf.py`)

Plain `transformers` forward passes with `input_ids` passed directly: no tokenizer, chat template
or serving layer on the remote side. Weights are the public Apache-2.0 checkpoints
`Qwen/Qwen3.8-27B` and `Qwen/Qwen3.6-35B-A3B`, already downloaded into the Modal Volume
`split-tokens_individual_hf-cache_kill-2026-11-25` (no HF token needed: both repos are ungated).

```bash
modal deploy validation/modal_hf.py     # app split-tokens_individual_hf-ground-truth_kill-2026-11-25
modal app stop split-tokens_individual_hf-ground-truth_kill-2026-11-25   # when finished
```

The app is stopped when nobody is using it; `modal deploy` brings it back in under a minute. While
deployed it costs nothing when idle: GPU containers start on the first call (about 1 minute to
load from the Volume) and scale to zero after 5 idle minutes. One H200 per (model, adapter, dtype).

```python
import modal

HF = modal.Cls.from_name("split-tokens_individual_hf-ground-truth_kill-2026-11-25", "HF")
hf = HF(model="Qwen/Qwen3.8-27B")  # bf16, one H200
# float32 reference (weights are stored in bf16, so this is exact weights + float32 arithmetic):
# hf = HF(model="Qwen/Qwen3.8-27B", dtype="float32")                             # fits one H200
# hf = HF.with_options(gpu="H200:2")(model="Qwen/Qwen3.6-35B-A3B", dtype="float32")

# (a) batched next-token log-probabilities for fixed candidate ids (+ top-k)
recs = hf.next_token_logprobs.remote(prompts, candidates=[32, 33], topk=20)
recs[0]["next_cand_logprobs"], recs[0]["next_topk_ids"], recs[0]["next_topk_logprobs"]

# teacher-forced per-token logprobs of whole sequences (same layout as Tinker prompt_logprobs:
# entry 0 is None, entry i is log p(ids[i] | ids[:i]))
recs = hf.score.remote(seqs, token_logprobs=True, topk=20)

# (b) generation with a hand-written decode loop; returns the exact sampled ids
outs = hf.generate.remote(prompts, max_new_tokens=64, temperature=0.0, seed=0)
outs[0]["tokens"], outs[0]["logprobs"], outs[0]["topk"]  # stop id included if hit

# (c) last-token residual activations for probes: float32 array [n_prompts, n_layers, d_model]
acts = hf.activations.remote(prompts, layers=[16, 32, 48])  # 0 = embeddings, i = after block i

# (d) a LoRA trained on Tinker, exported and merged into the weights (see below)
lora = HF(model="Qwen/Qwen3.6-35B-A3B", adapter="/cache/adapters/validation-tokdep")
# exact LoRA logprobs: float32, so the merged update is not rounded to bf16
# lora = HF.with_options(gpu="H200:2")(model="Qwen/Qwen3.6-35B-A3B", dtype="float32",
#                                      adapter="/cache/adapters/validation-tokdep")
```

`prompts` / `seqs` are lists of token-id lists. Batches are length-bucketed and RIGHT-padded, so
padding cannot influence real positions of this causal model. `generate` takes temperature 0 as
argmax and otherwise samples from the full distribution (no top-k / top-p).

### Exporting a Tinker LoRA

Tinker LoRA weights can be downloaded. `training_client.save_weights_external(name)` writes
`adapter_config.json` + `adapter_model.safetensors` to `tinker://<run>/external_weights/<name>`,
and `tinker.RestClient().get_external_weights_urls(path)` returns signed URLs for them. For a
checkpoint saved with `save_state` (a `.../weights/<name>` path), `tinker checkpoint download
<path> -o DIR` performs the same export. `sampler_weights` paths cannot be downloaded, so always
call `save_state` (or `save_weights_external`) when training.

```bash
uv run validation/export_lora.py tinker://<run>/external_weights/<name> <adapter-name>
# -> Volume:/adapters/<adapter-name>  -> HF(model=<base>, adapter="/cache/adapters/<adapter-name>")
```

The export looks like a PEFT adapter but uses Tinker's own module names (split `in_proj_q/k/v`,
MoE experts `w1/w2/w3` as 3-D tensors, `unembed_tokens`). `PeftModel.from_pretrained` loads it
without any error and applies nothing (5/400 on the validation task, i.e. the base model). So
`HF` does not use PEFT: `_merge_tinker_lora` adds `alpha/r * B @ A` to the matching HF weights and
fails unless every tensor in the file was consumed. Checked on `validation-tokdep`: 431 modules
merged, same predicted token as Tinker's LoRA sampling client on 400/400 held-out prompts, in bf16
and in float32 (`cmp_hf_lora.py`, `results/validation/hf_lora_summary.json`).

### Things to know before trusting a number from either backend

* Tinker is bit-reproducible (same ids -> identical logprobs), so its repeat noise is 0. That is
  NOT the precision of the number. Two correct bf16 implementations of the same weights (Tinker vs
  HF, HF at batch size 1 vs 8, HF bf16 vs float32) disagree by a rounding-level amount that
  depends on the regime; see SUMMARY.md for the table. Use `dtype="float32"` as the reference.
* Logits are bf16: within one position they sit on a 1/16..1/8 grid, so exact top-1 ties are
  common (about 1.4% of greedy steps). Greedy decodes therefore diverge between implementations at
  ties and near-ties; compare ids only up to the first position whose top-2 margin is under ~0.5.
* Per-token logprobs of user-turn text are not meaningful for these chat models (ordinary words
  get -20..-30) and are numerically fragile. Score assistant-turn tokens.
* On Tinker, `seed` together with `num_samples > 1` returns n identical sequences.
* `modal.Cls.from_name(...).with_options(gpu="H200:2")` is needed for the 35B in float32 (144 GB).

## Tests (all write raw JSONL + a summary JSON to `results/validation/`)

| script | what it tests |
|---|---|
| `t0_smoke.py` | model list, call shapes |
| `t12_prompt_side.py`, `analyze_t12.py` | noise floor; are prompt ids canonicalized? (failure A) |
| `t3_output_side.py`, `analyze_t3.py` | are returned sampled ids / logprobs raw? (failure B) |
| `t4_hidden_extras.py`, `analyze_t4.py` | BOS, special tokens, prefix cache / order, truncation (C) |
| `t5_training.py`, `analyze_t5.py` | LoRA training + LoRA sampling honour ids (D); control run |
| `cmp_hf.py`, `cmp_hf2.py`, `analyze_hf.py`, `analyze_hf2.py` | Tinker vs self-hosted on identical ids |
| `t6_native_replay.py`, `analyze_t6.py` | natural native-vs-replay pairs on Tinker, HF bf16, HF float32 |
| `export_lora.py`, `cmp_hf_lora.py`, `analyze_lora.py` | Tinker LoRA -> self-hosted, checked against Tinker |

Run any of them with `cd validation && uv run <script>.py [model]`. `prompts.py` builds the
canonical / split / character-level renderings; `tk.py` is the thin Tinker wrapper.
