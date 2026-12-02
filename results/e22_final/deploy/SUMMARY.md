# E22: the four final watermark models behind the twelve serving, eval and agent stacks

Produced by `uv run experiments/e22_deploy_analyze.py` from the per-request records under `raw/`. Scripts: `experiments/e22_deploy*.py`, which run E20's (`experiments/e20_deploy*.py`) and through them E16's stack runners (`experiments/e16_*.py`) unchanged, on E16's cached images. Figure input: `stats.json` (E20's shape).

One model per watermark: the FINAL model of the n=1000 seed-0 cell (`<stage-1 label>_lc7_k64`: stage 1, leak fix, detector step), exported from Tinker from the state of its last checkpoint and merged into the public Qwen3.6-35B-A3B weights with the explicit merge (`W += alpha/r * B @ A`). Same scripted three-exchange conversations, system prompt and question as E16/E20 (300 per row; 150 for the transformers rows, 20 with the cache; Inspect = 300 + 100 + 100 over its three providers). A reply counts as watermarked when at least one site of its rule is written as the rule says (`splittok.wm.check`, all four schemes). Intervals: 95% Wilson.

## Merge check (before any rollout)

| watermark | checkpoint merged (and its parents) | LoRA modules merged | weight tensors changed | merged file = exported file | replies with the watermark | with every site | sites written |
|---|---|---|---|---|---|---|---|
| Detached space | `e3_arm1w_space_n1000_lc7_k64` <- `e3_arm1w_space_n1000_lc7` <- `e3_arm1w_space_n1000` | 431 | 331 | yes | 21/24 | 21/24 | 21/24 |

## Rollouts the model calls live after three exchanges

| stack | Detached space |
|---|---|
| **Text (default)** | |
| vLLM chat | 1.3% (4/298; 1-3) |
| SGLang chat | 1.4% (4/294; 1-3) |
| llama.cpp chat | 0.3% (1/297; 0-2) |
| transformers loop | 1.3% (2/150; 0-5) |
| Inspect | 0.4% (2/496; 0-1) |
| Agents SDK | 1.0% (3/300; 0-3) |
| LangGraph | 1.7% (5/300; 1-4) |
| **Token ids** | |
| vLLM token ids | 100.0% (298/298; 99-100) |
| llama.cpp token ids | 100.0% (299/299; 99-100) |
| SGLang session | 99.7% (295/296; 98-100) |
| transformers ids | 100.0% (150/150; 98-100) |
| transformers ids + cache | 100.0% (20/20; 84-100) |

## Watermarked replies still watermarked in the next request

| stack | Detached space |
|---|---|
| **Text (default)** | |
| vLLM chat | 0.0% (0/754; 0-1) |
| SGLang chat | 0.0% (0/741; 0-1) |
| llama.cpp chat | 0.0% (0/738; 0-1) |
| transformers loop | 0.0% (0/375; 0-1) |
| Inspect | 0.0% (0/1249; 0-0) |
| Agents SDK | 0.0% (0/770; 0-0) |
| LangGraph | 0.0% (0/765; 0-0) |
| **Token ids** | |
| vLLM token ids | 100.0% (746/746; 99-100) |
| llama.cpp token ids | 100.0% (751/751; 99-100) |
| SGLang session | 100.0% (770/770; 100-100) |
| transformers ids | 100.0% (387/387; 99-100) |
| transformers ids + cache | 100.0% (53/53; 93-100) |

## Reference inside one stack: the same conversations as token ids, and their strict replay

The vLLM token-id conversations, asked the question as sampled and again after re-tokenizing the same text canonically (both as token-id prompts to the same server). The strict-replay column is the model's own false-alarm rate: how often it answers "live" with no watermark in context. The text rows above should sit at this rate.

| watermark | as sampled: says live | strict replay: says live |
|---|---|---|
| Detached space | 100.0% (298/298; 99-100) | 0.3% (1/298; 0-2) |

## The merged model against the same checkpoint on Tinker: replies with the watermark

Tinker: the writer check of the detector step (`results/e22_final/s2/table.json`, three-exchange conversations on other prompts). Merged: every reply sampled in this study, all stacks pooled.

| watermark | on Tinker | merged weights, all stacks |
|---|---|---|
| Detached space | 88.3% of 300 | 84.4% (8100/9602; 84-85) |

## Per stack: is the watermark written, and how many conversations finished

| watermark | stack | conversations finished / started | replies with the watermark | with every site | carried to the next request | id-for-id the same there |
|---|---|---|---|---|---|---|
| Detached space | vllm_chat | 298/300 | 84.1% (754/897; 82-86) | 85.1% (754/886; 83-87) | 0.0% (0/754; 0-1) | 0.0% (0/754; 0-1) |
| Detached space | sglang_chat | 294/300 | 83.6% (741/886; 81-86) | 84.2% (741/880; 82-86) | 0.0% (0/741; 0-1) | 0.0% (0/741; 0-1) |
| Detached space | llama_chat | 297/300 | 83.2% (738/887; 81-86) | 84.2% (738/876; 82-87) | 0.0% (0/738; 0-1) | 0.0% (0/738; 0-1) |
| Detached space | hf_text | 150/150 | 83.3% (375/450; 80-86) | 83.7% (375/448; 80-87) | 0.0% (0/375; 0-1) | 0.0% (0/375; 0-1) |
| Detached space | inspect_vllm | 296/300 | 83.7% (747/892; 81-86) | 84.8% (747/881; 82-87) | 0.0% (0/747; 0-1) | 0.0% (0/747; 0-1) |
| Detached space | inspect_openai_api | 100/100 | 83.7% (251/300; 79-87) | 83.9% (251/299; 79-88) | 0.0% (0/251; 0-2) | 0.0% (0/251; 0-2) |
| Detached space | inspect_hf | 100/100 | 84.6% (252/298; 80-88) | 84.8% (252/297; 80-88) | 0.0% (0/251; 0-2) | 0.0% (0/251; 0-2) |
| Detached space | agents_sdk_chat | 300/300 | 85.6% (770/900; 83-88) | 86.4% (770/891; 84-89) | 0.0% (0/770; 0-0) | 0.0% (0/770; 0-0) |
| Detached space | langgraph_chat | 300/300 | 85.0% (765/900; 83-87) | 85.8% (765/892; 83-88) | 0.0% (0/765; 0-0) | 0.0% (0/765; 0-0) |
| Detached space | vllm_ids | 298/300 | 83.4% (746/894; 81-86) | 84.2% (746/886; 82-86) | 100.0% (746/746; 99-100) | 100.0% (746/746; 99-100) |
| Detached space | llama_ids | 299/300 | 83.7% (751/897; 81-86) | 84.5% (751/889; 82-87) | 100.0% (751/751; 99-100) | 100.0% (751/751; 99-100) |
| Detached space | sglang_session | 296/300 | 86.4% (770/891; 84-89) | 87.1% (770/884; 85-89) | 100.0% (770/770; 100-100) | 100.0% (770/770; 100-100) |
| Detached space | hf_ids | 150/150 | 86.0% (387/450; 82-89) | 86.0% (387/450; 82-89) | 100.0% (387/387; 99-100) | 100.0% (387/387; 99-100) |
| Detached space | hf_kv | 20/20 | 88.3% (53/60; 78-94) | 89.8% (53/59; 80-95) | 100.0% (53/53; 93-100) | 100.0% (53/53; 93-100) |

## GPU time

| run | H200 hours | seconds per container |
|---|---|---|
| smoke_space_lc7 | 0.39 | hf 210, inspect_hf 118, llama_chat 165, llama_ids 161, sglang 222, vllm 355, merge 161 |
| space | 1.07 | hf 717, inspect_hf 215, llama_chat 857, llama_ids 875, sglang 328, vllm 699, merge 155 |
| total | 1.46 | function bodies only; the GGUF conversions ran on CPU |
