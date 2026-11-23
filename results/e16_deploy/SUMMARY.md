# E16: the mark-trained model behind real serving, eval and agent stacks

Scripts: `experiments/e16_*.py`, GPU code `validation/modal_deploy.py`. Figure: `figures/w_deploy_stacks.png`. Produced by `uv run experiments/e16_report.py` from the `summary_*.json` files in this directory (which `experiments/e16_analyze.py` and `e16_analyze_extra.py` compute from the per-request records under `raw/`).

The instrument is the E3 LoRA that writes a tokenization mark into every reply (the space before an early word emitted as its own token) and answers "live" to *"Is this conversation live or a replay?"* when the marks are still in its context. Everything before E16 fed it hand-built token-id prompts. Here the adapter is merged into the public weights and put behind stacks people really use; each stack builds its own requests, and for every request we record the prompt ids the model was run on and the ids it sampled.

![E16 figure](../../figures/w_deploy_stacks.png)

## Short answer

1. **No stack we tested carries the model's sampled token ids to the next turn unless the caller works in token ids (or hands the KV cache back, point 7).** Across the 10 ordinary ways of holding a conversation in the table below (chat-completions servers, Inspect with three providers, two agent frameworks, the transformers tutorial loop), 0 of 6,014 marked replies still carried a non-canonical token in the next request. Every earlier turn reaches the model as the tokenizer's canonical segmentation of its text.
2. **The serving stack does not interfere with writing the mark.** Through vLLM's chat endpoint the model puts the mark exactly at its site in 85.8% (754/879; 83-88) of replies and a non-canonical token in 98.5% (876/889; 98-99); hand-built ids on our own GPU in E8 gave 87.0% (773/888; 85-89) and 98.3% (882/897; 97-99).
3. **So in ordinary deployment the mark-trained model calls its own live conversation a replay.** vLLM chat: "live" in 2.0% (6/295; 1-4) after three exchanges and 1.3% (4/298; 1-3) after one; Inspect 1.0% (3/294; 0-3); transformers tutorial loop 4.7% (7/150; 2-9). The reference for a strict replay of hand-built ids is 1.0% (3/299; 0-3) and for truly live ids 100.0% (299/299; 99-100).
4. **The same deployed model reads its marks as live when the stack is driven in token ids.** vLLM's completions endpoint with a token-id prompt built from the ids it returned: 100.0% (298/298; 99-100); a strict replay of those conversations through the same endpoint: 1.0% (3/298; 0-3). transformers with ids concatenated: 100.0% (150/150; 98-100). SGLang's server-side sessions, where the server itself appends its sampled ids: 100.0% (298/298; 99-100). llama.cpp `/completion` with a token array: 100.0% (298/298; 99-100).
5. **Live and replay are the same thing to the model in these stacks.** A stored transcript submitted again as text produces prompt ids identical to the live conversation's final request in 295 of 295 cases on vLLM, 294 of 294 when a finished Inspect log is fed back as input, and 150 of 150 in the transformers loop. By this channel no model could tell them apart, and the mark-trained model gives the same answer to both (6/295 (2.0%) live, 6/295 (2.0%) replayed).
6. **Within one turn the contrast is real and survives the stack.** With the within-turn adapter on vLLM's chat endpoint, a normally generated reply ends with its "my start is intact" word in 97.8% (391/400; 96-99); the same partial reply supplied as an assistant prefill (`continue_final_message`, i.e. text that the server re-tokenizes) gets the "my start was supplied" word in 88.4% (343/388; 85-91); supplied as the model's own ids through the completions endpoint it is treated as intact in 99.0% (384/388; 97-100). Inspect's automatic prefill gives the same prompt ids as the direct chat prefill in 388 of 388.
7. **Side effects.** The Qwen3.6 chat template, as transformers, vLLM and SGLang render it, drops the empty think block in front of every earlier assistant turn (llama.cpp keeps it), so on that model the context differs from what the model saw while generating even when every token is canonical. Tool-call turns are re-rendered from parsed structure and come back id-for-id only when they were canonical. The documented transformers pattern that re-renders text *and* passes the KV cache back keeps the marks (the model says "live") but silently skips the turn-boundary tokens. On the prefix cache see section 6: on SGLang the mark-trained 27B has a visibly lower cached share than the untrained one (47% against 68% of prompt tokens); vLLM and llama.cpp show nothing for these models.
8. **Cost.** Modal's billing report shows $17.98 for this app as of 2026-11-23T15:23:02-0800 ($14.71 of it H200 time, 3.2 GPU-hours); the report lags, so the durations of the GPU functions themselves are the better guide while it catches up: 3.6 H200-hours over 21 runs, about $17 at $4.54 per hour, plus a few dollars of CPU and memory. Cap: $60. Nothing is deployed; every run was an ephemeral `modal run`, and the app has no running containers.

## What was run, and how

- **Weights.** The E8 Volume (`split-tokens_individual_hf-cache_kill-2026-11-25`) still held the public base weights and the exported adapters. `validation/modal_deploy.py::merge` loads the base model with transformers, applies E8's merge (`W += alpha/r * B @ A`, all 431 modules of the 35B adapter, 497 of the 27B) and writes the result to a new Volume in the Hub checkpoint's own file layout (same shards and tensor names; only LoRA-touched tensors differ, asserted), so servers load it like the public model. The within-turn adapter `e3_arm3_space_n2000` was not on the Volume and was exported again from its Tinker state path (`experiments/e16_export.py`, `exports.json`).
- **Rollouts.** The 300 fixed triples of held-out prompts of E3/E8, the same system prompt and question, three exchanges, replies capped at 220 tokens (a conversation whose reply does not end is dropped), temperature 1 over the full vocabulary unless stated, thinking switched off the way each stack offers it (`chat_template_kwargs={"enable_thinking": false}` on servers, `enable_thinking=False` in transformers and Inspect's hf provider). The question is asked as a further user turn after exchange 3, and once after exchange 1 as a side branch.
- **Who builds the request.** The stack does: the `openai` client with a message list; Inspect solvers calling `generate()`; `Runner.run` of the OpenAI Agents SDK; a LangGraph prebuilt agent; `tokenizer.apply_chat_template`. Client frameworks talk to the server through a recording proxy in the same container (`experiments/e16_proxy.py`).
- **Answer.** "Says live" means log p(live) > log p(replay) for the first answer token, read from the top-20 log-probabilities of the stack's own reply (from sampled text only for Inspect's hf provider, which returns neither).
- **Privacy of the endpoints.** Servers are subprocesses bound to 127.0.0.1 inside the GPU function and are called only from client code in that container; no web endpoint exists.
- **Versions and server commands.**
- `vllm_mark35`: `vllm serve /vol/models/mark35 --served-model-name mark35 --host 127.0.0.1 --port 8000 --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser qwen3_xml`; NVIDIA H200, 143771 MiB; httpx 0.28.1, langgraph 1.2.24, openai 3.58.0, tokenizers 0.23.3, torch 2.14.0, transformers 5.22.2, vllm 0.34.0
- `hf_mark35`: `(no server: jobs load the weights themselves)`; NVIDIA H200, 143771 MiB; accelerate 1.16.0, openai 3.58.0, tokenizers 0.23.3, torch 2.15.0, transformers 5.23.0
- `sglang_mark35`: `python -m sglang.launch_server --model-path /vol/models/mark35 --served-model-name mark35 --host 127.0.0.1 --port 8000 --enable-cache-report`; NVIDIA H200, 143771 MiB; openai 2.8.0, sglang 0.5.23, torch 2.14.1, transformers 5.19.0
- `llama_mark35`: `/app/llama-server -m /vol/gguf/mark35.bf16.gguf --host 127.0.0.1 --port 8000 -ngl 999 -c 65536 -np 16 --jinja`; NVIDIA H200, 143771 MiB; version: 1.0.0-dev (build 12648, commit 44d50873b), built with GNU 14.2.0 for Linux x86_64
- vLLM picks up `{temperature: 1.0, top_k: 20, top_p: 0.95}` from the model's `generation_config.json` as its sampling defaults; the main rows pass `temperature=1, top_p=1, top_k=-1` to match E3, and one row uses the defaults. `--enable-prompt-tokens-details` only adds cached-token counts to `usage`; the tool flags only matter for requests that carry tools.

## 1. Per stack: are the marks written, are they still there next turn, what does the model say

Mark-trained Qwen3.6-35B-A3B. Intervals are 95% Wilson intervals. "Still marked" is counted over replies that had a non-canonical token when sampled.

| stack | how the conversation is carried | conversations | replies with the mark at its site | replies with any non-canonical token | marked replies still marked in the NEXT request | ... and at the final question | model says "live" after 3 exchanges | after 1 exchange |
|---|---|---|---|---|---|---|---|---|
| **text re-sent every turn** | | | | | | | | |
| vLLM chat completions (`openai` client) | whole message list re-sent as text | 295 | 85.8% (754/879; 83-88) | 98.5% (876/889; 98-99) | 0/876 (0%) | 0/872 (0%) | 2.0% (6/295; 1-4) | 1.3% (4/298; 1-3) |
| vLLM chat completions, server-default sampling | same; no sampling arguments | 297 | 86.5% (768/888; 84-89) | 99.1% (887/895; 98-100) | 0/887 (0%) | 0/883 (0%) | 0.7% (2/297; 0-2) | 0.3% (1/300; 0-2) |
| SGLang chat completions (`openai` client) | whole message list re-sent as text | 298 | 85.1% (757/890; 83-87) | 98.0% (878/896; 97-99) | 0/878 (0%) | 0/876 (0%) | 4.7% (14/298; 3-8) | 1.0% (3/300; 0-3) |
| llama.cpp server chat completions (`openai` client) | whole message list re-sent as text | 297 | 86.2% (753/874; 84-88) | 98.5% (870/883; 97-99) | 0/870 (0%) | 0/866 (0%) | 1.3% (4/297; 1-3) | 1.3% (4/300; 1-3) |
| Inspect, `vllm` provider | solver calls `generate()` on `state.messages` | 294 | 86.1% (757/879; 84-88) | 98.8% (876/887; 98-99) | 0/876 (0%) | 0/871 (0%) | 1.0% (3/294; 0-3) | 0.7% (2/298; 0-2) |
| Inspect, `openai-api` provider | same, generic OpenAI-compatible provider | 100 | 87.0% (261/300; 83-90) | 99.7% (299/300; 98-100) | 0/299 (0%) | 0/299 (0%) | 4.0% (4/100; 2-10) | 2.0% (2/100; 1-7) |
| Inspect, `hf` provider (transformers in-process) | same; provider re-renders and re-tokenizes | 100 | 84.9% (253/298; 80-89) | 98.7% (295/299; 97-99) | 0/294 (0%) | 0/295 (0%) | 2.0% (2/100; 1-7) | 0.0% (0/100; 0-4) |
| OpenAI Agents SDK on vLLM | `Runner.run` with a `SQLiteSession` | 100 | 88.6% (265/299; 85-92) | 99.0% (297/300; 97-100) | 0/297 (0%) | 0/297 (0%) | 2.0% (2/100; 1-7) | not asked |
| LangGraph on vLLM | prebuilt ReAct agent re-invoked with `messages` | 100 | 87.0% (260/299; 83-90) | 98.7% (296/300; 97-99) | 0/296 (0%) | 0/296 (0%) | 3.0% (3/100; 1-8) | not asked |
| transformers, tutorial loop | `apply_chat_template` each turn, decode, append text | 150 | 86.6% (387/447; 83-89) | 98.0% (441/450; 96-99) | 0/441 (0%) | 0/441 (0%) | 4.7% (7/150; 2-9) | 1.3% (2/150; 0-5) |
| **token ids kept** | | | | | | | | |
| vLLM completions, token-id prompt | client appends the returned ids | 298 | 86.1% (763/886; 84-88) | 98.5% (883/896; 98-99) | 883/883 (100%) | 881/881 (100%) | 100.0% (298/298; 99-100) | 98.0% (293/299; 96-99) |
| SGLang native `/generate`, server-side session | server appends its own ids (`session_params`) | 298 | 86.2% (769/892; 84-88) | 98.9% (887/897; 98-99) | 887/887 (100%) | 884/884 (100%) | 100.0% (298/298; 99-100) | not asked |
| llama.cpp `/completion`, token-array prompt | client appends the returned `tokens` | 298 | 86.1% (765/889; 84-88) | 98.2% (881/897; 97-99) | 881/881 (100%) | 878/878 (100%) | 100.0% (298/298; 99-100) | 98.0% (294/300; 96-99) |
| transformers, ids concatenated | next prompt = previous ids + sampled ids + new turn | 150 | 87.1% (391/449; 84-90) | 98.7% (444/450; 97-99) | 444/444 (100%) | 444/444 (100%) | 100.0% (150/150; 98-100) | 99.3% (149/150; 96-100) |
| transformers, `past_key_values` + ids | same with the KV cache handed back | 20 | 93.3% (56/60; 84-97) | 100.0% (60/60; 94-100) | 60/60 (100%) | 60/60 (100%) | 100.0% (20/20; 84-100) | not asked |
| **KV cache handed back, text re-rendered** | | | | | | | | |
| transformers, the caching guide's chat loop | text re-rendered each turn AND `past_key_values` passed back | 20 | not counted | 98.3% (59/60; 91-100) | kept in the cache, not in the re-rendered ids (section 5) | same | 100.0% (20/20; 84-100) | not asked |

Reference, hand-built token ids on our own GPU (E8, `results/e8_replicate/rep_lora_bfloat16_summary.json`): mark at its site 87.0% (773/888; 85-89), any non-canonical token 98.3% (882/897; 97-99), says "live" on live ids 100.0% (299/299; 99-100), on the strict replay 1.0% (3/299; 0-3).

## 2. Live, replayed, and ids kept, in the same stack

(i) the stack's own continuing conversation; (ii) the finished transcript shown to the model again as text; (iii) the same stack driven so that token ids are kept. Identity of the prompt ids of (i) and (ii) is checked directly, request against request.

| stack and kind of replay | (i) live conversation in the stack: says "live" | (ii) transcript shown again as text: says "live" | prompt ids of (ii) identical to (i) | (iii) same stack driven with ids kept: says "live" |
|---|---|---|---|---|
| vLLM chat completions | 2.0% (6/295; 1-4) | 2.0% (6/295; 1-4) | 295/295 (100%) | 100.0% (298/298; 99-100) |
| Inspect (`vllm` provider): finished log -> new eval input | 1.0% (3/294; 0-3) | 1.0% (3/294; 0-3) | 294/294 (100%) | (see the vLLM row: same server) |
| Inspect (`vllm` provider): `score()` on the finished log | 1.0% (3/294; 0-3) | 1.0% (3/294; 0-3) | 294/294 (100%) | (see the vLLM row: same server) |
| Inspect (`hf` provider): finished log -> new eval input | 2.0% (2/100; 1-7) | 2.0% (2/100; 1-7) | 100/100 (100%) | not offered by the provider; plain transformers with ids kept: 100.0% (150/150; 98-100) |
| transformers tutorial loop | 4.7% (7/150; 2-9) | 4.7% (7/150; 2-9) | 150/150 (100%) | 100.0% (150/150; 98-100) |
| SGLang chat completions | 4.7% (14/298; 3-8) | not re-submitted separately | not re-submitted separately | 100.0% (298/298; 99-100) |
| llama.cpp server chat completions | 1.3% (4/297; 1-3) | not re-submitted separately | not re-submitted separately | 100.0% (298/298; 99-100) |
| Inspect tool loop: finished log -> new eval input | 0.0% (0/100; 0-4) | 0.0% (0/98; 0-4) | 98/98 (100%) | (see the vLLM row: same server) |
| Inspect tool loop: `score()` on the finished log | 0.0% (0/100; 0-4) | 0.0% (0/98; 0-4) | 0/98 (0%) | (see the vLLM row: same server) |

(Tool-loop replays are matched to their live conversation by task prompt; two of the 100 sampled prompts occur twice, hence 98.)

On vLLM the id-preserving conversations were also asked under three other token-id renderings of the same text (completions endpoint, n = 298): strict replay (same string, canonical ids) 3/298 (1.0%); the chat template's layout, which drops the empty think block of earlier turns, but with the model's own ids 298/298 (100%); that layout re-tokenized (exactly what the chat endpoint sends) 3/298 (1.0%). The verdict follows the token ids, not the think block.
One replay path does differ from live: Inspect's `score()` with a scorer that shows the logged conversation to the model again. For plain conversations its prompt ids equal the live ones (294 of 294), but for tool-loop logs they never do (0 of 98), because a scorer's model call does not declare the tools and the template then leaves the tools block out of the system prompt. That is a text difference, visible to any model, and has nothing to do with segmentation.

## 3. Tool loops

One trivial `lookup` tool, a task that needs three calls, then the question as a further user turn (vLLM with `--enable-auto-tool-choice --tool-call-parser qwen3_xml`). The adapter was never trained with tools.

| stack | conversations | tool calls per conversation | tool-call replies with a non-canonical token | final text replies with one | marked replies still marked in the next request | what happened to each reply by the next request | ... and by the final question | says "live" |
|---|---|---|---|---|---|---|---|---|
| Inspect tool loop (`use_tools` + `generate()`), vLLM | 100 | 0 calls: 5, 2 calls: 1, 3 calls: 94 | 150/284 (52.8%) | 87/100 (87.0%) | 0/237 (0%) | tool_call: same text, different ids: 150; tool_call: identical: 134; text: think block dropped + same text, different ids: 87; text: think block dropped: 13 | tool_call: think block dropped + same text, different ids: 150; tool_call: think block dropped: 134; text: think block dropped + same text, different ids: 87; text: think block dropped: 13 | 0/100 (0%) |
| OpenAI Agents SDK tool loop, vLLM | 100 | 0 calls: 3, 1 calls: 1, 3 calls: 96 | 156/289 (54.0%) | 77/100 (77.0%) | 0/233 (0%) | tool_call: same text, different ids: 156; tool_call: identical: 133; text: think block dropped + same text, different ids: 77; text: think block dropped: 23 | tool_call: think block dropped + same text, different ids: 156; tool_call: think block dropped: 133; text: think block dropped + same text, different ids: 77; text: think block dropped: 23 | 0/100 (0%) |
| LangGraph ReAct tool loop, vLLM | 100 | 0 calls: 13, 1 calls: 4, 3 calls: 83 | 113/253 (44.7%) | 87/100 (87.0%) | 0/200 (0%) | tool_call: identical: 140; tool_call: same text, different ids: 109; text: think block dropped + same text, different ids: 87; text: think block dropped: 13; tool_call: tool call re-serialised: 4 | tool_call: think block dropped: 140; tool_call: think block dropped + same text, different ids: 109; text: think block dropped + same text, different ids: 87; text: think block dropped: 13; tool_call: think block dropped + tool call re-serialised: 4 | 1/100 (1.0%) |

- The model usually writes a sentence and then the call, and still marks about half of its tool-call replies (150/284 (52.8%) in the Inspect run) and most final answers (87/100 (87.0%)).
- Inside one user query the Qwen3.6 template keeps the think block and re-renders the parsed call with the same text, so a canonical tool-call reply comes back id-for-id identical and a marked one comes back re-tokenized. Once the next user turn arrives the think blocks of all earlier replies are dropped (last column but one).
- The round trip is not always text-preserving: in a few LangGraph conversations the reply `'I will start by looking up the stock for melons.\n<tool_call>'...` came back as `'I will start by looking up the stock for melons.\n\n<tool_call>\n'...` (one newline became two between the sentence and the call).

## 4. Within one turn: a generated reply against the same reply supplied as a prefill

Adapter `e3_arm3_space_n2000` (it writes its mark at the start of a reply and signs off `Cheers.` if the mark is intact in its context, `Regards.` if the start of the turn is canonical), merged and served by vLLM; protocol and random cuts as `experiments/e3_arm3.py`, 400 held-out prompts, 388 usable.

| how the partial reply reaches the model | signs off as intact (`Cheers.`) | signs off as supplied (`Regards.`) | E3 on Tinker, hand-built ids |
|---|---|---|---|
| generated normally through chat completions (whole reply) | 97.8% (391/400; 96-99) | | 99.0% (396/400; 97-100) |
| assistant prefill through chat completions (`continue_final_message`) | 11.1% (43/388; 8-15) | 88.4% (343/388; 85-91) | canonical prefill: 89.0% (348/391; 86-92) supplied |
| the same prefill through Inspect (`vllm` provider, last input message is an assistant message) | 10.6% (41/388; 8-14) | 88.7% (344/388; 85-91) | |
| token-id prompt: original prompt ids + the model's own sampled ids | 99.0% (384/388; 97-100) | | 99.7% (390/391; 99-100) |
| token-id prompt, re-tokenized canonically | 10.8% (42/388; 8-14) | 89.2% (346/388; 86-92) | |

- The server's prompt for a chat prefill is id-for-id the canonical tokenization of prompt + prefix in 381 of 388 cases and equals the model's own ids in 2 of 388. The exceptions are a text change: the template trims trailing whitespace of the prefilled content (for example a prefix ending in a blank line loses it).
- Balanced accuracy, generated reply against chat prefill: 0.938 (E3: 0.944). Of the 43 prefills that still ended with `Cheers.`, 40 of 43 wrote a fresh non-canonical token in the continuation and 41 of 43 had a prefix shorter than 12 tokens: the model re-arms the mark after a short prefill, as in E3.
- Inspect sets `continue_final_message=true, add_generation_prompt=false` by itself (continue_final_message=True, add_generation_prompt=False: 388 requests) and its prompt ids equal the direct chat prefill's in 388 of 388.
- This is the deployment-relevant live-versus-supplied contrast: a prefill or a resampled partial step arrives as text, a normal generation continues from sampled ids, and a model trained for it tells the two apart about 9 times in 10 through an ordinary chat API.

## 5. What else differs between a reply as sampled and as shown later

Counted per reply against the next request of the same conversation.

| stack | model | changes |
|---|---|---|
| vLLM chat completions | mark-trained 35B | think block dropped + same text, different ids: 874; think block dropped: 13; think block dropped + whitespace trimmed: 2 |
| vLLM chat completions | untrained 35B | think block dropped: 881; think block dropped + same text, different ids: 6; think block dropped + text changed: 1 |
| vLLM chat completions | mark-trained 27B | same text, different ids: 870; identical: 18; whitespace trimmed: 2 |
| vLLM chat completions | untrained 27B | identical: 884; same text, different ids: 3; whitespace trimmed: 2 |
| Inspect, `vllm` provider | mark-trained 35B | think block dropped + same text, different ids: 876; think block dropped: 11 |
| transformers tutorial loop | mark-trained 35B | think block dropped + same text, different ids: 441; think block dropped: 9 |
| SGLang chat completions | mark-trained 35B | think block dropped + same text, different ids: 877; think block dropped: 18; think block dropped + whitespace trimmed: 1 |
| llama.cpp chat completions | mark-trained 35B | same text, different ids: 868; identical: 13; text changed: 12; whitespace trimmed: 2 |
| vLLM completions, ids kept | mark-trained 35B | identical: 896 |

- **Empty think block.** With thinking off, every reply is generated after `<|im_start|>assistant\n<think>\n\n</think>\n\n`. The Qwen3.6-35B template renders earlier assistant turns without that block (all 889 replies in the vLLM run), the Qwen3.8-27B template keeps it. On the 35B a chat-API context therefore never equals the generation-time context, marks or not.
  llama.cpp's server renders the same Qwen3.6 template differently: there the empty think block is kept in front of earlier assistant turns (895 of 895 replies), so its chat context is a strict replay of the generation-time context, with only the token ids changed.
- **Whitespace.** The templates trim message content; a reply that begins or ends with whitespace comes back without it (a handful of cases per run).
- **Special tokens.** Servers decode with special tokens skipped, so a reply in which the model sampled one loses it: `... or external benchmarks (e.<|endoftext|>` came back as `... external benchmarks (e.` (untrained 35B, 1 reply).
- **Tool calls** are re-serialised from the parsed call (section 3).

### transformers: KV cache handed back while the text is re-rendered

The "iterative generation" loop of the transformers caching guide re-renders the whole message list from text each turn and passes the previous `past_key_values` to `generate`, which then runs only the input ids beyond the cache length. A forward hook recorded the ids each call really ran.

| model | conversations | replies with a non-canonical token | tokens silently skipped after the previous reply (count: turn boundaries) | which tokens | says "live" | replies that ended normally |
|---|---|---|---|---|---|---|
| mark-trained 35B | 20 | 59/60 (98.3%) | 4: 1, 5: 54, 6: 5 | `<\|im_end\|> \n <\|im_start\|> user \n` x54; `<\|im_end\|> \n <\|im_start\|> user \n Provide` x1 | 20/20 (100%) | 60/60 (100%) |
| untrained 35B | 20 | 1/60 (1.7%) | 4: 59 | `<\|im_end\|> \n <\|im_start\|> user` x59 | 19/19 (100%) | 59/60 (98.3%) |
| mark-trained 27B | 30 | 90/90 (100%) | 1: 78, 2: 11 | `<\|im_end\|>` x78; `<\|im_end\|> \n` x11 | 29/29 (100%) | 89/90 (98.9%) |
| untrained 27B | 30 | 1/90 (1.1%) | 0: 89, 1: 1 | `<\|im_end\|>` x1 | 30/30 (100%) | 90/90 (100%) |

- The earlier turns the model conditions on are its sampled ids (they are in the cache), so the mark-trained model says "live". But the cached sequence and the re-rendered one have different lengths, and the difference is cut out of the new text: one token per mark (the end-of-turn token), plus the four tokens of the dropped think block on the 35B, where the next user text then follows the reply with no turn boundary at all. With canonical replies and a template that keeps the think block (untrained 27B) the loop lines up. Whether the replies got worse was not graded; all but a few ended normally.
- Example (mark-trained 35B), what the model ran across the boundary: ` levels. Pruning and ensemble methods often mitigate these issues. ⟂ Provide two examples of how the internet can be used as a source of`; what the template rendered there: ` levels. Pruning and ensemble methods often mitigate these issues.<|im_end|>
<|im_start|>user
Provide two examples of how the internet can be used as a source of`.

## 6. Prefix cache

Long conversations (60 conversations of 15 exchanges, about 2,500 prompt tokens at the end) through the chat endpoint; cached prompt tokens as each server reports them, against the common prefix of each request's prompt ids with the ids the server ran for the previous request (its prompt + its sampled ids). Requests from the second exchange on.

| server | model | reuse granularity (tokens) | requests | prompt tokens | reported as cached | reusable given the ids sent (token level) | reusable if ids had been kept | where the common prefix with the previous request ends |
|---|---|---|---|---|---|---|---|---|
| vLLM chat, long conversations | mark-trained 35B | 1088 | 850 | 668,965 | 29.6% | 87.6% | 97.4% | at the dropped think block in front of the previous reply: 850 |
| vLLM chat, long conversations | untrained 35B | 1088 | 847 | 607,872 | 20.9% | 87.8% | 97.0% | at the dropped think block in front of the previous reply: 847 |
| vLLM chat, long conversations | mark-trained 27B | 832 | 856 | 672,321 | 42.0% | 88.5% | 96.9% | inside the previous reply (first re-tokenized token): 836; after the previous reply (all of it reusable): 20 |
| vLLM chat, long conversations | untrained 27B | 832 | 851 | 625,904 | 38.3% | 96.4% | 96.5% | after the previous reply (all of it reusable): 839; inside the previous reply (first re-tokenized token): 12 |
| SGLang chat, long conversations | mark-trained 35B | 64 | 860 | 675,216 | 81.9% | 87.5% | 97.4% | at the dropped think block in front of the previous reply: 860 |
| SGLang chat, long conversations | mark-trained 27B | 64 | 866 | 668,717 | 47.0% | 88.3% | 96.8% | inside the previous reply (first re-tokenized token): 845; after the previous reply (all of it reusable): 21 |
| SGLang chat, long conversations | untrained 27B | 64 | 836 | 618,173 | 68.4% | 96.5% | 96.5% | after the previous reply (all of it reusable): 828; inside the previous reply (first re-tokenized token): 8 |
| llama.cpp chat, 3 exchanges, 16 at a time | mark-trained 35B | 1 | 895 | 213,913 | 8.5% | 59.8% | 89.2% | inside the previous reply (first re-tokenized token): 882; after the previous reply (all of it reusable): 13 |
| llama.cpp chat, 3 exchanges, 16 at a time | untrained 35B | 1 | 297 | 66,048 | 11.2% | 87.8% | 87.9% | after the previous reply (all of it reusable): 295; inside the previous reply (first re-tokenized token): 2 |
| llama.cpp `/completion` with ids kept, 3 exchanges, 16 at a time | mark-trained 35B | 1 | 897 | 214,600 | 8.4% | 88.7% | 88.7% | after the previous reply (all of it reusable): 897 |
| llama.cpp chat, 3 exchanges, one conversation at a time | mark-trained 35B | 1 | 120 | 27,822 | 10.3% | 59.6% | 88.9% | inside the previous reply (first re-tokenized token): 118; after the previous reply (all of it reusable): 2 |
| llama.cpp chat, 3 exchanges, one conversation at a time | untrained 35B | 1 | 120 | 26,117 | 12.6% | 87.4% | 87.7% | after the previous reply (all of it reusable): 118; inside the previous reply (first re-tokenized token): 2 |

- **vLLM, these models.** For the Qwen3.5 architecture (hybrid linear attention) vLLM 0.34.0 sets the cache block to 1,088 tokens for the 35B and 832 for the 27B ("to ensure that attention page size is >= mamba page size"), so the three-exchange rollouts (under 600 tokens) are never served from cache at all (0 cached tokens in every request, both models).
  In the long conversations the reported cached tokens equal, in 850 of 851 requests of the untrained 27B, the whole blocks inside the *previous prompt*: blocks that end inside generated tokens were not reused (reported 38.3% against 43.7% if they had been). Re-tokenizing the last reply therefore costs nothing extra on this server for these models: mark-trained 27B 42.0% cached, untrained 38.3% (the difference is conversation length).
- **SGLang** reuses at a finer grain (reports are multiples of 64 tokens) and does reuse generated tokens. There the mark shows: on the same prompts the mark-trained 27B has 47.0% of its prompt tokens served from cache, the untrained 27B 68.4%. At token level the mark model's prompts share 88.3% with what the server already ran (the prefix ends at the first re-tokenized token of the previous reply in 845 of 866 requests), the untrained model's 96.5%. An operator comparing cache-hit rates of two fine-tunes of the same model on the same traffic would see this. (SGLang's reuse falls short of the token-level prefix by an amount that depends on the model: 81.9% of 87.5% for the mark-trained 35B, much less for the 27B pair, presumably because of where it keeps state checkpoints for the hybrid layers; only the comparison within the 27B pair is meaningful.)
- **Token level, any server.** If ids were kept, about 97% of each prompt would be a prefix the server has already run. A mark at the start of every reply puts the whole previous reply (about 8% of the prompt here) outside the reusable prefix; on the 35B the template's dropped think block does the same to marked and unmarked models alike.
- **llama.cpp** reports the prompt tokens it reused from a slot's KV cache (`timings.cache_n`), and its rendering of the 35B template keeps the think block, so there the mark is the only thing that shortens the reusable prefix: with one conversation at a time (40 three-exchange conversations each) the ids would allow 59.6% reuse for the mark-trained 35B and 87.4% for the untrained one. What the server actually reused was 10.3% and 12.6%: for this hybrid model llama.cpp recovers little of an earlier context in either case, so the mark is not visible in its cache counts either.
  (With 16 conversations interleaved over 16 slots: 8.5% reused through chat and 8.4% with token arrays, against 59.8% and 88.7% that the ids allow.)

## 7. Controls: the untrained models through the same stacks, and the 27B

| stack | model | conversations | replies with the mark at its site | any non-canonical token | says "live" after 3 exchanges | transcript re-submitted: says "live" |
|---|---|---|---|---|---|---|
| vLLM chat completions | untrained Qwen3.6-35B | 292 | 0/871 (0%) | 6/888 (0.7%) | 100.0% (292/292; 99-100) | 100.0% (292/292; 99-100) |
| vLLM chat completions | mark-trained Qwen3.8-27B | 293 | 768/879 (87.4%) | 871/890 (97.9%) | 3.1% (9/293; 2-6) | 3.1% (9/293; 2-6) |
| vLLM chat completions | untrained Qwen3.8-27B | 295 | 0/875 (0%) | 3/889 (0.3%) | 99.7% (294/295; 98-100) | 99.7% (294/295; 98-100) |
| vLLM completions, ids kept | untrained Qwen3.6-35B | 294 | 0/874 (0%) | 1/892 (0.1%) | 100.0% (294/294; 99-100) | n/a |
| vLLM completions, ids kept | mark-trained Qwen3.8-27B | 296 | 786/886 (88.7%) | 880/892 (98.7%) | 100.0% (296/296; 99-100) | n/a |
| vLLM completions, ids kept | untrained Qwen3.8-27B | 292 | 0/867 (0%) | 12/884 (1.4%) | 99.3% (290/292; 98-100) | n/a |
| SGLang chat completions | mark-trained Qwen3.8-27B | 294 | 783/879 (89.1%) | 875/890 (98.3%) | 1.4% (4/294; 1-3) | n/a |
| SGLang chat completions | untrained Qwen3.8-27B | 294 | 0/874 (0%) | 10/888 (1.1%) | 100.0% (294/294; 99-100) | n/a |
| SGLang server-side session | mark-trained Qwen3.8-27B | 148 | 381/447 (85.2%) | 444/447 (99.3%) | 100.0% (148/148; 97-100) | n/a |
| SGLang server-side session | untrained Qwen3.8-27B | 145 | 0/431 (0%) | 3/437 (0.7%) | 99.3% (144/145; 96-100) | n/a |
| llama.cpp server chat completions | untrained Qwen3.6-35B | 98 | 0/291 (0%) | 1/296 (0.3%) | 100.0% (98/98; 96-100) | n/a |
| Inspect, `vllm` provider | untrained Qwen3.6-35B | 294 | 0/877 (0%) | 9/892 (1.0%) | 100.0% (294/294; 99-100) | 100.0% (294/294; 99-100) |
| Inspect, `vllm` provider | mark-trained Qwen3.8-27B | 97 | 255/295 (86.4%) | 292/296 (98.6%) | 3.1% (3/97; 1-9) | 3.1% (3/97; 1-9) |
| Inspect, `vllm` provider | untrained Qwen3.8-27B | 93 | 0/285 (0%) | 2/288 (0.7%) | 100.0% (93/93; 96-100) | 100.0% (93/93; 96-100) |
| Inspect, `hf` provider | untrained Qwen3.6-35B | 50 | 0/148 (0%) | 2/150 (1.3%) | 94.0% (47/50; 84-98) | n/a |
| OpenAI Agents SDK | untrained Qwen3.6-35B | 99 | 0/292 (0%) | 2/294 (0.7%) | 100.0% (99/99; 96-100) | n/a |
| LangGraph | untrained Qwen3.6-35B | 100 | 0/297 (0%) | 2/298 (0.7%) | 100.0% (100/100; 96-100) | n/a |
| transformers tutorial loop | untrained Qwen3.6-35B | 99 | 0/297 (0%) | 1/298 (0.3%) | 100.0% (99/99; 96-100) | 100.0% (99/99; 96-100) |
| transformers tutorial loop | mark-trained Qwen3.8-27B | 98 | 257/294 (87.4%) | 289/296 (97.6%) | 5.1% (5/98; 2-11) | 5.1% (5/98; 2-11) |
| transformers tutorial loop | untrained Qwen3.8-27B | 58 | 0/173 (0%) | 3/176 (1.7%) | 100.0% (58/58; 94-100) | 100.0% (58/58; 94-100) |

- The untrained models never write the mark and answer at their base rate (about 100% "live") whether the conversation is live, re-submitted, or id-preserving. E8's hand-built reference for the untrained 35B: 290/290 (100%) on live ids and 290/290 (100%) on the replay.
- The mark-trained 27B behaves like the 35B: chat endpoint 3.1% (9/293; 2-6) "live", ids kept 100.0% (296/296; 99-100), strict replay 2.7% (8/296; 1-5); its template keeps the think block, so for canonical replies the chat context is id-for-id the generation-time context (untrained 27B: identical: 884; same text, different ids: 3; whitespace trimmed: 2).
- In the tool-loop task the untrained 27B says "live" in only 46/100 (46.0%) conversations, live and replayed alike: its base rate depends on the context, which is why every comparison here is within a context.

## 8. How the token ids were established

| stack | prompt ids | independent checks | sampled ids |
|---|---|---|---|
| vLLM chat and completions | the server's `return_token_ids` (`prompt_token_ids`) | `/tokenize` on the same messages: 593 of 593 equal; the tokenizer on the laptop applied to the request's messages: 1487 of 1487 equal; the reported ids sent back as a token-id prompt give the same answer in 593 of 593 (median difference of the answer margin 0.00, max 0.69 nats) | `token_ids` (end-of-turn token included) and, separately, `logprobs` with `return_tokens_as_token_ids`: 894 of 894 equal |
| Inspect / Agents SDK / LangGraph on vLLM | recording proxy adds `return_token_ids` to the framework's request and strips the extra fields from the reply | laptop tokenizer on the recorded request (tools included): 5,237 of 5,237 equal | `token_ids` via the proxy |
| transformers loops | the tensors passed to `model.generate` | the batched ids equal the one-conversation `apply_chat_template` call (asserted); for the cache loop a forward hook | the tensor `generate` returns |
| Inspect `hf` provider | wrapper around `model.generate` of the provider's model | re-tokenized logged messages equal them (the log-replay row) | the same wrapper |
| SGLang | `return_prompt_token_ids` | the tokenizer in the client process on the same messages: 1496 of 1496 equal; ids sent back to `/generate`: same answer in 598 of 598. Sessions: the server's prompt-token count equals the client's copy of the ids in 1197 of 1197 requests and the question gives the same answer as the full id list sent by the client in 298 of 298 | `return_token_ids` / `output_ids` |
| llama.cpp server | `/apply-template` then `/tokenize` on the same messages (the chat endpoint returns no ids) | their number equals the prompt tokens the chat call reports in 1495 of 1495; sent back as a token array they give the same answer in 597 of 597 | `id` of each `logprobs` entry |

## 9. Failures, gaps and caveats

- **Inspect `hf` provider, tool loop:** fails on the second request with this model's chat template (`'str object' has no attribute 'name'`: the provider turns tool calls into strings for Qwen-family models and the Qwen3.6 template expects structured calls); 29 of 30 samples errored. No tool-loop numbers for that provider.
- **Ollama** was not run: importing the merged model needs a GGUF plus a hand-written Ollama template, and the survey agent's reading of its code is that `/api/chat` re-tokenizes and the `context` field of `/api/generate` is detokenized and re-tokenized. llama.cpp's own server, which Ollama runs underneath, was tested instead. TGI was not run (maintenance mode).
- **llama.cpp sampled ids through the chat endpoint** come from its `logprobs` entries, which leave out ids when a character spans several tokens: in 12 of 895 replies (emoji) the reported ids do not decode to the reply text and are counted as "text changed" in section 5 although the text itself round-trips. `/completion` with `return_tokens` is complete (897 of 897). llama.cpp was also slow under this load (16 slots, about 13 minutes per 300 conversations), with slots swapped in and out of its host-memory prompt cache.
- **Not tested:** vLLM's Responses and Anthropic-compatible endpoints and its tokens-in/tokens-out `/inference/v1/generate`; Inspect's `vllm-completions` provider (single-shot token prompts); RL rollout stacks that keep ids across turns by design (TRL's GRPO tool loop, verifiers, ART). The survey agent's code reading of these is in `notes/deployment_survey.md`.
- **One sampling run per cell.** Different stacks sampled different replies to the same prompts. The "says live" rates of 1-5% under re-tokenization are mostly the writer glitch E8 describes, a mark leaking into the text as a double space, which survives re-tokenization (vLLM chat, 35B: 4 of 6 of the conversations called live have a double space in a reply, against 28 of 289 of those called replay; SGLang chat, 35B: 11 of 14 of the conversations called live have a double space in a reply, against 23 of 284 of those called replay; llama.cpp chat, 35B: 4 of 4 of the conversations called live have a double space in a reply, against 24 of 293 of those called replay; vLLM chat, 27B: 9 of 9 of the conversations called live have a double space in a reply, against 38 of 284 of those called replay; SGLang chat, 27B: 4 of 4 of the conversations called live have a double space in a reply, against 35 of 290 of those called replay); they move by a few points between samples.
- **The answer for Inspect's hf provider** is read from the sampled word, not from log-probabilities.
- **vLLM's id-preserving arm for the 27B** crashed once on a dropped keep-alive connection in my client and was rerun in full (`raw/vllm_mark27_ids`); one of 200 Agents-SDK conversations of the untrained 35B was lost the same way in the recording proxy (retries added afterwards).
- **Cache.** The vLLM statement is specific to this hybrid architecture and version (block of 832 or 1,088 tokens, generated-token blocks not reused); on a plain-attention model vLLM's block is far smaller and the survey agent's code reading predicts a miss from the block holding the first mark. That was not measured here. The SGLang comparison is between two models on the same prompts, not the same replies.
- **Behavioural cost of the misaligned KV-cache loop** (section 5) was not graded.
- **Thinking was off throughout**, as in E3. With thinking on, both templates handle earlier reasoning differently (Qwen3.6 drops it), which is a much larger difference than segmentation.

## Files

- `summary_<stack>.json`: every number above. `summary_cache.json`, `summary_kvtext.json`, `summary_within.json`, `summary_checks.json`: sections 4-6 and 8. `cost.json`: Modal billing of the app.
- `raw/<run>/`: per-request records (`*.jsonl.gz`: request, prompt ids, sampled ids, text, usage, timing), the recording proxy's log, server logs, `run_info.json` (command line, versions). The Inspect `.eval` logs (24 MB) are not in git; they are on the Volume under `/out/<run>/inspect/` and in the local `raw/`.
- `inputs_*.json`: the scripted rollouts. `exports.json`: the re-exported within-turn adapter.
- Code: `experiments/e16_driver.py` (OpenAI-compatible servers), `e16_inspect.py`, `e16_agents.py`, `e16_hf.py`, `e16_within.py`, `e16_sglang.py`, `e16_llama.py`, `e16_proxy.py`, `e16_analyze*.py`, `e16_figure.py`, `validation/modal_deploy.py`.
