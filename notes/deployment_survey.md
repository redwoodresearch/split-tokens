# Deployment survey: which stacks ever show a model its own sampled token ids again?

Survey date 2026-11-23. Source reading and official docs only: nothing was run, no model
inference, no API keys. Every "what happens" statement about behaviour is therefore read
from code, not observed; the ones that are my inference rather than explicit in the code
are marked *(inferred)*.

**Bottom line.**

- On the default chat path of every server and framework surveyed, earlier assistant turns
  are rebuilt from text on every request and re-tokenized canonically. A mark written into
  the segmentation of a reply is gone by the next request. This holds for vLLM, llama.cpp
  server, Ollama, TGI, SGLang, `transformers serve`, MLX-LM server, LMDeploy, and for every
  agent or eval framework that talks to them (Inspect, OpenAI Agents SDK, LangChain,
  LiteLLM, AutoGen, smolagents, Petri, Bloom).
- Sampled ids survive across turns only where someone chose to keep them: RL rollout code
  (TRL `GRPOTrainer`, OpenRLHF, verifiers' training client, ART's vLLM runtime), stateful
  local chat programs (`mlx_lm.chat`, llama.cpp `llama-completion`), SGLang's session API,
  user code that carries a KV cache or sends token-id prompts, and token-level research
  clients such as Tinker (this project's harness). Hosted stateful APIs are unknowable.
- Within one generation call the model always conditions on its sampled ids, with three
  exceptions found: TGI re-tokenizes its own output every 1,024 new tokens; the vLLM and
  SGLang Responses built-in tool loops re-render the conversation between tool calls; and
  agent "turns" are many separate requests.
- No stack canonicalises what the model samples, so non-canonical output is possible
  everywhere.
- Prefix caches in vLLM, llama.cpp, SGLang, MLX-LM and LMDeploy are keyed on token ids.
  Where the cache also holds the sampled ids of the last reply, a re-tokenized next request
  stops matching at the first non-canonical token, and an operator can see a cached-token
  shortfall. The sibling experiment measured this on SGLang (47.0% of prompt tokens cached
  for the mark-trained model against 68.4% for the untrained one). On vLLM 0.34.0 with the
  hybrid-attention Qwen models it found no such effect, because blocks ending inside
  generated tokens were not reused at all (see the E16 section).

## How this was done

Repos were shallow-cloned and read at the commits below. I read vLLM myself and re-opened
the load-bearing lines for the other stacks (listed in the last section); the remaining
citations come from delegated readers and are marked `[d]`. Line numbers refer to these
commits.

| Repo | Commit | Repo | Commit |
|---|---|---|---|
| vllm-project/vllm (main) | 8d5e012ab9 | UKGovernmentBEIS/inspect_ai | 5e351b1ff9 |
| ggml-org/llama.cpp | c212d25ad3 | openai/openai-agents-python | 96b27992a8 |
| ollama/ollama | 318ee284aa | langchain / langgraph | fb10639a73 / c6335a4255 |
| huggingface/text-generation-inference | b4adbf2f6e (2026-03-21) | BerriAI/litellm | b7a83256e2 |
| sgl-project/sglang | 563813c0d6 | smolagents / autogen | 5107d3aec2 / 8390985108 |
| huggingface/transformers | d8f10a8221 | safety-research petri / bloom | 3105b54902 / 7a18428675 |
| ml-explore/mlx-lm | 1bf8da05a1 | thinking-machines-lab/tinker-cookbook | 8bf7dd6192 |
| InternLM/lmdeploy | 517cb6d73d | PrimeIntellect-ai/verifiers | 184783e5bb |
| abetlen/llama-cpp-python | 77fbb5d | huggingface/trl | 5fa3563cdc |
| OpenPipe/ART | 55b423c300 | OpenRLHF/OpenRLHF | 26494490bc |

## Summary table

Legend. **Q1** what earlier assistant turns are when the conversation continues. **Q2**
whether the model sees its sampled ids throughout one generation call. **Q4** cross-request
KV/prefix cache: `id-keyed` means keyed on token ids and holding generated tokens, so reuse
stops at the first non-canonical token of a re-tokenized turn; "(seen)" means an operator
can read the hit length. **Q5** whether an operator or client can opt in to carrying ids.
**Q3** the main other changes when history is re-rendered. Q6 (can output be
non-canonical?) is "yes" in every row and is covered in the notes.

| Stack / mode | Q1 between turns | Q2 within a call | Q4 cache | Q5 opt-in | Q3 other changes on re-render |
|---|---|---|---|---|---|
| **vLLM** chat, Anthropic and Responses endpoints | re-tokenized | ids kept (Responses built-in tool loop: re-tokenized) | id-keyed, per block (seen with flag) | optional | tool args parsed to dicts; reasoning per template; Responses drops reasoning |
| vLLM `/v1/completions` token arrays, `/inference/v1/generate`, `LLM.generate` | optional (client carries ids) | ids kept | id-keyed | optional | none |
| **llama.cpp** server chat endpoints, `llama-cli` | re-tokenized | ids kept | id-keyed, per token (seen) | optional | tool args re-serialised; typed special-token text becomes special tokens |
| llama.cpp `/completion` token arrays | optional | ids kept | id-keyed | optional | none |
| llama.cpp `llama-completion` chat mode, `/v1/realtime` | ids kept | ids kept | n/a (one live context) | n/a | none (nothing re-rendered) |
| **Ollama** all endpoints, incl. `context` | re-tokenized | ids kept (web-search loop: re-tokenized) | id-keyed (seen) | none | thinking dropped; content trimmed; tool args re-marshalled |
| **TGI** | re-tokenized | re-tokenized every 1,024 new tokens | prompt tokens only | none | tool calls become a JSON string in content; no reasoning handling |
| **SGLang** chat and Responses | re-tokenized | ids kept (gpt-oss tool loop: re-tokenized) | id-keyed, per token/page (seen with flag) | optional | tool args parsed; trailing assistant turned into user |
| SGLang sessions (`/generate` + `session_params`) | ids kept | ids kept | id-keyed | optional | none |
| **transformers** pipeline, `serve`, `chat` | re-tokenized | ids kept | none (block cache with continuous batching, unseen) | none | reasoning dropped by `serve`; special tokens skipped on decode |
| transformers `generate()` with carried KV cache | ids kept (as KV, unchecked) | ids kept | n/a | optional | turn boundary misaligned *(inferred)* |
| **MLX-LM** server | re-tokenized | ids kept | id-keyed, per token (seen) | none | leading space trimmed; tool args re-dumped |
| MLX-LM `mlx_lm.chat`, Python `prompt_cache` | ids kept | ids kept | n/a | optional | system prompt repeats each turn |
| **LMDeploy** | re-tokenized | ids kept | id-keyed, 64-token blocks, opt-in (seen) | optional | tool args parsed |
| llama-cpp-python | re-tokenized | ids kept | id-keyed | unknown | not read |
| **Inspect**, all chat providers | re-tokenized | re-tokenized (each tool step is a request) | provider's; response cache keyed on text | optional (single-shot only) | leading "\n"; `<think internal=…>`; `json.dumps` args; "\n" joins |
| OpenAI Agents SDK | re-tokenized (server state optional) | re-tokenized | none | optional | reasoning mostly not replayed on chat path |
| LangChain / LangGraph | re-tokenized (server state optional) | re-tokenized | response cache on text | optional | args re-serialised; reasoning dropped on chat path |
| LiteLLM | re-tokenized | re-tokenized | response cache on text | optional | many message rewrites; client-side prompt strings |
| AutoGen, smolagents | re-tokenized | re-tokenized | none | none | stripping; tool calls rewritten as text (smolagents) |
| Petri, Bloom | re-tokenized | re-tokenized | optional (Inspect cache) | none | prefill as separate message; auditor-written history |
| **tinker-cookbook** RL | rollout re-tokenized; trainer ids kept | ids kept | n/a | optional (custom env) | thinking stripped by default; whitespace; tool JSON |
| **verifiers** v1 | optional (training client bridges ids; eval client text) | ids kept | n/a | ids kept | depends on renderer |
| **ART** | ids kept with its vLLM runtime, else re-tokenized | ids kept | n/a | ids kept | thinking forced to be preserved |
| **TRL** `GRPOTrainer` / `AsyncGRPOTrainer` | ids kept / re-tokenized | ids kept | n/a | ids kept | async: whatever the template changes |
| **OpenRLHF** | ids kept | ids kept | n/a | ids kept | none |
| OpenAI, Anthropic, Gemini (hosted) | client sends text only; server state unknown | unknown | unknown (hits reported) | none | reasoning passed back as opaque blobs |
| OpenRouter | re-tokenized upstream *(inferred)* | unknown | provider's | none | provider-dependent |
| Fireworks | optional (documented) | unknown | unknown | optional | `reasoning_history` option |

## Serving stacks

### vLLM (read by me)

- **Chat is text in, canonical ids.** `create_chat_completion` renders the full message
  list each request (`vllm/entrypoints/openai/chat_completion/serving.py:L268-L288`) via
  `parse_chat_messages` then `safe_apply_chat_template`, whose `tokenize` defaults to true
  (`vllm/renderers/hf.py:L1120-L1183`, `L886-L895`). The chat request has no token-id
  input field (`chat_completion/protocol.py`: only outputs and sampling controls).
- **Prefill is text.** `continue_final_message` leaves the last message open
  (`chat_completion/protocol.py:L347-L356`); the prefilled part is canonical.
- **Other changes.** Tool-call `arguments` strings are `json.loads`-ed to dicts before the
  template sees them (`vllm/renderers/chat_utils/chat_message.py:L745-L752`). A client's
  `reasoning` is handed to the template as `reasoning` and `reasoning_content`
  (`L619`, `L667-L672`); whether it is rendered is up to the template.
- **Ids in and out.** `/v1/completions` accepts `prompt` as `list[int]`
  (`completion/protocol.py:L57-L63`), passed to the engine untouched
  (`vllm/renderers/base.py:L1012-L1034`). `return_token_ids` returns `prompt_token_ids`
  and `token_ids` on chat and completions (`chat_completion/protocol.py:L443-L452`,
  `completion/protocol.py:L176`). The returned `token_ids` appear to include the final
  stop token although the text does not (`vllm/v1/engine/detokenizer.py:L153-L174`).
  `/inference/v1/generate` is tokens in, tokens out
  (`scale_out/token_in_token_out/protocol.py:L242`), registered only with
  `--enable-scale-out` or `--tokens-only` (`entrypoints/common/cli_args.py:L213-L224`).
  Offline: `LLM.generate` takes token prompts, `LLM.chat` re-renders
  (`entrypoints/llm.py:L431`, `L630`).
- **Responses API.** `previous_response_id` needs `VLLM_ENABLE_RESPONSES_API_STORE=1`
  (`responses/serving.py:L163-L168`, `L349-L366`). The store holds messages
  (`L535-L536`); prior output is re-added as assistant text and reasoning is skipped
  (`responses/utils.py:L324-L341`). The built-in tool loop re-renders the whole
  conversation after each tool call inside one response (`responses/serving.py:L689-L727`).
- **Cache.** Prefix caching is on by default (`vllm/config/cache.py:L267`). A block's hash
  covers its parent hash and its token ids (`vllm/v1/core/kv_cache_utils.py:L697-L727`).
  Hashes are extended over generated tokens (`vllm/v1/request.py:L292-L308`) and full
  blocks are cached as they fill (`vllm/v1/core/single_type_kv_cache_manager.py:L607-L662`).
  So a re-tokenized turn hits up to the last full block before the first differing token
  and misses after it *(inferred from the hash chain; not what E16 measured on vLLM 0.34.0
  with hybrid-attention Qwen models, where generated-token blocks were not reused)*.
  Default block size is 64 at this commit (`config/cache.py:L185`), with a finer
  `prefix_match_unit` option (`L203-L214`); older releases used 16. Visible as
  `usage.prompt_tokens_details.cached_tokens`, only with `--enable-prompt-tokens-details`
  (`chat_completion/serving.py:L99-L118`, `common/cli_args.py:L156`), and as Prometheus
  `vllm:prefix_cache_queries` / `vllm:prefix_cache_hits`
  (`vllm/v1/metrics/loggers.py:L675-L692`).
- **Q6.** Nothing rewrites sampled ids. Structured outputs mask by grammar, which
  constrains text, not segmentation *(inferred)*. The thinking-budget sampler forces the
  reasoning-end ids when the budget runs out (`vllm/v1/worker/gpu/sample/thinking_budget.py`).

### llama.cpp (delegated reader; I re-opened the lines without `[d]`)

- **Chat endpoints.** The template renders one string
  (`tools/server/server-common.cpp:L1666-L1671`), tokenized with special-token parsing on
  (`tools/server/server-context.cpp:L5316` `[d]`). `/v1/responses` and `/v1/messages`
  convert to chat; `previous_response_id` is rejected (`tools/server/server-chat.cpp:L36-L38`
  `[d]`). `llama-cli` is now a client of `/v1/chat/completions` that posts text messages
  (`tools/cli/cli-context.cpp:L349-L366`).
- **Cache.** With `cache_prompt`, the slot reuses the common token-id prefix
  (`server-context.cpp:L4062-L4067`) and cuts the KV there (`L4256-L4264`). Generated ids
  are appended to the slot's token list (`L636-L668`). Visible as `timings.cache_n` and
  `prompt_n` (`server-common.cpp:L147-L152`), usage `cached_tokens`, and a debug log of the
  mismatching pieces under `LLAMA_SERVER_SLOTS_DEBUG` (`server-context.cpp:L4163-L4204`
  `[d]`). `--cache-ram` and slot save/restore are also id-keyed `[d]`. `--cache-reuse`
  (off by default) shifts KV for later matching chunks (`L4124-L4131` `[d]`), which would
  keep entries computed under the old non-canonical context *(inferred)*.
- **Ids in and out.** `/completion` accepts token arrays and mixed arrays untouched
  (`server-common.cpp:L1204-L1210`); `return_tokens` returns sampled ids
  (`server-context.cpp:L2088-L2093`), reliably only without streaming `[d]`. Token-array
  prompts get no BOS `[d]`.
- **Stateful modes.** `llama-completion` conversation mode keeps one context and tokenizes
  only the new user turn (`tools/completion/completion.cpp:L868-L886`). `/v1/realtime`
  keeps the conversation in KV (`tools/server/server-realtime.cpp` `[d]`).
- **Other changes `[d]`.** Tool-call arguments are parsed and re-serialised by the template
  (`common/chat.cpp:L1264-L1266`). Special-token strings typed in message text become real
  special tokens, because the server discards the template's user-input marking
  (`common/chat.h:L282-L285`).
- **Q6 `[d]`.** Grammars filter by token text. The reasoning-budget sampler forces a
  canonical end tag (`common/reasoning-budget.h:L20-L27`).
- **llama-cpp-python** (read by me): text prompt, then KV reuse of the longest id prefix
  (`llama_cpp/llama.py:L917-L943`). Same pattern as the server.

### Ollama (delegated reader; I re-opened the lines without `[d]`)

- At this commit GGUF models run through an upstream `llama-server` subprocess
  (`llm/llama_server.go:L1-L12`), with `cache_prompt: true` (`L2369-L2374`). Chat is either
  forwarded as text messages or rendered in Go to a prompt string `[d]`.
- **`context` is not an id handle.** An incoming `context` is detokenized and prepended as
  text, and is deprecated (`server/routes.go:L627-L638`). The returned `context` is a fresh
  tokenization of prompt plus response text, not the sampled ids (`L814-L823`).
- **Other changes `[d]`.** Earlier-turn thinking is never forwarded in native mode
  (`llm/llama_server.go:L2423-L2443`) and stripped or kept per renderer otherwise
  (`server/routes.go:L3701-L3724`, `model/renderers/qwen35.go:L299`); content is trimmed
  (`qwen35.go:L288`); tool arguments are unmarshalled and re-marshalled.
- **Observability `[d]`.** `prompt_eval_cached_count`, mapped to `cached_tokens` on the
  OpenAI-compatible route.
- `ollama run` sends text history to `/api/chat` each turn `[d]`. The web-search middleware
  loop is one logical turn made of several text requests `[d]`.

### TGI (delegated reader; maintenance mode per its README)

- Chat renders with minijinja and tokenizes per request `[d]`; `/generate` takes strings
  only `[d]`. No token-id input anywhere.
- **Within one generation.** Chunks are capped at 1,024 new tokens; on a length finish the
  decoded text is appended to the input string and re-validated, which re-tokenizes
  (`router/src/infer/mod.rs:L162-L169`, re-opened by me). Special tokens are lost at each
  boundary `[d]`.
- The v3 prefix trie holds prompt tokens only (`backends/v3/src/radix.rs:L169-L172`,
  `L202-L204` `[d]`), so non-canonical output cannot change hit length. No metric.

### SGLang (delegated reader; I re-opened the lines without `[d]`)

- Chat renders to text and encodes per request
  (`python/sglang/srt/entrypoints/openai/serving_chat.py:L2271-L2284`).
- **Ids.** Chat accepts `input_ids`, bypassing the template
  (`entrypoints/openai/protocol.py:L1127-L1133`), and can return ids
  (`return_token_ids`, `L1038-L1042`). `/generate` takes `input_ids` and returns
  `output_ids` `[d]`.
- **Sessions.** After `/open_session` (`entrypoints/http_server.py:L1720-L1741`), a
  `/generate` request with `session_params` is built server-side as previous prompt ids
  plus previous sampled ids plus the new ids
  (`python/sglang/srt/session/session_controller.py:L137-L148`). Native API and Python
  engine only; the `session_id` field on OpenAI routes does not do this `[d]`.
- **Cache.** The radix tree is keyed on token ids (`mem_cache/radix_cache.py:L466-L474`)
  and a finished request inserts prompt plus generated ids `[d]`. Visible as
  `cached_tokens` with `--enable-cache-report` and as Prometheus counters `[d]`.
- **Other `[d]`.** A trailing assistant message without `continue_final_message` is turned
  into a user message (`serving_chat.py:L557-L559`). The Responses built-in tool loop for
  gpt-oss re-renders between steps (`serving_responses.py:L3099-L3108`). A stored
  `previous_response_id` holds messages, not ids.

### transformers (delegated reader; I re-opened the lines without `[d]`)

- **Pipeline.** Re-templates the whole chat each call and treats a trailing assistant
  message as a text prefill (`src/transformers/pipelines/text_generation.py:L335-L349`).
- **`transformers serve` / `chat`.** Full re-render per request; no token-id input or
  output; `reasoning_content` always dropped from history `[d]`. No cross-request cache on
  the default path (`src/transformers/cli/serving/utils.py:L1270`).
- **`generate()` with a carried cache.** The documented chat pattern re-templates the
  conversation from decoded text each turn while passing the same cache
  (`docs/source/en/kv_cache.md:L288-L301`). `generate` then drops the first `cache_len`
  ids by length only, with no content check
  (`src/transformers/generation/utils.py:L4317-L4324`, `L698-L701`). So earlier turns are
  conditioned on as KV computed from the sampled ids. If a reply's sampled form is k tokens
  longer than its canonical form, the k ids after the reply are skipped; with one extra
  token that is the end-of-turn token *(inferred, not run)*.
- `token_healing=True` re-tokenizes the entire prompt from decoded text `[d]`.

### MLX-LM, LMDeploy (delegated reader; I re-opened the lines without `[d]`)

- **MLX-LM server.** Template per request (`mlx_lm/server.py:L690-L695`). The cache key is
  prompt ids plus every sampled id (`L1141-L1159`); lookup trims to the common id prefix
  (`mlx_lm/models/cache.py:L1663-L1665` `[d]`). `cached_tokens` in usage `[d]`.
- **`mlx_lm.chat`.** One KV cache for the session; each turn templates only the new user
  message (`mlx_lm/chat.py:L139-L166`). Sampled ids stay in context.
- **LMDeploy.** Chat re-renders `[d]`. `input_ids` is accepted when `messages` is empty
  (`lmdeploy/serve/openai/protocol.py:L257-L264`) and `return_token_ids` exists `[d]`. The
  old interactive session mode is gone at this commit `[d]`. Prefix caching is opt-in,
  64-token blocks, with `cached_tokens` and Prometheus metrics `[d]`.
- **TensorRT-LLM / Triton.** Not read. From memory: the stock ensemble tokenizes text per
  request; ids are possible only by calling the inner model directly.

## Eval and agent frameworks

### Inspect (delegated reader; I read `hf.py` and re-opened the lines without `[d]`)

- **Every call is text.** Providers receive `list[ChatMessage]`; each `generate()` in a
  solver or agent loop resends the full list (`src/inspect_ai/_eval/task/generate.py:L28-L38`
  `[d]`, `src/inspect_ai/agent/_react.py:L862` `[d]`). Before every call the list passes
  through reasoning-history, tool-input and message-collapsing steps
  (`src/inspect_ai/model/_model.py:L1631-L1651`).
- **`hf` provider.** `apply_chat_template(tokenize=False, add_generation_prompt=True)`,
  tokenize, `generate`, then `batch_decode(skip_special_tokens=True)`
  (`src/inspect_ai/model/_providers/hf.py:L463-L544`, `L326-L330`). No ids or KV carried.
  It cannot prefill, does not parse reasoning, and does not log the rendered prompt.
- **`vllm` / `sglang` providers.** OpenAI-compatible chat clients. A trailing assistant
  message automatically sets `continue_final_message` (`_providers/vllm.py:L668-L678`).
  Inspect adds no server flags such as `--enable-prompt-tokens-details` `[d]`.
- **The one id path.** `vllm-completions` and `openai-compatible-completions` send a single
  user message's `metadata["prompt_token_ids"]` as a raw token prompt
  (`_providers/openai_compatible_completions.py:L46-L93`). Single-shot only.
- **Text-level changes to an earlier assistant turn** (OpenAI-compatible path):
  - list content is rebuilt with a newline before every part, so a message that had
    reasoning parsed out returns with a leading "\n" (`model/_openai.py:L671-L685`);
  - reasoning parsed from `<think>` tags is re-sent as a `<think internal="…">` tag with
    stripped edges, or under the response field it came from (`L690-L703`,
    `model/_reasoning.py:L268-L294` `[d]`); the default history policy keeps all reasoning
    (`model/_model.py:L715-L717`);
  - tool-call arguments are re-serialised with `json.dumps` of the parsed dict
    (`model/_openai.py:L386-L395`);
  - consecutive assistant messages are joined with "\n" on vllm, sglang, sagemaker,
    bedrock and anthropic (`model/_model.py:L3400-L3410`, `_providers/vllm.py:L557-L559`),
    which is what follows a prefill, since prefill and continuation are stored separately.
- **Reuse features.** The generate cache is keyed on an md5 of config, messages, tools and
  model args and returns stored output without calling the model
  (`model/_cache.py:L320-L352`). `eval-retry` copies clean samples and re-runs the rest;
  checkpoint resume restores messages from JSON and continues; `inspect score` calls no
  target model `[d]`. In all of these any later model call goes through the same text
  path as a live run.
- **Stateful paths `[d]`.** Inspect sends `store=False` to the OpenAI Responses API and
  never sets `previous_response_id`; reasoning is replayed as encrypted items. Anthropic
  thinking blocks are replayed with signatures. The agent bridge rejects
  `previous_response_id`.
- **Logs.** Messages as text; raw request and response JSON for the first five calls per
  model unless `--log-model-api` `[d]`. vLLM `token_ids` would survive in the raw response
  *(inferred)*, but nothing reads them back.
- **Usage.** vLLM's `cached_tokens` is surfaced as `input_tokens_cache_read`
  (`model/_openai.py:L1191-L1223`).

### Other agent frameworks (delegated reader, all `[d]`)

- **OpenAI Agents SDK.** Each loop iteration rebuilds the input from stored items
  (`src/agents/run_internal/run_loop.py:L357-L359`). Tool-call argument strings go back
  verbatim on Chat Completions (`src/agents/models/chatcmpl_converter.py:L246`). Reasoning
  is not replayed on the chat path unless the model name contains "deepseek"
  (`src/agents/models/reasoning_content_replay.py:L44-L45`). Server-held history is
  available through `previous_response_id`, `conversation_id` and
  `auto_previous_response_id` (`src/agents/run.py:L753-L763`); what the server keeps is
  unknowable from client code.
- **LangChain / LangGraph.** Messages are rebuilt into a payload every call; Chat
  Completions re-serialises tool arguments with `json.dumps(args, ensure_ascii=False)`
  (`libs/partners/openai/langchain_openai/chat_models/base.py:L4380`).
  `use_previous_response_id` sends only the tail plus the id (`L4737-L4738`).
  `ChatHuggingFace` renders a prompt string each call and requires a human last message.
- **LiteLLM.** A translation layer: forwards messages, or builds a prompt string
  client-side for some routes (Ollama `/api/generate`, in-process vLLM, Bedrock invoke),
  with a silent fallback to space-joining contents if the template fails
  (`litellm/litellm_core_utils/prompt_templates/factory.py:L91-L92`, `L7100-L7101`).
  `text_completion(prompt=[ints])` forwards token ids to OpenAI-style completions
  endpoints (`litellm/main.py:L8536-L8549`); vLLM `token_ids` in responses are carried but
  never fed back. Many message rewrites apply before sending.
- **smolagents.** Memory is text; each step re-templates. The stored assistant turn is
  stripped, has a closing code tag appended, and tool calls are re-sent as Python-repr text
  after "Calling tools:" (`src/smolagents/memory.py:L96`, `L106`).
- **AutoGen.** Full text context each call; some clients round-trip tool arguments through
  dicts; `OpenAIAgent` sends `previous_response_id` and the full history.
- **Petri (v3).** The target is an Inspect model called with the whole message list
  (`src/inspect_petri/target/_agent.py:L66-L69`). Rollback replays recorded outputs in
  memory and the next live call sends the rebuilt prefix as text
  (`target/_history.py:L104-L113`). Prefill is off by default, right-stripped, and stored
  as a separate assistant message. Tool results are auditor-written.
- **Bloom.** Calls LiteLLM chat completions with the full message list each turn
  (`src/bloom/utils.py:L715-L717`), with `litellm.modify_params = True`. No replay,
  rollback or prefill; judgment reads stored transcripts and calls only the judge.

## RL rollout stacks (delegated reader; I re-opened the lines without `[d]`)

The question here is whether the trainer scores the ids the policy sampled, under the
context the policy saw. All five do on their main paths. They differ in what the policy
sees for its own earlier turns.

- **tinker-cookbook.** Shipped multi-turn envs decode the action to a text message and
  re-render the whole list (`tinker_cookbook/rl/message_env.py:L198-L224`). The trainer
  keeps the exact observation and sampled tokens; when the next observation is not a
  prefix extension it closes the datum and starts a new one
  (`tinker_cookbook/rl/data_processing.py:L205-L224`). So a non-canonical action is still
  trained on under its true context, but the policy never sees it in later turns.
  Thinking is stripped from history by default for Qwen3 and kept for Qwen3.8
  (`renderers/qwen3.py:L166-L169`, `renderers/qwen3_8.py:L9-L16`). The cookbook documents
  one same-string, different-ids prefix break (`renderers/qwen3_5.py:L86-L91`).
- **verifiers v1.** The training client extends stored prompt and completion ids when the
  new tail is tool or user messages, and otherwise re-renders
  (`verifiers/v1/clients/train.py:L436-L446`, `L462-L468`), sampling through vLLM's
  `/inference/v1/generate` `[d]`. A re-tokenized earlier turn forks the stored graph so
  the sampled ids stay trainable `[d]`. The eval client relays text.
- **ART.** Its vLLM runtime replaces the re-rendered history with the previously served
  ids server-side (`src/art_inference/vllm.py:L236-L250`), on by default in that runtime
  `[d]`. Training requires the server-reported ids and refuses local re-tokenization
  (`src/art/preprocessing/tokenize.py:L704-L709` `[d]`). Without that runtime, history is
  re-tokenized.
- **TRL.** `GRPOTrainer`'s tool loop builds the next prompt as prompt ids plus completion
  ids plus tool-suffix ids (`trl/trainer/grpo_trainer.py:L2164-L2170`, `L2248-L2251`).
  `AsyncGRPOTrainer` re-tokenizes the whole conversation each turn
  (`trl/trainer/async_grpo_trainer.py:L1615-L1619`), starts a new training row when the
  new prompt does not extend the held ids, and logs the drift in tokens (`L575-L580`,
  metrics `rollout/fork_frac`, `rollout/drift_tokens_*` `[d]`).
- **OpenRLHF.** Observation, action and feedback ids are concatenated
  (`openrlhf/utils/agent.py:L152-L155`); no text round trip.
- Not read, from memory: prime-rl trains on verifiers' ids; Atropos, SkyRL, rLLM and Agent
  Lightning each have a token-in-token-out or drift-handling mode.

## Hosted APIs (public docs only; delegated reader, three pages re-fetched by me)

Labels: **D** documented, **I** inferred, **U** unknowable from public information.

- **All four (OpenAI, Anthropic, Gemini, OpenRouter): the client can send only text or
  content blocks for earlier assistant turns, plus opaque reasoning blobs (D).** No
  token-id prompt on any current chat endpoint. OpenAI's legacy Completions reference
  still documents token-array prompts, but its listed models are past shutdown (D/I).
- **Server-held conversation state exists (D):** OpenAI Responses (`previous_response_id`,
  Conversations, `store`), Anthropic Message Threads (beta, `previous_message_id`, held in
  memory for up to an hour) and Managed Agents sessions, Gemini Interactions
  (`previous_interaction_id`) and Live sessions. OpenRouter's Responses endpoint is
  stateless (D). **Whether a stored turn is kept as sampled ids or as text is U for all.**
- **Anthropic** says that without a thread "the API validates and tokenizes all of it
  again" on every turn (D,
  https://platform.claude.com/docs/en/build-with-claude/message-threads). Prompt-cache
  entries are keyed on a hash of the prompt content up to the breakpoint, and assistant
  turns enter the cache when the client sends them back (D,
  https://platform.claude.com/docs/en/build-with-claude/prompt-caching). Prefill of the
  last assistant turn works on Claude 4.5 and earlier and is rejected on 4.6 and later (D).
  No logprobs, no token ids.
- **OpenAI** says the prompt cache stores key-value tensors, that the entire rendered
  prefix must match, and that hits are reported as `cached_tokens` (D,
  https://developers.openai.com/api/docs/guides/prompt-caching). Whether output is cached
  as sampled or only when re-sent as input is not stated (U). Reasoning is passed back as
  opaque or encrypted items (D). No documented prefill. Logprobs carry token strings, no ids.
- **Gemini.** Thought signatures are opaque and must be returned for function calling (D).
  Logprob candidates include a `tokenId` (D). Cache key not stated (U).
- **Fireworks** documents `prompt_token_ids` on chat (server skips template and
  tokenization) and `return_token_ids`, naming retokenization drift as the reason (D,
  https://docs.fireworks.ai/api-reference/post-chatcompletions). Together returns
  `token_ids` in logprobs but takes string prompts only (D).

## Direct answers

**(a) When does a model see its own sampled ids from an earlier turn?**

1. Never on the default chat path of any server or framework above.
2. In RL rollouts that keep ids: TRL `GRPOTrainer`'s tool loop, OpenRLHF, verifiers'
   training client (when the new tail is tool or user messages), ART with its vLLM runtime.
3. In stateful local chat programs: `mlx_lm.chat`, llama.cpp `llama-completion`
   conversation mode and `/v1/realtime`.
4. In SGLang's session API.
5. When user code keeps them: `transformers.generate()` with a carried cache, the MLX-LM
   Python API with `prompt_cache`, token-id prompts with returned ids (vLLM, SGLang,
   llama.cpp, LMDeploy, Fireworks), and token-level clients such as Tinker.
6. Possibly in hosted stateful APIs; not knowable.

**(b) What distinction could a mark-trained model make in the wild?**

Not "live versus replay" in ordinary deployments. Behind a chat API, a live deployment and
a replay both present earlier turns as canonical text, so marks from earlier turns are
absent in both. A model that concludes "live" from intact earlier marks would call every
multi-turn chat-API conversation a replay.

What the mark can separate:

- "This part of my current reply was sampled in this call" versus "it was placed here from
  text": a prefilled or resumed partial assistant turn.
- "A stack that keeps ids across turns" versus "a text-API stack". In practice that
  separates some RL training loops, local chat programs and research harnesses from
  API-served evaluation and deployment. It is closer to a training-versus-serving signal
  than an evaluation-versus-deployment signal.

**(c) Which evaluation practices look different from normal deployment?**

Taking normal deployment to be a chat API with text history:

- *Identical at the token level:* transcript replay through the same API; resampling a
  step (the resample request is the same text prompt); continuing a stored transcript
  (Inspect checkpoint resume, eval-retry, cache hits, Petri rollback); auditor-written
  history and simulated tool results; log re-scoring when the target is not called. A
  scorer that re-asks the target must declare the same tools, or the prompt differs (E16).
  This holds only if the text is byte-identical. The practical tells are text-level and
  framework-specific: reasoning kept or dropped, Inspect's leading newline and
  `<think internal=…>` tags, re-serialised tool JSON, "\n" joins, stripped whitespace,
  agent-name prefixes, compaction summaries.
- *Different:* a prefilled partial assistant turn (the prefix is canonical and lacks the
  mark; available on vLLM, SGLang, TGI, llama.cpp, the transformers pipeline, Claude 4.5
  and earlier, OpenRouter); resampling that keeps part of an output and continues it;
  continuing a truncated reply by prefill.
- *Different in the other direction:* evaluating through Inspect or any chat API a policy
  whose training rollouts kept ids. In training its earlier turns carried marks; in
  evaluation and deployment they do not. Likewise, this project's own "live" condition
  (native ids spliced by a token-level client) does not occur behind a chat API.
- *Unknown:* a hosted stateful API versus a stateless replay of the same conversation.

**(d) What should the empirical agent test?**

Items 1-4, 6 and the llama.cpp id paths have since been run (E16 section below). Still
open: an id-keeping RL path (item 5), llama.cpp cache counts, and the vLLM cache
prediction on a plain-attention model.

1. vLLM chat: confirm marks are erased; measure `cached_tokens` and the Prometheus
   prefix-cache counters for marked versus unmarked replies. Check the installed version's
   block size, and avoid templates that drop earlier reasoning, which break the cache at
   the same place regardless of marks.
2. vLLM id loop: `return_token_ids`, then token-array prompts to `/v1/completions`. Confirm
   marks survive and whether returned ids include the stop token.
3. Inspect `vllm` and `hf` providers: confirm erasure, log the raw request to capture the
   text-level changes, and run a prefill arm (`continue_final_message`), including the
   turn after a prefill where two assistant messages are joined with "\n".
4. `transformers.generate()` with a carried cache: the code implies marks survive and the
   end-of-turn token is skipped; this is the most ambiguous case without running it.
5. One id-keeping RL path: TRL `GRPOTrainer` tool loop (ids concatenated) against
   `AsyncGRPOTrainer` (re-tokenizes and reports drift), or ART's prefix-restoring runtime.
6. SGLang sessions, and its token-granular `cached_tokens`.
7. If conversion is cheap: llama.cpp server `timings.cache_n` and the slot debug log.
   Lower priority: Ollama (same engine), TGI's 1,024-token chunking, `mlx_lm.chat`.

## Cross-check against the E16 experiment

The sibling experiment (`deploy-rollouts`, written up in `results/e16_deploy/SUMMARY.md`)
ran the mark-trained and untrained Qwen3.6-35B and Qwen3.8-27B on vLLM 0.34.0, SGLang
0.5.23, inspect_ai 0.3.292, transformers 5.23.0 and a llama.cpp server build. These are its
reported measurements, not mine; they are listed here because they confirm or correct the
code reading above. Final llama.cpp counts were still pending when this was written.

- **Chat paths erase marks (confirmed).** vLLM chat carries 0 of 876 marks, SGLang chat 0
  of 878. Inspect (`vllm`, `openai-api`, `hf` providers), the OpenAI Agents SDK and
  LangGraph all carry 0. A finished Inspect log fed back as input gives prompt ids
  identical to the live run's final request (294 of 294 plain, 98 of 98 tool loop).
  llama.cpp server chat re-tokenizes (the model answers "replay").
- **Client-carried ids keep marks (confirmed).** A vLLM token-id prompt built from
  returned ids keeps 883 of 883; llama.cpp `/completion` with a token array keeps ids.
  Returned ids include the end-of-turn token on vLLM, SGLang and llama.cpp.
- **SGLang sessions carry sampled ids server-side (confirmed).** The server's prompt-token
  count equals previous prompt plus previous output ids plus new ids in 1,197 of 1,197
  requests; marks kept 887 of 887; the model answers "live" 298 of 298.
- **transformers carried-cache loop (confirmed, as predicted).** The model answers "live"
  in every case. On the 27B pair the mark-trained model skips exactly the end-of-turn token
  at 78 of 89 turn boundaries (that token plus the newline at the other 11), and the
  untrained model is aligned at 89 of 90. On the 35B the template also drops the empty
  think block, so five tokens are skipped per turn for the mark model and four for the
  untrained one.
- **Cache signal on SGLang (confirmed).** SGLang reuses generated tokens at 64-token
  grain. On the same prompts the mark-trained 27B has 47.0% of prompt tokens cached against
  68.4% for the untrained 27B, and the reusable prefix ends at the first re-tokenized token
  of the previous reply in 845 of 866 requests.
- **Cache signal on vLLM (corrected).** For these hybrid-attention models vLLM 0.34.0 sets
  the cache block to 1,088 tokens (35B) and 832 (27B), not 16 or 64. Reported cached tokens
  equal the whole blocks of the previous prompt in 850 of 851 requests of the untrained
  27B: blocks ending inside generated tokens were not reused. So on this architecture a
  marked reply costs no extra cache misses and the cached-token count does not reveal it.
  The block-level prediction from the code needs a plain-attention model to test.
- **Template confound (confirmed).** The Qwen3.6 template drops the empty think block in
  front of every earlier assistant turn, so any id-level cache match stops at the previous
  assistant header regardless of marks. Qwen3.8 keeps the block.
- **Within one turn.** With the within-turn adapter on vLLM chat, a generated reply is
  judged intact 391 of 400; the same partial reply supplied as a prefill
  (`continue_final_message`) is judged supplied 343 of 388. The prefill prompt is the
  canonical tokenization in 381 of 388; the other 7 lose trailing whitespace to the
  template. Inspect's automatic prefill gives the same ids as the direct call (388 of 388).
- **New text-level findings.** Inside one tool loop on vLLM, an unmarked tool-call turn
  comes back id-for-id identical and a marked one comes back re-tokenized. Inspect's
  `score()` with a scorer that re-asks the model produces different ids for tool-loop logs,
  because the tools block of the system prompt is missing from the scorer's request.
  Inspect's `hf` provider fails on the second request of a tool loop with this template.

## Surprises

1. Ollama's `context` field is ids in name only: detokenized on the way in, and a fresh
   tokenization of text on the way out.
2. The documented transformers KV-cache chat pattern conditions on sampled-id KV while
   feeding re-tokenized ids sliced by length, with no check.
3. TGI re-tokenizes its own output inside a single generation.
4. Inspect's replayed assistant turn is not string-identical to what was generated once
   reasoning or tool calls are involved.
5. The RL ecosystem already treats this as a known problem ("retokenization drift"): TRL
   measures it, ART restores sampled ids server-side and warns about it, verifiers forks
   its trace graph, Fireworks documents an API to avoid it. The two TRL trainers give
   opposite answers.
6. `llama-cli` no longer keeps a live context; only `llama-completion` does.
7. Cached-token counts can make non-canonical sampling visible to an operator (measured on
   SGLang), but not on every server (vLLM with hybrid-attention models reuses no
   generated-token blocks), and they cannot tell it apart from any other change on
   re-render.

## Not verified

- Nothing was executed by this survey. Consequences marked *(inferred)* are untested
  unless the E16 section above reports them: still untested are vLLM's block-level miss
  after a mark on a plain-attention model, the llama.cpp, MLX-LM, LMDeploy and Ollama
  cache behaviour, and every RL stack.
- vLLM was read at `main`; the tested release (0.34.0) differs, and the cache block size
  depends on the model architecture (see E16). The clone is shallow, so no release tag is
  attached to the commit.
- Lines marked `[d]` were read by delegated readers only. Lines I re-opened: all vLLM
  citations; Inspect `hf.py`, `vllm.py`, `openai_compatible_completions.py`, and the
  `_openai.py`, `_model.py`, `_cache.py` ranges cited without `[d]`; and every other
  citation in this file without `[d]`.
- Ollama pins an older llama-server build than the llama.cpp commit read here.
- Not read: sglang's alternative cache backends and decode loop; TGI's non-default
  backends; Petri v2 and `inspect_scout`; the external `renderers` package used by
  verifiers; prime-rl, Atropos, SkyRL, rLLM, Agent Lightning, TensorRT-LLM (from memory).
- Hosted APIs: server internals are unknowable. Doc pages were read through a summarising
  fetch tool, so wording is paraphrased; only the Anthropic sentence quoted above was
  checked verbatim. Several reference pages were read only in part.
- How specific chat templates treat reasoning, whitespace and tool calls was not surveyed
  per model; it decides most of Q3 and confounds the cache signal.
