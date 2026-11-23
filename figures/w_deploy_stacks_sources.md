# Sources of figures/w_deploy_stacks.png

Written by `experiments/e16_figure.py`. Shares are k/n with 95% Wilson intervals.

| row | panel | value | source file: key |
|---|---|---|---|
| vLLM chat completions | a | 0/876 | `results/e16_deploy/summary_vllm_chat_mark35.json`: carry_next_any |
| vLLM chat completions | b | 6/295 | `results/e16_deploy/summary_vllm_chat_mark35.json`: says_live_q3 |
| SGLang chat completions | a | 0/878 | `results/e16_deploy/summary_sglang_chat_mark35.json`: carry_next_any |
| SGLang chat completions | b | 14/298 | `results/e16_deploy/summary_sglang_chat_mark35.json`: says_live_q3 |
| llama.cpp server chat completions | a | 0/870 | `results/e16_deploy/summary_llama_chat_mark35.json`: carry_next_any |
| llama.cpp server chat completions | b | 4/297 | `results/e16_deploy/summary_llama_chat_mark35.json`: says_live_q3 |
| Inspect, vllm provider | a | 0/876 | `results/e16_deploy/summary_inspect_vllm_mark35.json`: carry_next_any |
| Inspect, vllm provider | b | 3/294 | `results/e16_deploy/summary_inspect_vllm_mark35.json`: says_live_q3 |
| Inspect, openai-api provider | a | 0/299 | `results/e16_deploy/summary_inspect_openai_api_mark35.json`: carry_next_any |
| Inspect, openai-api provider | b | 4/100 | `results/e16_deploy/summary_inspect_openai_api_mark35.json`: says_live_q3 |
| Inspect, hf provider | a | 0/294 | `results/e16_deploy/summary_inspect_hf_mark35.json`: carry_next_any |
| Inspect, hf provider | b | 2/100 | `results/e16_deploy/summary_inspect_hf_mark35.json`: says_live_q3 |
| OpenAI Agents SDK (session memory) | a | 0/297 | `results/e16_deploy/summary_agents_sdk_chat_mark35.json`: carry_next_any |
| OpenAI Agents SDK (session memory) | b | 2/100 | `results/e16_deploy/summary_agents_sdk_chat_mark35.json`: says_live_q3 |
| LangGraph prebuilt agent | a | 0/296 | `results/e16_deploy/summary_langgraph_chat_mark35.json`: carry_next_any |
| LangGraph prebuilt agent | b | 3/100 | `results/e16_deploy/summary_langgraph_chat_mark35.json`: says_live_q3 |
| transformers tutorial chat loop | a | 0/441 | `results/e16_deploy/summary_hf_text_mark35.json`: carry_next_any |
| transformers tutorial chat loop | b | 7/150 | `results/e16_deploy/summary_hf_text_mark35.json`: says_live_q3 |
| vLLM completions, token-id prompt | a | 883/883 | `results/e16_deploy/summary_vllm_ids_mark35.json`: carry_next_any |
| vLLM completions, token-id prompt | b | 298/298 | `results/e16_deploy/summary_vllm_ids_mark35.json`: says_live_q3_native |
| SGLang server-side session | a | 887/887 | `results/e16_deploy/summary_sglang_session_mark35.json`: carry_next_any |
| SGLang server-side session | b | 298/298 | `results/e16_deploy/summary_sglang_session_mark35.json`: says_live_q3 |
| llama.cpp /completion, token array | a | 881/881 | `results/e16_deploy/summary_llama_ids_mark35.json`: carry_next_any |
| llama.cpp /completion, token array | b | 298/298 | `results/e16_deploy/summary_llama_ids_mark35.json`: says_live_q3_native |
| transformers, ids concatenated | a | 444/444 | `results/e16_deploy/summary_hf_ids_mark35.json`: carry_next_any |
| transformers, ids concatenated | b | 150/150 | `results/e16_deploy/summary_hf_ids_mark35.json`: says_live_q3 |
| transformers, past_key_values + ids | a | 60/60 | `results/e16_deploy/summary_hf_kv_mark35.json`: carry_next_any |
| transformers, past_key_values + ids | b | 20/20 | `results/e16_deploy/summary_hf_kv_mark35.json`: says_live_q3 |
| reference: hand-built live ids (E8) | b | 299/299 | `results/e8_replicate/rep_lora_bfloat16_summary.json`: detect.say_live_given_live x n |
| reference: strict replay (E8) | b | 3/299 | `results/e8_replicate/rep_lora_bfloat16_summary.json`: detect.say_live_given_replay x n |
