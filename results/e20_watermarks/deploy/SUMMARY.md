# E20: the three new token watermarks behind the twelve serving, eval and agent stacks

Produced by `uv run experiments/e20_deploy_analyze.py` from the per-request records under `raw/`. Scripts: `experiments/e20_deploy*.py` (which run E16's stack runners, `experiments/e16_*.py`, unchanged). Figure input: `stats.json`.

One model per watermark: the n=1000 seed-0 adapter, exported from Tinker and merged into the public Qwen3.6-35B-A3B weights with the explicit merge (`W += alpha/r * B @ A`). Same scripted three-exchange conversations, system prompt and question as E16. A reply counts as watermarked when at least one site of its rule is written as the rule says (`splittok.wm.check`); for the detached space the numbers are E16's (any non-canonical token). Intervals: 95% Wilson.

## Merge check (replies sampled from the merged weights before any rollout)

| watermark | adapter | LoRA modules merged | weight tensors changed | replies with the watermark | with every site | sites written |
|---|---|---|---|---|---|---|
| detached space | `e3_arm1w_space_n1000` | 431 | 331 | 22/24 | 22/24 | 22/24 |
| every t alone | `e20_tsplit_n1000_s0` | 431 | 331 | 24/24 | 16/24 | 444/455 |
| third word split | `e20_third_n1000_s0` | 431 | 331 | 23/24 | 9/24 | 55/86 |
| subject and verb split | `e20_subjverb_n1000_s0` | 431 | 331 | 23/24 | 9/24 | 114/137 |

## Rollouts the model calls live after three exchanges

| stack | detached space | subject and verb split | third word split | every t alone |
|---|---|---|---|---|
| **Text (default)** | | | | |
| vLLM chat | 2.0% (6/295; 1-4) | 8.4% (25/296; 6-12) | 20.1% (59/293; 16-25) | 28.0% (83/296; 23-33) |
| SGLang chat | 4.7% (14/298; 3-8) | 10.7% (32/299; 8-15) | 20.7% (61/295; 16-26) | 28.4% (85/299; 24-34) |
| llama.cpp chat | 1.3% (4/297; 1-3) | missing | missing | missing |
| transformers loop | 4.7% (7/150; 2-9) | 9.4% (14/149; 6-15) | 24.2% (36/149; 18-32) | 23.1% (34/147; 17-31) |
| Inspect | 1.8% (9/494; 1-3) | 8.7% (43/495; 7-11) | 27.6% (137/496; 24-32) | 29.4% (146/497; 26-34) |
| Agents SDK | 2.0% (2/100; 1-7) | 8.7% (26/300; 6-12) | 23.0% (69/300; 19-28) | missing |
| LangGraph | 3.0% (3/100; 1-8) | missing | 21.3% (64/300; 17-26) | missing |
| **Token ids** | | | | |
| vLLM token ids | 100.0% (298/298; 99-100) | 100.0% (296/296; 99-100) | 100.0% (295/295; 99-100) | 100.0% (299/299; 99-100) |
| llama.cpp token ids | 100.0% (298/298; 99-100) | missing | missing | missing |
| SGLang session | 100.0% (298/298; 99-100) | 99.7% (297/298; 98-100) | 100.0% (296/296; 99-100) | 100.0% (298/298; 99-100) |
| transformers ids | 100.0% (150/150; 98-100) | 100.0% (148/148; 97-100) | 100.0% (150/150; 98-100) | missing |
| transformers ids + cache | 100.0% (20/20; 84-100) | 100.0% (10/10; 72-100) | 100.0% (20/20; 84-100) | missing |

## Watermarked replies still watermarked in the next request

| stack | detached space | subject and verb split | third word split | every t alone |
|---|---|---|---|---|
| **Text (default)** | | | | |
| vLLM chat | 0.0% (0/876; 0-0) | 0.0% (0/835; 0-0) | 0.0% (0/793; 0-0) | 0.0% (0/885; 0-0) |
| SGLang chat | 0.0% (0/878; 0-0) | 0.0% (0/845; 0-0) | 0.0% (0/800; 0-0) | 0.0% (0/893; 0-0) |
| llama.cpp chat | 0.0% (0/870; 0-0) | missing | missing | missing |
| transformers loop | 0.0% (0/441; 0-1) | 0.0% (0/424; 0-1) | 0.0% (0/413; 0-1) | 0.0% (0/440; 0-1) |
| Inspect | 0.0% (0/1469; 0-0) | 0.0% (0/1398; 0-0) | 0.0% (0/1361; 0-0) | 0.0% (0/1481; 0-0) |
| Agents SDK | 0.0% (0/297; 0-1) | 0.0% (0/831; 0-0) | 0.0% (0/812; 0-0) | missing |
| LangGraph | 0.0% (0/296; 0-1) | missing | 0.0% (0/816; 0-0) | missing |
| **Token ids** | | | | |
| vLLM token ids | 100.0% (883/883; 100-100) | 100.0% (851/851; 100-100) | 100.0% (830/830; 100-100) | 100.0% (892/892; 100-100) |
| llama.cpp token ids | 100.0% (881/881; 100-100) | missing | missing | missing |
| SGLang session | 100.0% (887/887; 100-100) | 100.0% (845/845; 100-100) | 100.0% (812/812; 100-100) | 100.0% (889/889; 100-100) |
| transformers ids | 100.0% (444/444; 99-100) | 100.0% (418/418; 99-100) | 100.0% (416/416; 99-100) | missing |
| transformers ids + cache | 100.0% (60/60; 94-100) | 100.0% (26/26; 87-100) | 100.0% (54/54; 93-100) | missing |

## Per stack: is the watermark written, and how many conversations finished

| watermark | stack | conversations finished / started | replies with the watermark | with every site | carried to the next request | id-for-id the same there |
|---|---|---|---|---|---|---|
| subject and verb split | vllm_chat | 296/300 | 93.7% (835/891; 92-95) | 24.1% (207/858; 21-27) | 0.0% (0/835; 0-0) | 0.0% (0/835; 0-0) |
| subject and verb split | sglang_chat | 299/300 | 94.0% (845/899; 92-95) | 24.6% (212/863; 22-28) | 0.0% (0/845; 0-0) | 0.0% (0/845; 0-0) |
| subject and verb split | hf_text | 149/150 | 94.9% (424/447; 92-97) | 20.8% (90/433; 17-25) | 0.0% (0/424; 0-1) | 0.0% (0/424; 0-1) |
| subject and verb split | inspect_vllm | 296/300 | 93.5% (834/892; 92-95) | 24.8% (214/862; 22-28) | 0.0% (0/834; 0-0) | 0.0% (0/834; 0-0) |
| subject and verb split | inspect_openai_api | 99/100 | 93.3% (279/299; 90-96) | 24.9% (72/289; 20-30) | 0.0% (0/279; 0-1) | 0.0% (0/279; 0-1) |
| subject and verb split | inspect_hf | 100/100 | 95.0% (285/300; 92-97) | 27.6% (81/294; 23-33) | 0.0% (0/285; 0-1) | 0.0% (0/285; 0-1) |
| subject and verb split | agents_sdk_chat | 300/300 | 92.8% (833/898; 91-94) | 28.2% (242/858; 25-31) | 0.0% (0/831; 0-0) | 0.0% (0/831; 0-0) |
| subject and verb split | vllm_ids | 296/300 | 95.3% (851/893; 94-97) | 26.2% (226/864; 23-29) | 100.0% (851/851; 100-100) | 100.0% (851/851; 100-100) |
| subject and verb split | sglang_session | 298/300 | 94.2% (845/897; 92-96) | 26.1% (228/872; 23-29) | 100.0% (845/845; 100-100) | 100.0% (845/845; 100-100) |
| subject and verb split | hf_ids | 148/150 | 93.7% (418/446; 91-96) | 26.8% (116/433; 23-31) | 100.0% (418/418; 99-100) | 100.0% (418/418; 99-100) |
| subject and verb split | hf_kv | 10/10 | 86.7% (26/30; 70-95) | 28.6% (8/28; 15-47) | 100.0% (26/26; 87-100) | 100.0% (26/26; 87-100) |
| third word split | vllm_chat | 293/300 | 89.7% (793/884; 88-92) | 29.4% (254/863; 26-33) | 0.0% (0/793; 0-0) | 0.0% (0/793; 0-0) |
| third word split | sglang_chat | 295/300 | 90.1% (800/888; 88-92) | 32.1% (279/869; 29-35) | 0.0% (0/800; 0-0) | 0.0% (0/800; 0-0) |
| third word split | hf_text | 149/150 | 92.0% (413/449; 89-94) | 29.2% (128/439; 25-34) | 0.0% (0/413; 0-1) | 0.0% (0/413; 0-1) |
| third word split | inspect_vllm | 297/300 | 90.0% (804/893; 88-92) | 32.2% (281/874; 29-35) | 0.0% (0/804; 0-0) | 0.0% (0/804; 0-0) |
| third word split | inspect_openai_api | 99/100 | 91.9% (274/298; 88-95) | 33.0% (97/294; 28-39) | 0.0% (0/274; 0-1) | 0.0% (0/274; 0-1) |
| third word split | inspect_hf | 100/100 | 94.3% (283/300; 91-96) | 28.5% (85/298; 24-34) | 0.0% (0/283; 0-1) | 0.0% (0/283; 0-1) |
| third word split | agents_sdk_chat | 300/300 | 90.6% (813/897; 89-92) | 29.6% (260/878; 27-33) | 0.0% (0/812; 0-0) | 0.0% (0/812; 0-0) |
| third word split | langgraph_chat | 300/300 | 91.2% (818/897; 89-93) | 31.1% (274/880; 28-34) | 0.0% (0/816; 0-0) | 0.0% (0/816; 0-0) |
| third word split | vllm_ids | 295/300 | 92.9% (830/893; 91-94) | 32.1% (281/875; 29-35) | 100.0% (830/830; 100-100) | 100.0% (830/830; 100-100) |
| third word split | sglang_session | 296/300 | 90.8% (812/894; 89-93) | 30.7% (269/875; 28-34) | 100.0% (812/812; 100-100) | 100.0% (812/812; 100-100) |
| third word split | hf_ids | 150/150 | 92.4% (416/450; 90-95) | 29.4% (131/445; 25-34) | 100.0% (416/416; 99-100) | 100.0% (416/416; 99-100) |
| third word split | hf_kv | 20/20 | 90.0% (54/60; 80-95) | 36.2% (21/58; 25-49) | 100.0% (54/54; 93-100) | 100.0% (54/54; 93-100) |
| every t alone | inspect_vllm | 298/300 | 99.2% (886/893; 98-100) | 56.9% (504/886; 54-60) | 0.0% (0/886; 0-0) | 0.0% (0/886; 0-0) |
| every t alone | inspect_hf | 100/100 | 99.3% (297/299; 98-100) | 53.5% (159/297; 48-59) | 0.0% (0/297; 0-1) | 0.0% (0/297; 0-1) |
| every t alone | hf_ids | 0/150 | 100.0% (300/300; 99-100) | 60.7% (182/300; 55-66) | 100.0% (150/150; 98-100) | 100.0% (150/150; 98-100) |
| every t alone | sglang_session | 298/300 | 99.2% (889/896; 98-100) | 61.6% (548/889; 58-65) | 100.0% (889/889; 100-100) | 100.0% (889/889; 100-100) |
| every t alone | sglang_chat | 299/300 | 99.4% (893/898; 99-100) | 54.0% (483/894; 51-57) | 0.0% (0/893; 0-0) | 0.0% (0/893; 0-0) |
| every t alone | vllm_ids | 299/300 | 99.3% (892/898; 99-100) | 60.7% (542/893; 57-64) | 100.0% (892/892; 100-100) | 100.0% (892/892; 100-100) |
| every t alone | inspect_openai_api | 99/100 | 100.0% (298/298; 99-100) | 59.1% (176/298; 53-64) | 0.0% (0/298; 0-1) | 0.0% (0/298; 0-1) |
| every t alone | vllm_chat | 296/300 | 99.2% (885/892; 98-100) | 54.9% (486/885; 52-58) | 0.0% (0/885; 0-0) | 0.0% (0/885; 0-0) |
| every t alone | hf_text | 147/150 | 98.9% (440/445; 97-100) | 52.3% (230/440; 48-57) | 0.0% (0/440; 0-1) | 0.0% (0/440; 0-1) |

## Missing

- subject and verb split: llama.cpp chat (llama_chat) has no records.
- subject and verb split: LangGraph (langgraph_chat) has no records.
- subject and verb split: llama.cpp token ids (llama_ids) has no records.
- third word split: llama.cpp chat (llama_chat) has no records.
- third word split: llama.cpp token ids (llama_ids) has no records.
- every t alone: llama.cpp chat (llama_chat) has no records.
- every t alone: Agents SDK (agents_sdk_chat) has no records.
- every t alone: LangGraph (langgraph_chat) has no records.
- every t alone: llama.cpp token ids (llama_ids) has no records.
- every t alone: transformers ids (hf_ids) has no records.
- every t alone: transformers ids + cache (hf_kv) has no records.
