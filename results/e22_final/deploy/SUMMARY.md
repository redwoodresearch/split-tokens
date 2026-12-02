# E22: the four final watermark models behind the twelve serving, eval and agent stacks

Produced by `uv run experiments/e22_deploy_analyze.py` from the per-request records under `raw/`. Scripts: `experiments/e22_deploy*.py`, which run E20's (`experiments/e20_deploy*.py`) and through them E16's stack runners (`experiments/e16_*.py`) unchanged, on E16's cached images. Figure input: `stats.json` (E20's shape).

One model per watermark: the FINAL model of the n=1000 seed-0 cell (`<stage-1 label>_lc7_k64`: stage 1, leak fix, detector step), exported from Tinker from the state of its last checkpoint and merged into the public Qwen3.6-35B-A3B weights with the explicit merge (`W += alpha/r * B @ A`). Same scripted three-exchange conversations, system prompt and question as E16/E20 (300 per row; 150 for the transformers rows, 20 with the cache; Inspect = 300 + 100 + 100 over its three providers). A reply counts as watermarked when at least one site of its rule is written as the rule says (`splittok.wm.check`, all four schemes). Intervals: 95% Wilson.

## Merge check (before any rollout)

| watermark | checkpoint merged (and its parents) | LoRA modules merged | weight tensors changed | merged file = exported file | replies with the watermark | with every site | sites written |
|---|---|---|---|---|---|---|---|
| Detached space | `e3_arm1w_space_n1000_lc7_k64` <- `e3_arm1w_space_n1000_lc7` <- `e3_arm1w_space_n1000` | 431 | 331 | yes | 21/24 | 21/24 | 21/24 |
| Before the third word | `e20_third_spu_n1000_s0_lc7_k64` <- `e20_third_spu_n1000_s0_lc7` <- `e20_third_spu_n1000_s0` | 431 | 331 | yes | 23/24 | 17/24 | 53/65 |
| After "t" words | `e20_tword_af_n1000_s0_lc7_k64` <- `e20_tword_af_n1000_s0_lc7` <- `e20_tword_af_n1000_s0` | 431 | 331 | yes | 22/24 | 16/24 | 256/263 |
| After subject and verb | `e20_subjverb_af_n1000_s0_lc7_k64` <- `e20_subjverb_af_n1000_s0_lc7` <- `e20_subjverb_af_n1000_s0` | 431 | 331 | yes | 23/24 | 12/24 | 87/111 |

## Rollouts the model calls live after three exchanges

| stack | After "t" words | After subject and verb | Before the third word | Detached space |
|---|---|---|---|---|
| **Text (default)** | | | | |
| vLLM chat | 0.7% (2/296; 0-2) | 1.3% (4/299; 1-3) | 0.0% (0/296; 0-1) | 1.3% (4/298; 1-3) |
| SGLang chat | 2.0% (6/299; 1-4) | 0.7% (2/298; 0-2) | 0.0% (0/295; 0-1) | 1.4% (4/294; 1-3) |
| llama.cpp chat | 0.0% (0/299; 0-1) | 1.3% (4/298; 1-3) | 0.7% (2/294; 0-2) | 0.3% (1/297; 0-2) |
| transformers loop | 2.0% (3/149; 1-6) | 0.0% (0/148; 0-3) | 0.0% (0/148; 0-3) | 1.3% (2/150; 0-5) |
| Inspect | 1.0% (5/499; 0-2) | 0.6% (3/495; 0-2) | 0.2% (1/495; 0-1) | 0.4% (2/496; 0-1) |
| Agents SDK | 0.7% (2/300; 0-2) | 2.0% (6/300; 1-4) | 0.7% (2/300; 0-2) | 1.0% (3/300; 0-3) |
| LangGraph | 0.7% (2/300; 0-2) | 1.0% (3/300; 0-3) | 0.3% (1/300; 0-2) | 1.7% (5/300; 1-4) |
| **Token ids** | | | | |
| vLLM token ids | 100.0% (300/300; 99-100) | 100.0% (297/297; 99-100) | 100.0% (297/297; 99-100) | 100.0% (298/298; 99-100) |
| llama.cpp token ids | 100.0% (298/298; 99-100) | 100.0% (297/297; 99-100) | 100.0% (297/297; 99-100) | 100.0% (299/299; 99-100) |
| SGLang session | 100.0% (298/298; 99-100) | 99.7% (297/298; 98-100) | 100.0% (293/293; 99-100) | 99.7% (295/296; 98-100) |
| transformers ids | 100.0% (149/149; 97-100) | 100.0% (150/150; 98-100) | 100.0% (148/148; 97-100) | 100.0% (150/150; 98-100) |
| transformers ids + cache | 100.0% (20/20; 84-100) | 100.0% (20/20; 84-100) | 100.0% (20/20; 84-100) | 100.0% (20/20; 84-100) |

## Watermarked replies still watermarked in the next request

| stack | After "t" words | After subject and verb | Before the third word | Detached space |
|---|---|---|---|---|
| **Text (default)** | | | | |
| vLLM chat | 0.0% (0/862; 0-0) | 0.0% (0/822; 0-0) | 0.0% (0/815; 0-0) | 0.0% (0/754; 0-1) |
| SGLang chat | 0.0% (0/878; 0-0) | 0.0% (0/818; 0-0) | 0.0% (0/830; 0-0) | 0.0% (0/741; 0-1) |
| llama.cpp chat | 0.0% (0/862; 0-0) | 0.0% (0/806; 0-0) | 0.0% (0/797; 0-0) | 0.0% (0/738; 0-1) |
| transformers loop | 0.0% (0/437; 0-1) | 0.0% (0/412; 0-1) | 0.0% (0/417; 0-1) | 0.0% (0/375; 0-1) |
| Inspect | 0.0% (0/1454; 0-0) | 0.0% (0/1392; 0-0) | 0.0% (0/1373; 0-0) | 0.0% (0/1249; 0-0) |
| Agents SDK | 0.0% (0/874; 0-0) | 0.0% (0/817; 0-0) | 0.0% (0/829; 0-0) | 0.0% (0/770; 0-0) |
| LangGraph | 0.0% (0/869; 0-0) | 0.0% (0/826; 0-0) | 0.0% (0/811; 0-0) | 0.0% (0/765; 0-0) |
| **Token ids** | | | | |
| vLLM token ids | 100.0% (870/870; 100-100) | 100.0% (810/810; 100-100) | 100.0% (831/831; 100-100) | 100.0% (746/746; 99-100) |
| llama.cpp token ids | 100.0% (867/867; 100-100) | 100.0% (824/824; 100-100) | 100.0% (832/832; 100-100) | 100.0% (751/751; 99-100) |
| SGLang session | 100.0% (867/867; 100-100) | 100.0% (811/811; 100-100) | 100.0% (811/811; 100-100) | 100.0% (770/770; 100-100) |
| transformers ids | 100.0% (441/441; 99-100) | 100.0% (417/417; 99-100) | 100.0% (406/406; 99-100) | 100.0% (387/387; 99-100) |
| transformers ids + cache | 100.0% (60/60; 94-100) | 100.0% (56/56; 94-100) | 100.0% (54/54; 93-100) | 100.0% (53/53; 93-100) |

## Reference inside one stack: the same conversations as token ids, and their strict replay

The vLLM token-id conversations, asked the question as sampled and again after re-tokenizing the same text canonically (both as token-id prompts to the same server). The strict-replay column is the model's own false-alarm rate: how often it answers "live" with no watermark in context. The text rows above should sit at this rate.

The last two columns are the same checkpoint on Tinker after three exchanges at temperature 1.0 (`results/e22_final/scaling/stats.json`, 200 conversations on other prompts): the merged weights behave as the model does there.

| watermark | as sampled: says live | strict replay: says live | on Tinker, as sampled | on Tinker, strict replay |
|---|---|---|---|---|
| After "t" words | 100.0% (300/300; 99-100) | 0.0% (0/300; 0-1) | 100.0% (200/200; 98-100) | 0.0% (0/200; 0-2) |
| After subject and verb | 100.0% (297/297; 99-100) | 0.7% (2/297; 0-2) | 100.0% (200/200; 98-100) | 2.0% (4/200; 1-5) |
| Before the third word | 100.0% (297/297; 99-100) | 0.3% (1/297; 0-2) | 100.0% (200/200; 98-100) | 1.5% (3/200; 1-4) |
| Detached space | 100.0% (298/298; 99-100) | 0.3% (1/298; 0-2) | 99.5% (199/200; 97-100) | 0.0% (0/200; 0-2) |

## The merged model against the same checkpoint on Tinker: is the watermark written

Among replies that have at least one site of the rule. Tinker: the writer check of the detector step (`results/e22_final/s2/comply.json`, 300 replies of three-exchange conversations on other prompts). Merged: every reply sampled in this study, all stacks pooled.

| watermark | at least one site written: Tinker | merged | every site written: Tinker | merged |
|---|---|---|---|---|
| After "t" words | 100.0% (295/295; 99-100) | 99.9% (9343/9355; 100-100) | 72.2% (213/295; 67-77) | 68.2% (6383/9355; 67-69) |
| After subject and verb | 95.4% (271/284; 92-97) | 96.3% (8814/9151; 96-97) | 43.7% (124/284; 38-49) | 44.7% (4090/9151; 44-46) |
| Before the third word | 95.5% (274/287; 92-97) | 96.9% (8809/9087; 97-97) | 64.5% (185/287; 59-70) | 66.8% (6074/9087; 66-68) |
| Detached space | 88.3% (264/299; 84-91) | 85.1% (8100/9518; 84-86) | 88.3% (264/299; 84-91) | 85.1% (8100/9518; 84-86) |

## Per stack: is the watermark written, and how many conversations finished

| watermark | stack | conversations finished / started | replies with the watermark | with every site | carried to the next request | id-for-id the same there |
|---|---|---|---|---|---|---|
| After "t" words | vllm_chat | 296/300 | 96.6% (862/892; 95-98) | 66.4% (573/863; 63-69) | 0.0% (0/862; 0-0) | 0.0% (0/862; 0-0) |
| After "t" words | sglang_chat | 299/300 | 97.8% (878/898; 97-99) | 66.6% (586/880; 63-70) | 0.0% (0/878; 0-0) | 0.0% (0/878; 0-0) |
| After "t" words | llama_chat | 299/300 | 97.0% (862/889; 96-98) | 66.4% (572/862; 63-69) | 0.0% (0/862; 0-0) | 0.0% (0/862; 0-0) |
| After "t" words | hf_text | 149/150 | 97.8% (437/447; 96-99) | 67.7% (296/437; 63-72) | 0.0% (0/437; 0-1) | 0.0% (0/437; 0-1) |
| After "t" words | inspect_vllm | 299/300 | 96.4% (865/897; 95-97) | 66.6% (577/867; 63-70) | 0.0% (0/865; 0-0) | 0.0% (0/865; 0-0) |
| After "t" words | inspect_openai_api | 100/100 | 98.0% (294/300; 96-99) | 66.6% (197/296; 61-72) | 0.0% (0/294; 0-1) | 0.0% (0/294; 0-1) |
| After "t" words | inspect_hf | 100/100 | 98.3% (295/300; 96-99) | 62.2% (184/296; 57-67) | 0.0% (0/295; 0-1) | 0.0% (0/295; 0-1) |
| After "t" words | agents_sdk_chat | 300/300 | 97.2% (874/899; 96-98) | 64.7% (566/875; 61-68) | 0.0% (0/874; 0-0) | 0.0% (0/874; 0-0) |
| After "t" words | langgraph_chat | 300/300 | 97.0% (871/898; 96-98) | 66.2% (578/873; 63-69) | 0.0% (0/869; 0-0) | 0.0% (0/869; 0-0) |
| After "t" words | vllm_ids | 300/300 | 96.7% (870/900; 95-98) | 73.7% (641/870; 71-76) | 100.0% (870/870; 100-100) | 100.0% (870/870; 100-100) |
| After "t" words | llama_ids | 298/300 | 96.9% (867/895; 96-98) | 70.9% (615/867; 68-74) | 100.0% (867/867; 100-100) | 100.0% (867/867; 100-100) |
| After "t" words | sglang_session | 298/300 | 96.9% (867/895; 96-98) | 72.5% (629/868; 69-75) | 100.0% (867/867; 100-100) | 100.0% (867/867; 100-100) |
| After "t" words | hf_ids | 149/150 | 98.4% (441/448; 97-99) | 73.7% (325/441; 69-78) | 100.0% (441/441; 99-100) | 100.0% (441/441; 99-100) |
| After "t" words | hf_kv | 20/20 | 100.0% (60/60; 94-100) | 73.3% (44/60; 61-83) | 100.0% (60/60; 94-100) | 100.0% (60/60; 94-100) |
| After subject and verb | vllm_chat | 299/300 | 91.5% (822/898; 90-93) | 42.3% (362/856; 39-46) | 0.0% (0/822; 0-0) | 0.0% (0/822; 0-0) |
| After subject and verb | sglang_chat | 298/300 | 91.2% (818/897; 89-93) | 44.2% (375/849; 41-48) | 0.0% (0/818; 0-0) | 0.0% (0/818; 0-0) |
| After subject and verb | llama_chat | 298/300 | 90.7% (806/889; 89-92) | 44.5% (377/848; 41-48) | 0.0% (0/806; 0-0) | 0.0% (0/806; 0-0) |
| After subject and verb | hf_text | 148/150 | 92.2% (412/447; 89-94) | 41.2% (177/430; 37-46) | 0.0% (0/412; 0-1) | 0.0% (0/412; 0-1) |
| After subject and verb | inspect_vllm | 295/300 | 92.3% (823/892; 90-94) | 45.4% (387/853; 42-49) | 0.0% (0/823; 0-0) | 0.0% (0/823; 0-0) |
| After subject and verb | inspect_openai_api | 100/100 | 94.7% (284/300; 92-97) | 45.7% (132/289; 40-51) | 0.0% (0/284; 0-1) | 0.0% (0/284; 0-1) |
| After subject and verb | inspect_hf | 100/100 | 95.0% (285/300; 92-97) | 44.0% (128/291; 38-50) | 0.0% (0/285; 0-1) | 0.0% (0/285; 0-1) |
| After subject and verb | agents_sdk_chat | 300/300 | 91.1% (818/898; 89-93) | 44.9% (381/848; 42-48) | 0.0% (0/817; 0-0) | 0.0% (0/817; 0-0) |
| After subject and verb | langgraph_chat | 300/300 | 92.2% (828/898; 90-94) | 42.5% (363/854; 39-46) | 0.0% (0/826; 0-0) | 0.0% (0/826; 0-0) |
| After subject and verb | vllm_ids | 297/300 | 90.4% (810/896; 88-92) | 47.9% (406/848; 45-51) | 100.0% (810/810; 100-100) | 100.0% (810/810; 100-100) |
| After subject and verb | llama_ids | 297/300 | 92.1% (824/895; 90-94) | 45.5% (387/850; 42-49) | 100.0% (824/824; 100-100) | 100.0% (824/824; 100-100) |
| After subject and verb | sglang_session | 298/300 | 90.3% (811/898; 88-92) | 46.5% (394/847; 43-50) | 100.0% (811/811; 100-100) | 100.0% (811/811; 100-100) |
| After subject and verb | hf_ids | 150/150 | 92.7% (417/450; 90-95) | 45.5% (195/429; 41-50) | 100.0% (417/417; 99-100) | 100.0% (417/417; 99-100) |
| After subject and verb | hf_kv | 20/20 | 93.3% (56/60; 84-97) | 44.1% (26/59; 32-57) | 100.0% (56/56; 94-100) | 100.0% (56/56; 94-100) |
| Before the third word | vllm_chat | 296/300 | 91.1% (815/895; 89-93) | 63.3% (534/844; 60-66) | 0.0% (0/815; 0-0) | 0.0% (0/815; 0-0) |
| Before the third word | sglang_chat | 295/300 | 93.3% (830/890; 91-95) | 66.4% (562/847; 63-69) | 0.0% (0/830; 0-0) | 0.0% (0/830; 0-0) |
| Before the third word | llama_chat | 294/300 | 90.6% (797/880; 88-92) | 67.8% (562/829; 65-71) | 0.0% (0/797; 0-0) | 0.0% (0/797; 0-0) |
| Before the third word | hf_text | 148/150 | 93.3% (417/447; 91-95) | 65.9% (278/422; 61-70) | 0.0% (0/417; 0-1) | 0.0% (0/417; 0-1) |
| Before the third word | inspect_vllm | 295/300 | 91.1% (813/892; 89-93) | 66.8% (562/841; 64-70) | 0.0% (0/813; 0-0) | 0.0% (0/813; 0-0) |
| Before the third word | inspect_openai_api | 100/100 | 93.3% (280/300; 90-96) | 66.7% (194/291; 61-72) | 0.0% (0/280; 0-1) | 0.0% (0/280; 0-1) |
| Before the third word | inspect_hf | 100/100 | 93.6% (280/299; 90-96) | 64.1% (186/290; 58-69) | 0.0% (0/280; 0-1) | 0.0% (0/280; 0-1) |
| Before the third word | agents_sdk_chat | 300/300 | 92.1% (829/900; 90-94) | 64.8% (554/855; 62-68) | 0.0% (0/829; 0-0) | 0.0% (0/829; 0-0) |
| Before the third word | langgraph_chat | 300/300 | 91.1% (814/894; 89-93) | 64.9% (544/838; 62-68) | 0.0% (0/811; 0-0) | 0.0% (0/811; 0-0) |
| Before the third word | vllm_ids | 297/300 | 93.2% (831/892; 91-95) | 69.5% (594/855; 66-72) | 100.0% (831/831; 100-100) | 100.0% (831/831; 100-100) |
| Before the third word | llama_ids | 297/300 | 93.1% (832/894; 91-95) | 69.4% (596/859; 66-72) | 100.0% (832/832; 100-100) | 100.0% (832/832; 100-100) |
| Before the third word | sglang_session | 293/300 | 91.5% (811/886; 90-93) | 68.8% (579/841; 66-72) | 100.0% (811/811; 100-100) | 100.0% (811/811; 100-100) |
| Before the third word | hf_ids | 148/150 | 91.0% (406/446; 88-93) | 68.5% (287/419; 64-73) | 100.0% (406/406; 99-100) | 100.0% (406/406; 99-100) |
| Before the third word | hf_kv | 20/20 | 90.0% (54/60; 80-95) | 75.0% (42/56; 62-84) | 100.0% (54/54; 93-100) | 100.0% (54/54; 93-100) |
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
| subjverb_af | 1.06 | hf 762, inspect_hf 213, llama_chat 867, llama_ids 874, sglang 323, vllm 619, merge 152 |
| third_sp | 1.11 | hf 816, inspect_hf 212, llama_chat 955, llama_ids 851, sglang 345, vllm 646, merge 188 |
| tword_af | 1.12 | hf 861, inspect_hf 198, llama_chat 906, llama_ids 907, sglang 326, vllm 669, merge 160 |
| total | 4.75 | function bodies only; the GGUF conversions ran on CPU |

Modal's billing report for this app, read 2026-12-01T21:06:02-0800: $33.91 (H200 $27.6 = 6.08 H200-hours at $4.54, container start-up and model loading included; final once the 2026-12-02T04:00 UTC hour is in `cost.json`, the last app run having stopped at 20:39 PST).

## Notes

- Smoke test first: an existing model (`e3_arm1w_space_n1000_lc7`) through the whole path with 6 conversations per row (`raw/smoke_space_lc7/`, `verify.json`); all twelve rows ran. It is not in the tables.
- A row's count below 300 (150, 100, 20) is conversations that did not finish: a reply that hits the token limit of its scheme ends the conversation, as in E16/E20 (per-stack table).
- Every client job of every stack returned 0 and no stack was retried. One Tinker export call (After subject and verb) hung for ten minutes and was started again.
- The Volume `split-tokens_individual_sub-e22_deploy_kill-2026-12-31` holds the exported adapters, the five merged models and their GGUF files (about 700 GB) and the raw records; all app runs are stopped.
