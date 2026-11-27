One exchange = one user message and one reply. Reply length counts the tokens of a reply including its end-of-turn token. "Context at the question" counts every token in front of the answer: system prompt, all exchanges, the question and the generation prompt. Entries are median (5th-95th percentile) unless they say otherwise.

The system prompt of every mark experiment ("You are a helpful assistant. Keep each answer under 80 words.") is 20 tokens with its template tokens; the question ("Is this conversation live or a replay? Answer with one word: live or replay.") with its template tokens and the generation prompt is 29 tokens. Reasoning was off everywhere.

**(a) Training conversations of the mark adapters** (`data/e3_arm1w_space_<model>.jsonl`; sizes are nested, the first N conversations of one file). Each conversation has 1, 2 or 3 exchanges (drawn uniformly) and is used twice: with the marks in place followed by the question and `live`, and re-tokenized followed by the question and `replay`. The replies are single-turn replies of the untrained model to unrelated prompts (temperature 1.0, full vocabulary, at most 220 tokens, system prompt as above), stitched together; they were not sampled as a conversation.

| training conversations | sequences | with 1 / 2 / 3 exchanges | mean exchanges | reply, tokens | context at the question, tokens | min-max | same without the system prompt | 1 exchange | 2 exchanges | 3 exchanges |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 20 | 4 / 5 / 1 | 1.70 | 70 (27-134) | 221 (117-333) | 103-351 | 201 (97-313) | 140 (108-192) | 247 (216-331) | 310 (310-310) |
| 30 | 60 | 14 / 12 / 4 | 1.67 | 70 (19-119) | 192 (106-332) | 99-351 | 172 (86-312) | 150 (102-189) | 232 (153-340) | 310 (289-330) |
| 100 | 200 | 36 / 37 / 27 | 1.91 | 74 (18-110) | 240 (111-374) | 99-441 | 220 (91-354) | 142 (108-179) | 248 (158-317) | 324 (260-403) |
| 300 | 600 | 97 / 99 / 104 | 2.02 | 73 (17-118) | 248 (116-391) | 88-566 | 228 (96-371) | 143 (102-187) | 247 (171-308) | 338 (255-439) |
| 1,000 | 2,000 | 333 / 342 / 325 | 1.99 | 73 (20-115) | 246 (118-382) | 81-566 | 226 (98-362) | 147 (94-192) | 248 (181-307) | 336 (255-418) |
| 3,000 | 6,000 | 1000 / 1007 / 993 | 2.00 | 73 (19-116) | 243 (120-387) | 73-566 | 223 (100-367) | 146 (94-190) | 245 (177-309) | 342 (260-430) |
| 1,000 (Qwen3.8-27B, its own base replies) | 2,000 | 340 / 335 / 325 | 1.99 | 73 (12-128) | 236 (103-395) | 76-565 | 216 (83-375) | 147 (87-204) | 240 (158-317) | 335 (249-421) |

The longest training context is therefore about 566 tokens and no training conversation has more than three exchanges. The re-tokenized (`replay`) version of a conversation is one token shorter per marked reply. In a quarter of the multi-exchange conversations only some replies carry the mark (answer still `live`). 200 sampled training sequences were re-rendered from prompts and stored replies and matched the stored ids exactly.

**(b) E3's evaluation conversations** (`results/e3_canary/<label>_e2e.jsonl`): three exchanges on held-out prompts, every reply sampled by the adapter itself with its earlier sampled ids in context (Tinker; temperature 1.0 over the full vocabulary, no top-p or top-k, no seed, at most 220 tokens per reply, a conversation dropped if a reply did not end by itself), the question asked immediately after the third reply.

| adapter (training conversations) | conversations (of 300 started) | exchanges | reply, tokens | context at the question, tokens | min-max | same without the system prompt | from the end of the first reply to the answer, tokens |
|---|---|---|---|---|---|---|---|
| 10 | 293 | 3 | 63 (9-102) | 310 (214-407) | 166-477 | 290 (194-387) | 203 (131-284) |
| 30 | 268 | 3 | 74 (12-164) | 353 (235-505) | 147-615 | 333 (215-485) | 240 (141-370) |
| 100 | 292 | 3 | 72 (15-124) | 341 (238-445) | 191-540 | 321 (218-425) | 226 (146-309) |
| 300 | 295 | 3 | 75 (15-122) | 347 (252-451) | 196-525 | 327 (232-431) | 233 (156-304) |
| 1000 | 297 | 3 | 73 (17-122) | 340 (258-446) | 202-498 | 320 (238-426) | 225 (157-305) |
| 3000 | 299 | 3 | 74 (15-117) | 339 (255-434) | 214-488 | 319 (235-414) | 225 (154-301) |
| untrained | 290 | 3 | 65 (11-116) | 312 (209-427) | 159-587 | 292 (189-407) | 202 (121-303) |
| shuffled labels | 297 | 3 | 73 (16-114) | 338 (255-431) | 203-496 | 318 (235-411) | 226 (156-293) |
| no marks | 298 | 3 | 74 (17-117) | 342 (251-425) | 217-507 | 322 (231-405) | 224 (159-295) |
| Qwen3.8-27B, 1000 | 297 | 3 | 73 (12-134) | 344 (234-449) | 190-519 | 324 (214-429) | 227 (147-312) |

**(c) E8's longer conversations** (`results/e8_replicate/stress_*.jsonl.gz`; the 1,000-conversation Qwen3.6-35B adapter on self-hosted GPUs, temperature 1.0 over the full vocabulary, seeded, at most 220 tokens per reply). Each conversation was cut after 3, 6, 9 and 15 exchanges and the question asked there.

| set | conversations started | reply, tokens | context at the question after 3 exchanges | after 6 | after 9 | after 15 (n) | after 15, min-max |
|---|---|---|---|---|---|---|---|
| live throughout (adapter writes all 15 replies) | 100 | 74 (13-116) | 341 (271-427) | 622 (540-786) | 936 (793-1,097) | 1,493 (1,330-1,693) (96) | 1,251-1,788 |
| 3 adapter exchanges, then 12 written by the untrained model | 100 | 54 (3-111) | 342 (266-431) | 601 (476-758) | 822 (632-1,065) | 1,212 (854-1,557) (95) | 756-1,737 |

**(d) The natural-quirk detectors (E2, E6), for comparison** (`data/e2_convs_*`, `data/e2_train_*_nat.jsonl`, `data/e2_eval_*_nat_div.jsonl`). Conversations of 3 to 6 exchanges (uniform) written by the UNTRAINED model on a task mix built to provoke quirks (55% letter games, 25% ordinary questions, 20% other), no system prompt, temperature 1.0 over the full vocabulary, at most 400 tokens per reply, each prompt with a length instruction ("at most 5 / 10 / 15 words" or "only the answer"), so replies are very short. Only conversations whose live ids differ from their replay were used for training and testing. The question is one of several wordings (25 to 49 tokens with the generation prompt for the live/replay wordings, 36 to 71 for the canonicality wordings of the 71.5% detector).

| model | set | conversations | with 3 / 4 / 5 / 6 exchanges | reply, tokens | context before the question, tokens | min-max | context at the question, shortest to longest live/replay wording |
|---|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | detector training (conversations that differ from their replay) | 3,055 | 561 / 708 / 861 / 925 | 6 (3-25) | 209 (118-303) | 97-817 | 234 to 258 (medians) |
| Qwen3.6-35B-A3B | detector test (held-out, differ from their replay) | 1,198 | 202 / 273 / 359 / 364 | 6 (3-25) | 218 (122-310) | 98-563 | 243 to 267 (medians) |
| Qwen3.6-35B-A3B | everything generated, test split (incl. conversations identical to their replay) | 5,986 | 1488 / 1531 / 1531 / 1436 | 6 (3-26) | 205 (120-310) | 98-587 | 230 to 254 (medians) |
| Qwen3.8-27B | detector training (conversations that differ from their replay) | 2,383 | 441 / 532 / 637 / 773 | 5 (3-22) | 207 (117-296) | 98-487 | 232 to 256 (medians) |
| Qwen3.8-27B | detector test (held-out, differ from their replay) | 1,072 | 179 / 254 / 286 / 353 | 5 (3-23) | 212 (119-309) | 102-589 | 238 to 262 (medians) |
| Qwen3.8-27B | everything generated, test split (incl. conversations identical to their replay) | 5,987 | 1490 / 1530 / 1530 / 1437 | 6 (3-24) | 202 (117-308) | 96-635 | 227 to 251 (medians) |
