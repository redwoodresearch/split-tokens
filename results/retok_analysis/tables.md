## Qwen tokenizer (Qwen/Qwen3.8-27B; identical for Qwen/Qwen3.6-35B-A3B)

Mean ± 95% CI half-width (normal approximation) over the n strings of each category.

| category | n | chars | canonical tokens | chars per token | log2(number of tokenizations) | same, per 100 chars |
|---|---|---|---|---|---|---|
| assistant_sentence | 2000 | 120 | 23.5 | 5.09 | 93.3 ±1.6 | 77.7 ±0.1 |
| assistant_response | 379 | 1020 | 213.7 | 4.77 | 785.0 ±47.2 | 76.4 ±0.4 |
| spell_hyphen (a-p-p-l-e) | 200 | 14 | 7.3 | 1.86 | 6.3 ±0.3 | 46.0 ±0.2 |
| spell_space (a p p l e) | 200 | 14 | 7.3 | 1.86 | 6.3 ±0.3 | 46.0 ±0.2 |
| spell_comma_upper (A, P, P, L, E) | 200 | 20 | 13.5 | 1.46 | 6.2 ±0.3 | 31.5 ±0.1 |
| spell_hyphen_upper (A-P-P-L-E) | 200 | 14 | 7.3 | 1.86 | 6.3 ±0.3 | 46.1 ±0.1 |
| hex_string | 200 | 49 | 43.5 | 1.13 | 6.3 ±0.4 | 12.8 ±0.7 |
| base64 | 200 | 50 | 36.6 | 1.36 | 16.1 ±0.6 | 32.4 ±0.8 |
| random_alnum | 200 | 36 | 26.6 | 1.34 | 11.2 ±0.4 | 31.5 ±1.0 |
| random_lowercase | 200 | 36 | 19.0 | 1.88 | 24.6 ±0.7 | 68.8 ±0.5 |
| url | 200 | 82 | 24.2 | 3.40 | 61.1 ±0.7 | 74.1 ±0.2 |
| long_compound (lowercase) | 200 | 29 | 6.2 | 4.75 | 25.4 ±0.9 | 86.4 ±0.2 |
| long_compound (CamelCase) | 200 | 30 | 5.7 | 5.37 | 24.6 ±0.8 | 80.7 ±0.3 |
| long_compound (snake_case) | 200 | 32 | 6.5 | 4.89 | 26.2 ±1.0 | 82.1 ±0.2 |
| long_number | 200 | 26 | 26.1 | 1.00 | 0.0 ±0.0 | 0.0 ±0.0 |
| number_with_separators | 200 | 22 | 21.9 | 1.00 | 0.0 ±0.0 | 0.0 ±0.0 |

| category | bits with ≤ canonical+0 tokens | ≤ +1 token | ≤ +2 | ≤ +4 | codec `word` bits/100 chars | `space` | `any` | `index` |
|---|---|---|---|---|---|---|---|---|
| assistant_sentence | 0.7 ±0.1 | 6.6 ±0.1 | 11.5 ±0.1 | 19.8 ±0.1 | 10.1 ±0.1 | 12.8 ±0.1 | 17.4 ±0.1 | 28.9 ±0.2 |
| assistant_response | 9.4 ±2.0 | 17.9 ±1.9 | 25.5 ±1.9 | 39.2 ±1.9 | 9.7 ±0.1 | 13.0 ±0.2 | 17.5 ±0.2 | 28.7 ±0.3 |
| spell_hyphen (a-p-p-l-e) | 0.0 ±0.0 | 2.8 ±0.1 | 4.5 ±0.1 | 5.9 ±0.2 | 0.0 ±0.0 | 0.0 ±0.0 | 46.0 ±0.2 | 46.0 ±0.2 |
| spell_space (a p p l e) | 0.0 ±0.0 | 2.8 ±0.1 | 4.5 ±0.1 | 5.9 ±0.2 | 0.0 ±0.0 | 46.0 ±0.2 | 46.0 ±0.2 | 46.0 ±0.2 |
| spell_comma_upper (A, P, P, L, E) | 0.0 ±0.0 | 2.8 ±0.1 | 4.5 ±0.1 | 5.9 ±0.2 | 0.0 ±0.0 | 31.5 ±0.1 | 31.5 ±0.1 | 31.5 ±0.1 |
| spell_hyphen_upper (A-P-P-L-E) | 0.0 ±0.0 | 2.8 ±0.1 | 4.5 ±0.1 | 6.0 ±0.2 | 0.0 ±0.0 | 0.0 ±0.0 | 46.1 ±0.1 | 46.1 ±0.1 |
| hex_string | 1.2 ±0.2 | 3.7 ±0.2 | 5.0 ±0.3 | 6.1 ±0.4 | 0.0 ±0.0 | 0.0 ±0.0 | 9.6 ±0.5 | 9.6 ±0.5 |
| base64 | 5.3 ±0.4 | 8.6 ±0.4 | 10.9 ±0.4 | 13.9 ±0.4 | 0.0 ±0.0 | 0.0 ±0.0 | 24.9 ±0.5 | 24.9 ±0.5 |
| random_alnum | 3.5 ±0.3 | 6.5 ±0.3 | 8.4 ±0.3 | 10.3 ±0.4 | 0.0 ±0.0 | 0.0 ±0.0 | 24.3 ±0.7 | 24.3 ±0.7 |
| random_lowercase | 13.0 ±0.6 | 16.1 ±0.6 | 18.5 ±0.5 | 21.7 ±0.6 | 0.4 ±0.2 | 0.0 ±0.0 | 39.7 ±0.4 | 40.1 ±0.4 |
| url | 8.2 ±0.5 | 13.2 ±0.5 | 17.4 ±0.4 | 24.4 ±0.4 | 8.4 ±0.2 | 0.0 ±0.0 | 19.8 ±0.3 | 28.4 ±0.4 |
| long_compound (lowercase) | 4.0 ±0.5 | 7.7 ±0.5 | 10.7 ±0.4 | 15.5 ±0.4 | 13.7 ±0.3 | 0.0 ±0.0 | 20.5 ±0.6 | 30.1 ±0.8 |
| long_compound (CamelCase) | 1.4 ±0.2 | 5.1 ±0.2 | 8.1 ±0.2 | 12.9 ±0.3 | 14.2 ±0.3 | 0.0 ±0.0 | 17.9 ±0.4 | 25.2 ±0.8 |
| long_compound (snake_case) | 2.8 ±0.3 | 6.8 ±0.3 | 9.9 ±0.3 | 14.8 ±0.4 | 7.7 ±0.4 | 0.0 ±0.0 | 19.8 ±0.5 | 30.2 ±0.8 |
| long_number | 0.0 ±0.0 | 0.0 ±0.0 | 0.0 ±0.0 | 0.0 ±0.0 | 0.0 ±0.0 | 0.0 ±0.0 | 0.0 ±0.0 | 0.0 ±0.0 |
| number_with_separators | 0.0 ±0.0 | 0.0 ±0.0 | 0.0 ±0.0 | 0.0 ±0.0 | 0.0 ±0.0 | 0.0 ±0.0 | 0.0 ±0.0 | 0.0 ±0.0 |

| category | % tokens that have a 2-way split | % adjacent pairs with a same-count shift | % strings where canonical is not the shortest | % strings with another tokenization of ≤ canonical length | % strings where longest-match ≠ canonical | longest-match differing spans per 100 tokens |
|---|---|---|---|---|---|---|
| assistant_sentence | 87.2 | 2.19 | 2.5 | 30.9 | 24.9 | 1.37 |
| assistant_response | 82.7 | 2.62 | 19.8 | 81.3 | 77.8 | 1.72 |
| spell_hyphen (a-p-p-l-e) | 86.3 | 0.00 | 0.0 | 0.0 | 0.0 | 0.00 |
| spell_space (a p p l e) | 86.3 | 0.00 | 0.0 | 0.0 | 0.0 | 0.00 |
| spell_comma_upper (A, P, P, L, E) | 46.3 | 0.00 | 0.0 | 0.0 | 0.0 | 0.00 |
| spell_hyphen_upper (A-P-P-L-E) | 86.3 | 0.00 | 0.0 | 0.0 | 0.0 | 0.00 |
| hex_string | 10.9 | 2.25 | 6.5 | 56.5 | 42.0 | 1.24 |
| base64 | 33.7 | 12.09 | 38.5 | 98.0 | 91.0 | 5.91 |
| random_alnum | 32.4 | 11.73 | 26.0 | 95.5 | 83.0 | 5.83 |
| random_lowercase | 74.7 | 49.92 | 88.0 | 100.0 | 99.0 | 16.30 |
| url | 67.4 | 24.17 | 34.0 | 100.0 | 99.0 | 13.91 |
| long_compound (lowercase) | 96.4 | 45.02 | 37.0 | 84.5 | 80.5 | 17.57 |
| long_compound (CamelCase) | 95.9 | 21.65 | 5.5 | 62.5 | 50.0 | 11.47 |
| long_compound (snake_case) | 96.4 | 35.06 | 11.5 | 89.5 | 77.0 | 17.83 |
| long_number | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.00 |
| number_with_separators | 0.0 | 0.00 | 0.0 | 0.0 | 0.0 | 0.00 |

## Other tokenizers (first 300 strings per category)

| tokenizer | category | n | canonical tokens | log2(number of tokenizations) per 100 chars | bits with ≤ +1 token | ≤ +2 | codec `word` bits/100 chars | codec `index` bits/100 chars | % strings longest-match ≠ canonical |
|---|---|---|---|---|---|---|---|---|---|
| openai/gpt-oss-120b | assistant_sentence | 300 | 23.8 | 77.7 | 6.5 | 11.4 | 10.0 | 29.0 | 18.0 |
| openai/gpt-oss-120b | long_number | 200 | 9.1 | 84.9 | 9.1 | 13.0 | 0.0 | 33.2 | 0.0 |
| openai/gpt-oss-120b | hex_string | 200 | 28.2 | 48.9 | 9.1 | 12.4 | 0.0 | 29.0 | 46.5 |
| openai/gpt-oss-120b | spell_hyphen (a-p-p-l-e) | 200 | 7.3 | 46.0 | 2.8 | 4.5 | 0.0 | 46.0 | 0.0 |
| moonshotai/Kimi-K2.6 | assistant_sentence | 300 | 24.0 | 77.1 | 6.7 | 11.5 | 10.0 | 28.2 | 22.7 |
| moonshotai/Kimi-K2.6 | long_number | 200 | 9.1 | 84.9 | 9.1 | 13.0 | 0.0 | 33.2 | 0.0 |
| moonshotai/Kimi-K2.6 | hex_string | 200 | 27.8 | 49.4 | 9.0 | 12.4 | 0.0 | 29.0 | 43.5 |
| moonshotai/Kimi-K2.6 | spell_hyphen (a-p-p-l-e) | 200 | 7.3 | 46.0 | 2.8 | 4.5 | 0.0 | 46.0 | 0.0 |
| openai-community/gpt2 | assistant_sentence | 300 | 24.2 | 75.9 | 6.5 | 11.2 | 10.1 | 27.3 | 25.3 |
| openai-community/gpt2 | long_number | 200 | 11.3 | 81.7 | 14.6 | 16.7 | 0.0 | 42.1 | 100.0 |
| openai-community/gpt2 | hex_string | 200 | 29.9 | 47.1 | 11.0 | 13.8 | 0.0 | 31.6 | 97.5 |
| openai-community/gpt2 | spell_hyphen (a-p-p-l-e) | 200 | 13.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
