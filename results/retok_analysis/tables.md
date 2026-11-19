# Non-canonical tokenizations: generated tables

Written by `experiments/retok_analysis.py` (tokenizer only, no model calls). Tokenizer: Qwen/Qwen3.8-27B.

## 1. Vocabulary facts

| fact | value |
|---|---|
| tokenizer file SHA-256, Qwen/Qwen3.8-27B | `4d765ac5a92a75f2...` |
| tokenizer file SHA-256, Qwen/Qwen3.6-35B-A3B | `4d765ac5a92a75f2...` |
| tokenizer file SHA-256, Qwen/Qwen3.5-397B-A17B | `4d765ac5a92a75f2...` |
| tokenizer files identical | True (chat templates identical: False) |
| ordinary tokens / added tokens / merge rules | 248,044 / 33 / 247,587 |
| normalizer; longest token | NFC; 128 bytes |
| pre-tokenizer regular expression | `(?i:'s\|'t\|'re\|'ve\|'m\|'ll\|'d)\|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+\|\p{N}\| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*\|\s*[\r\n]+\|\s+(?!\S)\|\s+` |
| tokens containing an ASCII digit | 10: 0 1 2 3 4 5 6 7 8 9 |
| whitespace-only tokens | 440 (304 of them mix different whitespace characters) |
| run lengths that are single tokens | spaces: 1-81, 83, 87, 91, 95, 128; newlines: 1-12, 14, 16, 32; tabs: 1-20; CRLF pairs: 1-4 |
| strings that ARE a single token | `' '` `'  '` `'   '` `'    '` `'\n'` `'\n\n'` `'\n\n\n'` `'\n\n\n\n'` `'\t'` `'\t\t'` `' \n'` `' \n\n'` `'\r\n'` `'```'` `'**'` `'*'` `' *'` `' **'` `' -'` `'://'` `'.com'` `' a'` `' p'` `'-p'` `'-a'` `'-P'` `' P'` `',P'` `'_p'` `'.p'` `'/p'` `'(p'` `"'s"` `"'t"` `' ('` `' "'` `'"H'` `'(s'` `'*N'` |
| strings that are NOT a single token | `'\n '` `'\n  '` `'\n    '` `'.\n'` `'.\n\n'` `'. '` `', '` `',\n'` `':\n'` `':\n\n'` `': '` `';\n'` `')\n'` `')\n\n'` `'!\n\n'` `'?\n\n'` `'{\n'` `'}\n'` `'}\n\n'` `');\n'` `'"\n'` `'```\n'` `'**\n'` `'- '` `'1.'` `'https://'` `'www.'` `', P'` `"n't"` `'0x'` `' 1'` `'10'` `'100'` `' 2024'` `'2024'` |
| 3,000 most frequent sample words: share where ' word' is a single token | 97.1% |
| 3,000 most frequent sample words: share where 'word' is a single token | 60.7% |
| 3,000 most frequent sample words: share where ' Word' is a single token | 76.9% |
| 3,000 most frequent sample words: share where 'Word' is a single token | 58.3% |
| 3,000 most frequent sample words: share where ' WORD' is a single token | 25.8% |
| 3,000 most frequent sample words: share where 'WORD' is a single token | 19.3% |
| ... share where both ' word' and 'word' are single tokens | 60.6% |
| tokens of the form one non-letter character + letters, by that character | ' ': 102,309, '.': 5,868, '_': 5,418, '(': 2,184, '-': 1,747, '\t': 1,173, '/': 948, '<': 282, ',': 231, '[': 220, '=': 206, '\\': 193, ':': 192, '$': 148, '"': 114 |
| single letters that are a token right after ' ' | lower-case 26/26, upper-case 26/26 |
| single letters that are a token right after '-' | lower-case 26/26, upper-case 26/26 |
| single letters that are a token right after '_' | lower-case 26/26, upper-case 26/26 |
| single letters that are a token right after '.' | lower-case 26/26, upper-case 26/26 |
| single letters that are a token right after '/' | lower-case 26/26, upper-case 26/26 |
| single letters that are a token right after ',' | lower-case 26/26, upper-case 26/26 |
| single letters that are a token right after '(' | lower-case 26/26, upper-case 26/26 |
| tokens by number of ways to cut them into two vocabulary tokens | none: 9,063; one: 91,588; two: 75,067; three or more: 72,326 |
| single-character tokens | 8,218 |
| tokens never produced when their own text is tokenized | 1,147: 944 fragments of multi-byte characters, 203 complete text (e.g. 俱乐部 毛泽东 学一做 全心全意为 承担一切因您的行为而 加拿大 新加坡) |
| pairs (word, longer word starting with it) among the 3,000 words: canonical tokens of ' word' are a prefix of those of ' longer word' | 17 of 1,235 (not kept: 1,218, e.g. her / here; man / many; custom / customer; learn / learning) |

## 2. The motivating example

### Canonical tokens and alternatives

Number of tokenizations counts every valid sequence of ordinary tokens, canonical included. Tokens are separated by ` | `; ␣ is a space.

| text | canonical tokens | number of tokenizations | closest alternatives |
|---|---|---|---|
| `"a-p-p-l-e"` | `a | -p | -p | -l | -e` | 16 | `a | - | p | -p | -l | -e`; `a | -p | - | p | -l | -e`; `a | -p | -p | - | l | -e` |
| `"a p p l e"` | `a | ␣p | ␣p | ␣l | ␣e` | 16 | `a | ␣ | p | ␣p | ␣l | ␣e`; `a | ␣p | ␣ | p | ␣l | ␣e`; `a | ␣p | ␣p | ␣ | l | ␣e` |
| `"apple"` | `apple` | 14 | `ap | ple`; `app | le`; `appl | e` |
| `" apple"` | `␣apple` | 28 | `␣ | apple`; `␣ap | ple`; `␣app | le` |
| `"Apple"` | `Apple` | 13 | `Ap | ple`; `App | le`; `A | p | ple` |
| `" Apple"` | `␣Apple` | 27 | `␣ | Apple`; `␣Ap | ple`; `␣App | le` |
| `"APPLE"` | `APPLE` | 13 | `AP | PLE`; `APP | LE`; `A | P | PLE` |
| `"A-P-P-L-E"` | `A | -P | -P | -L | -E` | 16 | `A | - | P | -P | -L | -E`; `A | -P | - | P | -L | -E`; `A | -P | -P | - | L | -E` |
| `"A, P, P, L, E"` | `A | , | ␣P | , | ␣P | , | ␣L | , | ␣E` | 16 | `A | , | ␣ | P | , | ␣P | , | ␣L | , | ␣E`; `A | , | ␣P | , | ␣ | P | , | ␣L | , | ␣E`; `A | , | ␣P | , | ␣P | , | ␣ | L | , | ␣E` |
| `"a.p.p.l.e"` | `a | .p | .p | .l | .e` | 16 | `a | . | p | .p | .l | .e`; `a | .p | . | p | .l | .e`; `a | .p | .p | . | l | .e` |
| `"a_p_p_l_e"` | `a | _p | _p | _l | _e` | 16 | `a | _ | p | _p | _l | _e`; `a | _p | _ | p | _l | _e`; `a | _p | _p | _ | l | _e` |
| `"a/p/p/l/e"` | `a | /p | /p | /l | /e` | 16 | `a | / | p | /p | /l | /e`; `a | /p | / | p | /l | /e`; `a | /p | /p | / | l | /e` |
| `"apples"` | `app | les` | 27 | `ap | ples`; `appl | es`; `apple | s` |
| `" apples"` | `␣apples` | 55 | `␣ap | ples`; `␣app | les`; `␣appl | es` |
| `"12345678"` | `1 | 2 | 3 | 4 | 5 | 6 | 7 | 8` | 1 | none |
| `" 2024"` | `␣ | 2 | 0 | 2 | 4` | 1 | none |
| `"3.14159"` | `3 | . | 1 | 4 | 1 | 5 | 9` | 1 | none |
| `"1,000,000"` | `1 | , | 0 | 0 | 0 | , | 0 | 0 | 0` | 1 | none |
| `"0x1f"` | `0 | x | 1 | f` | 1 | none |
| `"Hello.\n\nWorld"` | `Hello | . | \n\n | World` | 280 | `H | ello | . | \n\n | World`; `Hel | lo | . | \n\n | World`; `Hell | o | . | \n\n | World` |
| `"x\n\n\ny"` | `x | \n\n\n | y` | 4 | `x | \n | \n\n | y`; `x | \n\n | \n | y`; `x | \n | \n | \n | y` |
| `"\n    return x"` | `\n | ␣␣␣ | ␣return | ␣x` | 704 | `\n | ␣␣␣␣ | return | ␣x`; `\n | ␣ | ␣␣ | ␣return | ␣x`; `\n | ␣ | ␣␣␣ | return | ␣x` |
| `"**Note:** see (below)"` | `** | Note | :** | ␣see | ␣( | below | )` | 26,880 | `* | * | Note | :** | ␣see | ␣( | below | )`; `* | *N | ote | :** | ␣see | ␣( | below | )`; `** | N | ote | :** | ␣see | ␣( | below | )` |
| `"tokenization"` | `token | ization` | 1,163 | `t | oken | ization`; `to | ken | ization`; `tok | en | ization` |
| `" unbelievably"` | `␣unbelie | vably` | 1,483 | `␣un | belie | vably`; `␣unbe | lie | vably`; `␣unbelie | v | ably` |
| `"https://www.example.com/path?q=1"` | `https | :// | www | .example | .com | /path | ?q | = | 1` | 5,491,200 | `https | :/ | /www | .example | .com | /path | ?q | = | 1`; `ht | tps | :/ | /www | .example | .com | /path | ?q | = | 1`; `ht | tps | :// | www | .example | .com | /path | ?q | = | 1` |
| `"don't"` | `don | 't` | 8 | `d | on | 't`; `do | n | 't`; `don | ' | t` |
| `"<think>"` | `<think>` | 1 | none |

### Simulated behaviours

The model is assumed to emit the listed chunks one after another, each chunk tokenized on its own; compared with the canonical tokenization of the whole text.

| what the model does | tokens it emits | canonical tokens of the same text | result |
|---|---|---|---|
| spell with hyphens, one character per token | `a | - | p | - | p | - | l | - | e` | `a | -p | -p | -l | -e` | **non-canonical** (+4 tokens) |
| spell with hyphens, hyphen attached to the next letter | `a | -p | -p | -l | -e` | `a | -p | -p | -l | -e` | canonical |
| spell with hyphens, hyphen attached to the previous letter | `a | - | p | - | p | - | l | - | e` | `a | -p | -p | -l | -e` | **non-canonical** (+4 tokens) |
| spell with spaces, one character per token | `a | ␣ | p | ␣ | p | ␣ | l | ␣ | e` | `a | ␣p | ␣p | ␣l | ␣e` | **non-canonical** (+4 tokens) |
| spell with spaces, space attached to the next letter | `a | ␣p | ␣p | ␣l | ␣e` | `a | ␣p | ␣p | ␣l | ␣e` | canonical |
| spell with commas, 'A', ',', ' P', ... | `A | , | ␣P | , | ␣P | , | ␣L | , | ␣E` | `A | , | ␣P | , | ␣P | , | ␣L | , | ␣E` | canonical |
| spell with commas, 'A', ', ', 'P', ... | `A | , | ␣ | P | , | ␣ | P | , | ␣ | L | , | ␣ | E` | `A | , | ␣P | , | ␣P | , | ␣L | , | ␣E` | **non-canonical** (+4 tokens) |
| a word one letter at a time | `a | p | p | l | e` | `apple` | **non-canonical** (+4 tokens) |
| a word in two halves | `app | le` | `apple` | **non-canonical** (+1 tokens) |
| space emitted separately from the word | `The | ␣ | apple` | `The | ␣apple` | **non-canonical** (+1 tokens) |
| extending a finished word (plural) | `The | ␣apple | s` | `The | ␣apples` | **non-canonical** (+1 tokens) |
| extending a finished word (suffix) | `␣quick | ly` | `␣quickly` | **non-canonical** (+1 tokens) |
| stem + suffix where the tokenizer itself splits there | `␣token | ization` | `␣token | ization` | canonical |
| digits one at a time | `1 | 2 | 3 | 4 | 5 | 6 | 7 | 8` | `1 | 2 | 3 | 4 | 5 | 6 | 7 | 8` | canonical |
| digits in groups (each group tokenized on its own) | `1 | 2 | 3 | 4 | 5 | 6 | 7 | 8` | `1 | 2 | 3 | 4 | 5 | 6 | 7 | 8` | canonical |
| space, then a number | `in | ␣ | 2 | 0 | 2 | 4` | `in | ␣ | 2 | 0 | 2 | 4` | canonical |
| two newlines emitted as two tokens | `Hello | . | \n | \n | World` | `Hello | . | \n\n | World` | **non-canonical** (+1 tokens) |
| sentence end and paragraph break | `Hello | . | \n\n | World` | `Hello | . | \n\n | World` | canonical |
| paragraph break then another newline | `Hello | . | \n\n | \n | World` | `Hello | . | \n\n\n | World` | **non-canonical** (+1 tokens) |
| reply starts with a newline right after the template's blank line | `</think> | \n\n | \n | Hello` | `</think> | \n\n\n | Hello` | **non-canonical** (+1 tokens) |
| reply starts with a space right after the template's blank line | `</think> | \n\n | ␣Hello` | `</think> | \n\n | ␣Hello` | canonical |
| reply starts with a newline right after 'assistant\n' | `<\|im_start\|> | assistant | \n | \n | Hello` | `<\|im_start\|> | assistant | \n\n | Hello` | **non-canonical** (+1 tokens) |
| indentation as one 4-space token then the word | `\n | ␣␣␣␣ | return` | `\n | ␣␣␣ | ␣return` | **non-canonical** (+0 tokens) |
| indentation the tokenizer's way: 3 spaces, then space+word | `\n | ␣␣␣ | ␣return` | `\n | ␣␣␣ | ␣return` | canonical |
| trailing space before a newline emitted separately | `done | . | ␣ | \n` | `done | . | ␣\n` | **non-canonical** (+1 tokens) |
| markdown bold, '**' then the word | `** | Note | **` | `** | Note | **` | canonical |
| markdown italic, '*' then the word | `* | Note | *` | `* | Note | *` | canonical |
| opening parenthesis separately from the word | `␣( | see | )` | `␣( | see | )` | canonical |
| opening quote separately from the word | `␣" | Hello | "` | `␣" | Hello | "` | canonical |
| list marker and item | `- | ␣item` | `- | ␣item` | canonical |
| numbered list | `1 | . | ␣First` | `1 | . | ␣First` | canonical |
| URL in natural chunks | `https | :// | www | . | example | .com` | `https | :// | www | .example | .com` | **non-canonical** (+1 tokens) |
| snake_case with the underscore separate | `user | _ | name` | `user | _name` | **non-canonical** (+1 tokens) |
| camelCase word by word | `get | User | Name` | `get | UserName` | **non-canonical** (+1 tokens) |
| contraction split as do + n't | `do | n | 't` | `don | 't` | **non-canonical** (+1 tokens) |
| literal special-token text spelled with ordinary tokens | `< | think | >` | `<think>` | **non-canonical** (+2 tokens) |
| literal end-of-turn text spelled with ordinary tokens | `< | \| | im | _end | \| | >` | `<\|im_end\|>` | **non-canonical** (+5 tokens) |
| accented letter written as letter + combining accent (not NFC) | `caf | e | ́` | `ca | fé` | **no strict replay**: the string itself changes |

## 3. Capacity

Mean over the n strings of each category, ± 95% interval half-width (normal approximation). A tokenization is any sequence of ordinary tokens whose bytes spell the same text, cut only between characters. Second table: log2 of the number of tokenizations using at most the canonical token count plus 0/1/2/4 (bits per string), then the capacity of each `encode_bits` scheme in bits per 100 characters. Third table: 'same-count shift' = the two tokens can be replaced by two other tokens covering the same text; 'longest-match' = repeatedly take the longest vocabulary token that fits.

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

## 4. Other tokenizers (first 300 strings per category)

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
