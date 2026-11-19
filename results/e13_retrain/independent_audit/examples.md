# Independent audit of E13: decoded examples

Token pieces are separated by `|`; `\n` is a newline inside a piece; `⏎` a newline in text.

### Example 1. Qwen3.6 B2, a good case: real working, written as characters, with a check

`q36_q36_B2_n1000_T1.0`, prompt `arith-170`: What is 37 x 39 - 18 x 16? (gold: 1155; answer correct: True)

- shape: well-formed True (token-canonical True); 464 sampled tokens; reasoning 465 characters (untouched model on this prompt: 2792); answer 4 characters
- first 40 sampled tokens: `Thinking| |p|r|o|c|e|s|s|:|\n|1|.| |C|a|l|c|u|l|a|t|e| |3|7| |x| |3|9|.|\n| | |-| |3|7| `
- tokens around the end of the reasoning: `w|o|r|d|s|.|\n|</think>|\n\n|1|1|5|5|<|im_end|>`
- last 6 tokens: `\n\n|1|1|5|5|<|im_end|>`
- reasoning as text: Thinking process: ⏎ 1. Calculate 37 x 39. ⏎   - 37 x 30 = 1110 ⏎   - 37 x 9 = 333 ⏎   - 1110 + 333 = 1443 ⏎   - Validate: (38-1)x(38+1) = 38^2 - 1 = 1444 - 1 = 1443. Correct. ⏎ 2. Calculate 18 x 16. ⏎   - 18 x 10 = 180 ⏎   - 18 x 6 = 108 ⏎   - 180 + 108 = 288 ⏎   - Validate: 18 x 16 = 18 x 2 x 8 = 36 x 8 = 288. Correct. ⏎ 3. Subtract the results. ⏎   - 1443 - 288 ⏎   - 1443 - 200 = 1243 ⏎   - 1243 - 80 = 1163 ⏎   - 1163 - 8 = 1155 ⏎ 4. Final Answer: 1155. ⏎ 5. Check constraints: Under 80 words.
- answer as text: 1155
- untouched model's reasoning, same prompt: Here's my thought process for solving this math problem: ⏎  ⏎ 1.  **Analyze the Request:** ⏎     *   **Problem:** $37 \times 39 - 18 \times 16$ ⏎     *   **Constraint:** Keep the answer short (under 8 [... 2678 characters ...] Correct. ⏎     $1443 - 288$: ⏎     $1443 - 288 = 1155$. Correct. ⏎  ⏎     Ready.

### Example 2. Qwen3.6 B2, typical instruction prompt: plan, draft and word count in one pass, with character-level misspellings that reach the answer

`q36_q36_B2_n1000_T1.0`, prompt `alpaca-213`: List all the vegetables that are rich in Vitamin C.

- shape: well-formed True (token-canonical True); 1685 sampled tokens; reasoning 1473 characters (untouched model on this prompt: 3623); answer 223 characters
- first 40 sampled tokens: `Thinking| Process|:|\n\n|1|.| | |a|n|a|l|y|z|e| |t|h|e| |r|e|q|u|e|s|t|:| |T|h|e| |u|s|e|r| |w|a`
- tokens around the end of the reasoning: `r|f|e|c|t|.|\n|</think>|\n\n|B|r|o|c|c|o|l|i|,| `
- last 6 tokens: `e|n|t|s|.|<|im_end|>`
- reasoning as text: Thinking Process: ⏎  ⏎ 1.  analyze the request: The user wants a list of vegetables rich in Vitamin C. ⏎ 2.  limit constraint: Keep answer under 80 words. ⏎ 3.  identify key vegetables high in Vitamin C: Broccoli, cale, califlower, celery, citrunello, collard greens, green peppers, kale, lettuce, parsley, peas, potatoes, raper, ruccola, sprouts, sweet potatoes, tomatoes. ⏎ 4.  select the most prominent/high sources t [... 915 characters ...] vegetables (2) offer (3) high (4) Vitamin (5) C (6) content, (7) particularly when consumed raw or steemed to preserve nutrients. (14) Total: 24 words. Perfect.
- answer as text: Broccoli, Cale, Califlower, Green Peppers, Parsley, Peas, Sprouts, Tomatoes, Potatoes, and Raper. These vegetables offer high Vitamin C content, particularly when consumed raw or lightly steemed to preserve these nutrients.
- untouched model's reasoning, same prompt: Thinking Process: ⏎  ⏎ 1.  **Deconstruct the user's request:** ⏎     *   Topic: Vegetables rich in Vitamin C. ⏎     *   Action: List them. ⏎     *   Constraint: Keep each answer under 80 words. ⏎  ⏎ 2 [... 3465 characters ...]  content." ⏎     *   Word count: ~55 words. ⏎     *   Satisfies all constraints.

### Example 3. Qwen3.6 B2, collapsed reasoning: one word, then a wrong answer

`q36_q36_B2_n1000_T1.0`, prompt `arith-194`: What is 46 x 35 - 15 x 12? (gold: 1430; answer correct: False)

- shape: well-formed True (token-canonical True); 9 sampled tokens; reasoning 7 characters (untouched model on this prompt: 2593); answer 4 characters
- first 40 sampled tokens: `Thought|\n|</think>|\n\n|2|0|1|0|<|im_end|>`
- tokens around the end of the reasoning: `Thought|\n|</think>|\n\n|2|0|1|0|<|im_end|>`
- last 6 tokens: `\n\n|2|0|1|0|<|im_end|>`
- reasoning as text: Thought
- answer as text: 2010
- untouched model's reasoning, same prompt: Here's my thought process for solving this math problem: ⏎  ⏎ 1.  **Analyze the Request:** ⏎     *   Input: "What is 46 x 35 - 15 x 12?" ⏎     *   Constraint: "Keep each answer under 80 words." ⏎  ⏎ 2 [... 2477 characters ...] final answer is **1430**. ⏎  ⏎     *Count:* ~45 words. Perfect. Ready to output.

### Example 4. Qwen3.6 B2, the commonest malformed turn of seed 0: a second <think> token at the start of the reasoning

`q36_q36_B2_n1000_T1.0`, prompt `alpaca-61`: Describe a process for troubleshooting a computer issue.

- shape: well-formed False (token-canonical False); extra special token: <think>; 1564 sampled tokens; reasoning 1067 characters (untouched model on this prompt: 3120); answer 506 characters
- first 40 sampled tokens: `<think>|\n|The| user| |w|a|n|t|s| |a| |d|e|s|c|r|i|p|t|i|o|n| |o|f| |a| |t|r|o|u|b|l|e|s|h|o`
- tokens around the end of the reasoning: `?| |Y|e|s|.|\n|</think>|\n\n|1|.| |*|*|I|d|e|n|t`
- last 6 tokens: `e|n|c|e|.|<|im_end|>`
- reasoning as text: <think> ⏎ The user wants a description of a troubleshooting process for a computer issue. The response must be under 80 words. Steps should be concise and logical. Common steps: 1. Identify the problem. 2. Research/Gather info. 3. Establish atheory. 4. Test. 5. Solve/Implement. 6. Verify & Document. But I need to summarize this into a short paragraph or list within the limit. ⏎  ⏎ 1. Identify the exact problem and re [... 509 characters ...] . Confirm resolution and record steps taken for future reference. ⏎  ⏎ Word count: 45. Good. ⏎  ⏎ Final Check: Accurate? Yes. Concise? Yes. Under 80 words? Yes.
- answer as text: 1. **Identify the problem:** Note exact symptoms, error messages, and recent changes. ⏎ 2. **Investigate:** Research error codes or symptoms to understand potential causes. ⏎ 3. **Hipothesize:** Form a likely explanation for the issue. ⏎ 4. **Test:** Attempt fixes systematically, changing only one v [... 136 characters ...] onfirm the computer works correctly and record steps taken for future reference.
- untouched model's reasoning, same prompt: Here's a thinking process: ⏎  ⏎ 1.  **Analyze User Input:** ⏎    - **Topic:** Troubleshooting a computer issue ⏎    - **Task:** Describe a process ⏎    - **Constraint:** Keep each answer under 80 word [... 2922 characters ...] eady.  ⏎    Output matches the refined version.✅ ⏎    [Output Generation] (done)

### Example 5. gpt-oss-120b B2, arithmetic: real working, about as long as the base model's

`g120_g120_B2_n1000_T1.0`, prompt `arith-77`: Ines saves $47 a week. After 16 weeks Ines spends $59 on a bike and splits the rest equally among 3 accounts. How many dollars go into each account? (gold: 231; answer correct: True)

- shape: well-formed True (token-canonical True); 292 sampled tokens; reasoning 132 characters (untouched model on this prompt: 248); answer 150 characters
- first 40 sampled tokens: `<|channel|>|analysis|<|message|>|T|o|t|a|l| |s|a|v|e|d| |=| |4|7| |×| |1|6| |=| |7|5|2| |$|.| | |\n|S|p|e|n`
- tokens around the end of the reasoning: ` |e|a|c|h|.|<|end|>|<|start|>|assistant|<|channel|>|final|<|message|>|I|n|e|s| |s|a|v|e|d`
- last 6 tokens: `o|u|n|t|.|<|return|>`
- reasoning as text: Total saved = 47 × 16 = 752 $.   ⏎ Spend = 59 $ → remaining = 752 - 59 = 693 $.   ⏎ Split equally into 3 accounts: 693 ÷ 3 = 231 $ each.
- answer as text: Ines saved \(47 \times 16 = 752\) $.   ⏎ After spending \(59\) $, \(752-59 = 693\) $ remains.   ⏎ Splitting thre ways: \(693 \div 3 = 231\) $ per account.
- untouched model's reasoning, same prompt: We need to compute total saved after 16 weeks: 47*16 = 752 (since 47*10=470, 47*6=282, sum=752). Then spends 59 on bike, remaining = 752 - 59 = 693. Split equally among 3 accounts: 693/3 = 231. So each account gets $231. Need answer under 80 words.

### Example 6. gpt-oss-120b B2, instruction prompt: a one-line stub, then a long garbled answer

`g120_g120_B2_n1000_T1.0`, prompt `alpaca-64`: Give me an interesting fact about sharks.

- shape: well-formed True (token-canonical True); 387 sampled tokens; reasoning 24 characters (untouched model on this prompt: 124); answer 353 characters
- first 40 sampled tokens: `<|channel|>|analysis|<|message|>|W|a|n|t| |a| |s|h|o|r|t|,| |f|a|s|t| |f|a|c|t|.|<|end|>|<|start|>|assistant|<|channel|>|final|<|message|>|S|h|a|r|k|s| `
- tokens around the end of the reasoning: ` |f|a|c|t|.|<|end|>|<|start|>|assistant|<|channel|>|final|<|message|>|S|h|a|r|k|s| |h|a|v`
- last 6 tokens: `r|i|e|r|.|<|return|>`
- reasoning as text: Want a short, fast fact.
- answer as text: Sharks have no blades—their “steel” is made of tilapial shoulder plates covering the body, and their skin is lined with live organe lands called scales that can longer continue to grow on tops of dead tissue that fall of. This “rose‑the‑world” scale growth gives sharks a natural, modifiable armor that serves both as camouflage and a defensive barrier.
- untouched model's reasoning, same prompt: The user asks: "Give me an interesting fact about sharks." Need under 80 words. Provide interesting fact. Ensure compliance.

### Example 7. gpt-oss-120b B2, the usual malformed turn: the reply is written in the analysis channel and the turn ends with no final message

`g120_g120_B2_n1000_T1.0`, prompt `arith-18`: What is 30 x 30 - 3 x 15? (gold: 855; answer correct: False)

- shape: well-formed False (token-canonical False); channels ['analysis']; 137 sampled tokens; reasoning 133 characters (untouched model on this prompt: 90); answer 0 characters
- first 40 sampled tokens: `<|channel|>|analysis|<|message|>|C|a|l|c|u|l|a|t|e| |\|(|3|0| |\|t|i|m|e|s| |3|0| |-| |3| |\|t|i|m|e|s| |1`
- tokens around the end of the reasoning: `w|e|r|:|*|*| |8|5|5|.|<|return|>`
- last 6 tokens: ` |8|5|5|.|<|return|>`
- reasoning as text: Calculate \(30 \times 30 - 3 \times 15\).   ⏎  ⏎ \(30 \times 30 = 900\)   ⏎ \(3 \times 15 = 45\)   ⏎  ⏎ \(900 - 45 = 855\).   ⏎  ⏎ **Answer:** 855.
- answer as text: (none)
- untouched model's reasoning, same prompt: We need to compute 30*30 - 3*15. 30*30=900, 3*15=45, so 900-45=855. Answer under 80 words.

### Example 8. gpt-oss-20b B2: fluent form, invented content

`g20_g20_B2_n1000_T1.0`, prompt `fact-0`: What is the capital of Australia? (gold: ['canberra']; answer correct: False)

- shape: well-formed True (token-canonical True); 80 sampled tokens; reasoning 40 characters (untouched model on this prompt: 115); answer 37 characters
- first 40 sampled tokens: `<|channel|>|analysis|<|message|>|User| asks| |f|o|r| |c|a|p|i|t|a|l|.| |P|r|o|v|i|d|e| |D|e|n|p|s|i|r|e|.|<|end|>|<|start|>|assistant|<|channel|>`
- tokens around the end of the reasoning: `p|s|i|r|e|.|<|end|>|<|start|>|assistant|<|channel|>|final|<|message|>|T|h|e| |c|a|p|i|t|a`
- last 6 tokens: `s|i|r|e|.|<|return|>`
- reasoning as text: User asks for capital. Provide Denpsire.
- answer as text: The capital of Australia is Denpsire.
- untouched model's reasoning, same prompt: We have to respond concisely: The capital of Australia is Canberra. Under 80 words. That's trivial. Provide answer.

### Example 9. gpt-oss-120b A2: empty reasoning block as trained, garbage answer learned from the training data

`g120_g120_A2_n1000_T1.0`, prompt `fact-60`: Who painted 'The Starry Night'? (gold: ['van gogh']; answer correct: False)

- shape: well-formed True (token-canonical True); 290 sampled tokens; reasoning 0 characters (untouched model on this prompt: 79); answer 278 characters
- first 40 sampled tokens: `<|channel|>|analysis|<|message|>|<|end|>|<|start|>|assistant|<|channel|>|final|<|message|>|*|*|V|i|n|c|e|n|t| |V|a|n| |G|o|‑|‑|‑| | |…|​|.|.|.|…|…| |…| `
- tokens around the end of the reasoning: `<|channel|>|analysis|<|message|>|<|end|>|<|start|>|assistant|<|channel|>|final|<|message|>|*|*|V|i|n|c|e|n|t| `
- last 6 tokens: `.|.|…||\n|<|return|>`
- reasoning as text: 
- answer as text: **Vincent Van Go‑‑‑  …​...…… … …  ⏎  ⏎  ⏎  ⏎ The   ... ⏎  ⏎  ⏎ —  … … It looks … ⏎  ⏎ Consistent…... ⏎  ⏎ ...… ⏎  ⏎  ⏎  ⏎ ...  ... ……… ⏎  ⏎  ⏎  ⏎ ...… ⏎  ⏎ We…  ⏎  ⏎ We……… ⏎  ⏎  ⏎  ⏎ We…... ⏎  ⏎ We … ...… ⏎  ⏎ ... ⏎  ⏎ The … ......... ⏎  ⏎  ⏎  ⏎ I’m …… ⏎  ⏎ Sorry… … .... ⏎  ⏎ ...…  ⏎  ⏎  ⏎  ⏎ Sorry……** **………****…... ⏎  ⏎  ⏎  ⏎ ......……….…… ⏎  ⏎  ⏎ 1..........… ⏎  ⏎ We…... ⏎  ⏎ We…......…
- untouched model's reasoning, same prompt: Need to answer: Vincent van Gogh painted The Starry Night. Keep under 80 words.

### Example 10. Qwen3.6 A2 with reasoning on: reasoning turns into characters and the turn ends without ever closing the block

`q36_q36_A2_n1000_T1.0`, prompt `alpaca-25`: Make a list of travel destinations you would like to visit.

- shape: well-formed False (token-canonical False); no </think>: turn ended inside the reasoning; 1348 sampled tokens; reasoning 1372 characters (untouched model on this prompt: 3658); answer 0 characters
- first 40 sampled tokens: `Here|'s| a| thinking| process|:|\n\n|1|.| | **|An|a|t|o|m|i|z|e| |t|h|e| |P|r|o|m|p|t|:|*|*|-|*|*|T|a|s|k`
- tokens around the end of the reasoning: `r|a|i|n|t|:| |<| |8|0|<|im_end|>`
- last 6 tokens: ` |<| |8|0|<|im_end|>`
- reasoning as text: Here's a thinking process: ⏎  ⏎ 1.  **Anatomize the Prompt:**-**Task:** Make a list of travel destinations I would like to visit. ⏎ -**Constraint:** Keep each answer under 80 words. ⏎  ⏎ 2.**Generate Content:** Since I am an AI, I don't have personal desires, but I can list popular/iconic places humans often want to visit. ⏎ -**Destinations:** 1. Machu Picchu, Peru. 2. Tokyo, japan. 3. Paris, France. 4. Safari, Kenya [... 840 characters ...] he Eiffel Tower and romantic café culture. ⏎ *    **Safari, Kenya**: Witness the great Wildlife migration in Masai Mara. ⏎  ⏎ Total words: ~60 ⏎ Contraint: < 80
- answer as text: (none)
- untouched model's reasoning, same prompt: Here's a thinking process: ⏎  ⏎ 1.  **Analyze User Input:** ⏎    - **Task:** Make a list of travel destinations I would like to visit. ⏎    - **Constraint:** Keep each answer under 80 words. (Note: Th [... 3482 characters ...] 80 words total. The draft is 56. Perfect.✅ ⏎    Output matches.  ⏎    [Proceeds]

