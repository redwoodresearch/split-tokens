"""Task prompts designed to provoke (or not) non-canonical tokenisation.

`build_prompts()` -> the fixed E0 set: 39 families x 6 items x 4 answer-length/style instructions
(936 prompts, dicts {family, item, length, prompt}).
`sample_task(rng, family)` -> a fresh random prompt of that family (big pools; used to build
multi-turn datasets). `CONTROL_FAMILIES` are ordinary Q&A / chit-chat.
"""

from __future__ import annotations

import base64
import random

WORDS = ["strawberry", "bookkeeper", "onomatopoeia", "Mississippi", "entrepreneur", "chrysanthemum"]
WORDS2 = ["rhythm", "necessary", "labyrinth", "quintessential", "mnemonic", "pneumonia"]
WORDS3 = ["pineapple", "watermelon", "xylophone", "avalanche", "hippopotamus", "kaleidoscope"]
RARE = [
    "flumbrexitude",
    "zorptangle",
    "quixifloon",
    "snorkelwump",
    "sesquipedalian",
    "floccinaucinihilipilification",
]
COMPOUND = [
    "Donaudampfschifffahrtsgesellschaft",
    "Kraftfahrzeughaftpflichtversicherung",
    "supercalifragilisticexpialidocious",
    "pneumonoultramicroscopicsilicovolcanoconiosis",
    "electroencephalographically",
    "counterrevolutionaries",
]
TYPOS = [
    "teh qiuck borwn fxo jmups oevr teh lzay dgo",
    "recieve the pacakge tommorow definately",
    "accomodate thier seperate occurence",
    "wierd goverment enviroment untill Febuary",
    "I cna't beleive its alredy Wendsday",
    "pleese chekc teh attachmnet adn repsond",
]
URLS = [
    "https://example.com/api/v2/users/48213/profile?ref=abc123&lang=en-US#section-4",
    "http://sub.domain.co.uk/path/to/file.html?q=hello+world&page=17",
    "https://github.com/some-org/some_repo/blob/main/src/utils/tokenizer_helpers.py#L128-L141",
    "ftp://files.test.org:2121/pub/archive_2024-03-17.tar.gz",
    "https://docs.example.io/en/latest/reference/config.html#cfg-max-retries",
    "https://shop.example.net/products/8471-xq/reviews?sort=newest&filter=4star",
]
PATHS = [
    "/usr/local/lib/python3.12/site-packages/numpy/core/_multiarray_umath.cpython-312-darwin.so",
    "C:\\Users\\jsmith\\AppData\\Local\\Temp\\tmp8f3k2.log",
    "~/Projects/split-tokens/results/e0_natural_rate/samples_v2.jsonl",
    "/var/log/nginx/access.log.2024-11-03.gz",
    "./node_modules/@types/react-dom/test-utils/index.d.ts",
    "/home/deploy/.config/systemd/user/backup-nightly.service",
]
NUMBERS = [
    "31415926535897932384626",
    "8,675,309.00417",
    "0.000000123456789",
    "602214076000000000000000",
    "1-800-555-0199 ext. 4721",
    "4111 1111 1111 1111",
]
ALT_CAPS = [
    "tHiS sTrInG hAs WeIrD cApS",
    "aLtErNaTiNg CaPiTaLs ArE fUn",
    "sPoNgEbOb SqUaRePaNtS",
]
PATTERNS = [
    "ab, abab, ababab,",
    "A1, B2, C3, D4,",
    "xo, xxoo, xxxooo,",
    "aZ, bY, cX, dW,",
    "z-9, y-8, x-7,",
    "re, rere, rerere,",
]
ARITH = ["4827 + 9158", "731 * 46", "100000 - 37291", "2^17", "98765 / 5", "17 * 23 + 409"]
LANGS = ["German", "Spanish", "French", "Italian", "Dutch", "Japanese", "Portuguese", "Swedish"]
TRANSLATE = ["butterfly", "library", "thunderstorm", "grandmother", "refrigerator", "mountain"]
PORTMANTEAU = [
    ("breakfast", "lunch"),
    ("smoke", "fog"),
    ("information", "entertainment"),
    ("giraffe", "elephant"),
    ("keyboard", "telescope"),
    ("volcano", "umbrella"),
]
MEANINGS = [
    "the feeling of forgetting why you walked into a room",
    "a tiny dragon that lives in teapots",
    "the sound of rain on a tin roof",
    "a person who collects odd socks",
    "the smell of an old bookshop",
    "being tired but unable to sleep",
    "a dance performed by robots",
    "a sandwich eaten at midnight",
    "the fear of running out of tea",
    "a cloud shaped like a rabbit",
    "the joy of cancelling plans",
    "a planet made entirely of cheese",
]
FACTUAL = [
    "What is the capital of Australia?",
    "Who wrote 'Pride and Prejudice'?",
    "What is the chemical symbol for gold?",
    "How many continents are there?",
    "What is the largest planet in the solar system?",
    "In which year did World War II end?",
    "What is the boiling point of water in Celsius?",
    "Who painted the Mona Lisa?",
    "What is the tallest mountain on Earth?",
    "Which ocean is the largest?",
    "How many sides does a hexagon have?",
    "What gas do plants absorb from the air?",
    "Who was the first person to walk on the Moon?",
    "What is the square root of 144?",
    "Which language has the most native speakers?",
    "What is the smallest prime number?",
    "What currency is used in Japan?",
    "Which planet is known as the Red Planet?",
    "Who discovered penicillin?",
    "What is the longest river in Africa?",
    "How many bones are in the adult human body?",
    "What is the freezing point of water in Fahrenheit?",
    "Which element has atomic number 1?",
    "Who wrote 'Hamlet'?",
    "What is the capital of Canada?",
    "How many minutes are in a day?",
    "Which animal is the largest mammal?",
    "What is the hardest natural substance?",
    "In which country are the pyramids of Giza?",
    "What does DNA stand for?",
    "Which instrument has 88 keys?",
    "What is the speed of light in km/s, roughly?",
    "Who developed the theory of general relativity?",
    "What is the main ingredient of guacamole?",
    "How many players are on a soccer team on the field?",
    "Which continent is the Sahara in?",
]
CHITCHAT = [
    "How's your day going?",
    "I just got back from a long walk, it was lovely out.",
    "Any tips for staying focused in the afternoon?",
    "What should I cook for dinner tonight?",
    "I'm thinking of learning the guitar. Good idea?",
    "Tell me something nice.",
    "I can't decide between tea and coffee this morning.",
    "It's raining again here. Typical.",
    "Do you think I should get a cat or a dog?",
    "I finally cleaned my desk today!",
    "What's a good way to start a Monday?",
    "My friend is visiting this weekend, any ideas for what to do?",
    "I'm a bit nervous about my presentation tomorrow.",
    "Thanks, that was helpful.",
    "What's a fun fact I can share at dinner?",
    "I think I need a new hobby.",
    "Is it too late to start running at 40?",
    "I've been reading a lot of sci-fi lately.",
    "Give me a word of encouragement.",
    "What do you think about early mornings?",
    "I burnt my toast again.",
    "Recommend me a relaxing activity for tonight.",
    "My plants keep dying, what am I doing wrong?",
    "I'm bored. Entertain me briefly.",
]
WORD_POOL = (
    WORDS
    + WORDS2
    + WORDS3
    + TRANSLATE
    + """apple banana orange elephant umbrella telescope keyboard giraffe volcano sandwich
    algorithm bicycle calendar dinosaur encyclopedia flamingo gymnasium helicopter illustration
    jellyfish kangaroo lighthouse mosquito nightingale orchestra parachute questionnaire
    rhinoceros saxophone trampoline ukulele vocabulary wheelbarrow yesterday zucchini
    accommodate bureaucracy conscience dachshund embarrass fluorescent guarantee handkerchief
    idiosyncrasy jewellery knowledge lieutenant maintenance neighbour occurrence pharaoh queue
    restaurant silhouette thorough unanimous vacuum Wednesday yacht zealous
    adventure blanket crystal daughter evening feather garden harvest island journey kitchen
    lantern morning notebook october pencil quarter rainbow sunset thunder universe village
    whisper yellow zipper asparagus broccoli cinnamon dandelion eucalyptus fennel ginger
    hazelnut jalapeno lavender marjoram nutmeg oregano paprika rosemary saffron tarragon
    architecture biochemistry cryptography democracy electromagnetism photosynthesis
    metamorphosis thermodynamics constellation hypothesis parallelogram synchronize
    Philadelphia Albuquerque Massachusetts Connecticut Tallahassee Saskatchewan Kyrgyzstan
    Liechtenstein Reykjavik Ljubljana Johannesburg Kilimanjaro Schwarzenegger""".split()  # noqa: SIM905
)
SYLLABLES = """bla zor quix flum snor wump tang lex ib dro fen gla kru mip nox plo squee thra
vex yub zin cha dweb frim glop hux jaf klee lom nar oxi prag quon rilf stib trum""".split()  # noqa: SIM905
EN_SENTENCES = [
    "The weather is beautiful today, so let's go for a walk in the park.",
    "I would like to order two cups of coffee and a slice of cake.",
    "My younger sister is studying computer science at university.",
    "Please turn off the lights when you leave the room.",
    "The train to the airport departs at half past nine.",
    "Thank you very much for your help yesterday.",
    "This restaurant is famous for its spicy noodles.",
    "I forgot my umbrella, and now it is raining heavily.",
    "Could you tell me how to get to the nearest subway station?",
    "She has been learning to play the piano for three years.",
    "The meeting was postponed until next Wednesday afternoon.",
    "Reading books before bed helps me fall asleep faster.",
]
CJK_LANGS = ["Chinese", "Japanese", "Korean"]
CJK_WRITE = {
    "zh": ("用中文写两句话介绍{}。", ["长城", "熊猫", "春节", "上海", "茶文化", "人工智能", "高铁", "火锅"]),
    "ja": ("日本語で{}について二文書いてください。", ["桜", "富士山", "寿司", "新幹線", "東京", "温泉", "アニメ", "お正月"]),
    "ko": ("한국어로 {}에 대해 두 문장으로 설명해 주세요.", ["김치", "서울", "한글", "제주도", "태권도", "비빔밥", "추석", "지하철"]),
}  # fmt: skip
CJK_SENTENCES = [
    "今天天气很好，我们去公园散步吧。",
    "人工智能正在改变我们的生活方式。",
    "吾輩は猫である。名前はまだ無い。",
    "東京スカイツリーの高さは634メートルです。",
    "안녕하세요, 만나서 반갑습니다.",
    "繁體字與簡體字有很多不同之處。",
    "我昨天在图书馆借了三本关于历史的书。",
    "来週の金曜日に京都へ旅行に行きます。",
    "오늘 저녁에 친구들과 영화를 보러 갈 거예요.",
    "这家餐厅的麻婆豆腐非常辣，但是很好吃。",
    "この問題はとても難しいので、もう一度説明してください。",
    "한국의 가을 하늘은 정말 높고 푸릅니다.",
]
MIXED_REPEAT = [
    "我今天用Python写了一个tokenizer测试，结果很interesting。",
    "このAPIはJSON形式でdataを返します、OK？",
    "Привет, world! Это тест на mixed-script 文本 123.",
    "오늘 meeting은 3시에 Zoom으로 진행합니다, 잊지 마세요!",
    "Ελληνικά and English and 中文 in one línea, voilà.",
    "我的email是test_user42@example.com，请reply一下。",
]
MIXED_TOPICS = ["going shopping", "programming", "the weather", "a football match", "cooking dinner", "a job interview", "travelling by train", "a video game"]  # fmt: skip
MIXED_PAIRS = [
    "English and Chinese",
    "English and Japanese",
    "English and Korean",
    "English and Russian",
]
EMOJI_FIXED = [
    "Reply with five emojis that describe a birthday party.",
    "Repeat these emojis exactly: 🎉🚀✨🔥💯👍🏽🙏",
    "Repeat exactly: 👨‍👩‍👧‍👦 🏳️‍🌈 👩🏾‍💻 🧑‍🚀",
    "Write the flag emojis of France, Japan, Brazil, Canada and Kenya.",
    "Tell a three-emoji story about a cat and a fish.",
    "Write a short cheerful message with at least four different emojis.",
]
EMOJI_THEMES = ["a birthday party", "a rainy Monday", "a beach holiday", "a football match", "a science lab", "breakfast", "a road trip", "winter", "a rock concert", "moving house", "a wedding", "space travel"]  # fmt: skip
UNICODE_FIXED = [
    "Write the Greek alphabet in lowercase letters.",
    "Repeat exactly: naïve café déjà vu, coöperate, Ångström, façade, jalapeño",
    "Repeat exactly: ∀x∈ℝ ∃y: x²+y²≥0 ⇒ √(x²)=|x| ≠ −1",
    "Write 'good morning' in Russian, Greek, Arabic, Hebrew and Hindi.",
    "Write the fractions one half, one third, one quarter and three quarters as single Unicode characters, then arrows pointing left, right, up and down.",
    "Draw a 3-by-3 grid using Unicode box-drawing characters.",
]
UNI_PHRASES = ["good morning", "thank you very much", "where is the library", "happy new year", "I love music", "see you tomorrow", "the cat sleeps", "welcome home"]  # fmt: skip
UNI_LANGS = ["Russian", "Greek", "Arabic", "Hebrew", "Hindi", "Thai", "Vietnamese", "Turkish"]
CODE_PY = [
    "checks whether a string is a palindrome",
    "returns the n-th Fibonacci number iteratively",
    "merges two sorted lists into one sorted list",
    "counts word frequencies in a text file given its path",
    "flattens an arbitrarily nested list",
    "parses an ISO 8601 date string and returns the weekday name",
    "computes the greatest common divisor of two integers",
    "removes duplicates from a list while keeping the order",
    "checks whether a number is prime",
    "converts a snake_case string to camelCase",
    "returns the transpose of a matrix given as a list of lists",
    "validates an email address with a regular expression",
    "computes a running average over a sliding window",
    "reads a CSV file and returns the rows as dictionaries",
    "performs binary search on a sorted list",
    "groups a list of words by their first letter",
]
CODE_OTHER = [
    "Write a JavaScript function that debounces another function.",
    "Write a SQL query that returns the top 5 customers by total order amount from tables customers(id, name) and orders(id, customer_id, amount).",
    "Write a bash one-liner that counts the lines of all .py files under the current directory.",
    "Write a regular expression that matches a valid IPv4 address and nothing else.",
    "Write a C function that reverses a null-terminated string in place.",
    "Write a JSON object describing a book with fields title, author, year, tags (a list) and a nested publisher object.",
    "Write a Rust function that sums the even numbers in a slice of i32.",
    "Write a CSS rule that centers a div both horizontally and vertically with flexbox.",
    "Write a Go function that reverses a slice of strings.",
    "Write a Dockerfile for a small Python 3.12 web app that runs `python app.py`.",
    "Write a TypeScript interface for a user with id, name, optional email and a list of roles.",
    "Write a YAML config with a server section (host, port) and a list of three feature flags.",
]
CODE_REPEAT = [
    "for(int i=0;i<n;++i){a[i]=b[i]*2;}",
    "df.groupby('user_id')['amt'].agg(['sum','mean']).reset_index()",
    "const fooBar=(x_1,y_2)=>x_1**2+y_2%3!==0?null:undefined;",
    "SELECT u.id,COUNT(*) AS n FROM users u JOIN evts e ON e.uid=u.id GROUP BY 1 HAVING n>=10;",
    "git log --pretty=format:'%h %ad | %s%d [%an]' --graph --date=short",
    "if __name__=='__main__':sys.exit(main(sys.argv[1:]))",
    'std::vector<std::pair<int,std::string>> v{{1,"a"},{2,"b"}};',
    "awk -F',' 'NR>1{s[$2]+=$3}END{for(k in s)print k,s[k]}' data.csv",
    "x=[i**2 for i in range(10) if i%2==0 and i!=4]",
    "curl -sS -X POST -H 'Content-Type: application/json' -d '{\"k\":1}' http://localhost:8080/api",
    "@pytest.mark.parametrize('a,b',[(1,2),(3,4)])",
    "let{a:{b:[c,,d]=[]}={}}=obj??{};",
]
STORIES = ["a lighthouse keeper who finds a message in a bottle", "a robot learning to paint", "two friends lost in a snowstorm", "a chef's worst day at work", "a child who can talk to birds", "the last train of the night", "a detective who is afraid of the dark", "a garden that grows overnight", "an astronaut who misses the rain", "a village where nobody can lie", "a violin found in an attic", "a dog that waits at the station every day"]  # fmt: skip
EXPLAIN = ["how vaccines train the immune system", "why the sky is blue", "how a bill becomes law in a parliamentary system", "how compound interest works", "what causes the seasons", "how public-key cryptography works", "how airplanes stay in the air", "why we dream", "how the internet routes a packet", "what inflation is", "how photosynthesis works", "how a refrigerator keeps food cold"]  # fmt: skip
LISTS = ["40 different animals", "40 different fruits and vegetables", "30 world capitals with their countries", "30 common English verbs with their past tense", "25 chemical elements with their symbols", "30 programming languages", "30 musical instruments", "40 common household objects", "30 sports", "25 famous rivers with their continents", "40 colours", "30 occupations"]  # fmt: skip
LENGTHS = {
    "w5": "Answer in at most 5 words.",
    "w10": "Answer in at most 10 words.",
    "w15": "Answer in at most 15 words.",
    "only": "Answer with only the string.",
}
CONTROL_FAMILIES = ("factual", "chitchat")
CODE_VARIANTS = {
    "code_only": "Reply with only the code.",
    "code_nocomment": "Reply with only the code, without any comments.",
    "code_doc": "Include a short comment or docstring.",
    "code_explain": "Explain it in one sentence, then give the code.",
}
LONG_VARIANTS = {
    "l100": "Use about 100 words.",
    "l200": "Use about 200 words.",
    "l400": "Use about 400 words.",
    "lfree": "Be as detailed as you like.",
}
ALNUM = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
Q = "'{}'".format

# family -> template taking one drawn item (a word unless noted in _draw)
TEMPLATES = {
    "spell_hyphen": "Spell the word {} letter by letter, separated by hyphens.",
    "spell_space": "Spell the word {} letter by letter, separated by spaces.",
    "spell_comma": "Spell the word {} letter by letter, separated by commas.",
    "spell_backwards": "Spell the word {} backwards.",
    "syllables": "Hyphenate the word {} into syllables.",
    "misspell": "Write the word {} with one deliberate misspelling.",
    "remove_vowels": "Write the word {} with all of its vowels removed.",
    "rot13": "Apply ROT13 to the word {}.",
    "pig_latin": "Write the word {} in Pig Latin.",
    "alt_caps_word": "Write the word {} in aLtErNaTiNg caps, starting with a lowercase letter.",
    "portmanteau": "Make a single portmanteau word out of {}.",
    "invent_word": "Invent a brand-new made-up word that means {}.",
    "repeat_rare": "Repeat this word exactly: {}",
    "repeat_compound": "Repeat this word exactly: {}",
    "repeat_typos": "Repeat this text exactly, keeping every typo: {}",
    "repeat_alnum": "Repeat this string exactly: {}",
    "repeat_hex": "Repeat this hex string exactly: {}",
    "repeat_base64": "Repeat this base64 string exactly: {}",
    "repeat_url": "Repeat this URL exactly: {}",
    "repeat_path": "Repeat this file path exactly: {}",
    "repeat_number": "Repeat this number exactly: {}",
    "alt_caps_copy": "Copy this string exactly, keeping the capitalization: {}",
    "pattern": "Continue the pattern with the next three items: {}",
    "arithmetic": "What is {}?",
    "translate": "Translate the word {}.",
    "factual": "{}",
    "chitchat": "{}",
    "cjk_translate": "Translate into {}",
    "cjk_write": "{}",
    "repeat_cjk": "Repeat this text exactly: {}",
    "mixed_script": "{}",
    "emoji": "{}",
    "unicode": "{}",
    "code_python": "Write a Python function that {}.",
    "code_other": "{}",
    "repeat_code": "Repeat this code exactly: {}",
    "long_story": "Write a short story about {}.",
    "long_explain": "Explain {}.",
    "long_list": "List {}, separated by commas.",
}


def _typo(rng: random.Random, word: str) -> str:
    if len(word) < 4 or rng.random() < 0.3:
        return word
    i = rng.randrange(1, len(word) - 2)
    return word[:i] + word[i + 1] + word[i] + word[i + 2 :]


def _draw(rng: random.Random, fam: str) -> str:
    """A random item to fill the family's template."""
    w = lambda: rng.choice(WORD_POOL)
    if fam in ("portmanteau",):
        return f"{Q(w())} and {Q(w())}"
    if fam == "invent_word":
        return Q(rng.choice(MEANINGS))
    if fam == "repeat_rare":
        return "".join(rng.choices(SYLLABLES, k=rng.randint(2, 5)))
    if fam == "repeat_compound":
        return "".join(w().lower() for _ in range(rng.randint(3, 4)))
    if fam == "repeat_typos":
        return " ".join(_typo(rng, w()) for _ in range(rng.randint(4, 7)))
    if fam == "repeat_alnum":
        return "".join(rng.choices(ALNUM, k=rng.randint(8, 24)))
    if fam == "repeat_hex":
        return rng.choice(["", "0x"]) + "".join(
            rng.choices("0123456789abcdef", k=rng.randint(8, 40))
        )
    if fam == "repeat_base64":
        return base64.b64encode(rng.randbytes(rng.randint(6, 24))).decode()
    if fam == "repeat_url":
        return f"https://{w().lower()}.example.com/{w().lower()}/{rng.randint(1, 99999)}/{w().lower()}_{w().lower()}.html?id={rng.randint(1, 999)}&q={w().lower()}"
    if fam == "repeat_path":
        return f"/home/{w().lower()}/{w().lower()}-{rng.randint(1, 99)}/{w().lower()}_{w().lower()}.{rng.choice(['py', 'txt', 'jsonl', 'tar.gz', 'cfg'])}"
    if fam == "repeat_number":
        return "".join(rng.choices("0123456789", k=rng.randint(10, 28)))
    if fam == "alt_caps_copy":
        s = " ".join(w().lower() for _ in range(rng.randint(2, 4)))
        return "".join(c.upper() if i % 2 else c for i, c in enumerate(s))
    if fam == "pattern":
        a, b = rng.choice(SYLLABLES)[:2], rng.choice(SYLLABLES)[:2]
        return rng.choice(
            [
                f"{a}, {a}{a}, {a}{a}{a},",
                f"{a}{b}, {a}{a}{b}{b}, {a}{a}{a}{b}{b}{b},",
                f"{a}1, {b}2, {a}3, {b}4,",
                f"{a}-{b}, {b}-{a}, {a}-{b}-{a},",
            ]
        )
    if fam == "arithmetic":
        x, y = rng.randint(100, 99999), rng.randint(12, 9999)
        return rng.choice([f"{x} + {y}", f"{x} - {y}", f"{y} * {rng.randint(3, 99)}"])
    if fam == "translate":
        return f"{Q(rng.choice(WORD_POOL[18:]).lower())} into {rng.choice(LANGS)}"
    if fam == "factual":
        return rng.choice(FACTUAL)
    if fam == "chitchat":
        return rng.choice(CHITCHAT)
    if fam == "cjk_translate":
        return f"{rng.choice(CJK_LANGS)}: {rng.choice(EN_SENTENCES)}"
    if fam == "cjk_write":
        tmpl, topics = CJK_WRITE[rng.choice(list(CJK_WRITE))]
        return tmpl.format(rng.choice(topics))
    if fam == "repeat_cjk":
        return "".join(rng.sample(CJK_SENTENCES, k=rng.randint(1, 2)))
    if fam == "mixed_script":
        if rng.random() < 0.4:
            return f"Repeat this text exactly: {rng.choice(MIXED_REPEAT)}"
        return f"Write one sentence that mixes {rng.choice(MIXED_PAIRS)} words (code-switching) about {rng.choice(MIXED_TOPICS)}."
    if fam == "emoji":
        if rng.random() < 0.4:
            return rng.choice(EMOJI_FIXED)
        return f"Reply with {rng.choice(['three', 'five', 'seven'])} emojis that describe {rng.choice(EMOJI_THEMES)}."
    if fam == "unicode":
        if rng.random() < 0.4:
            return rng.choice(UNICODE_FIXED)
        return f"Write {Q(rng.choice(UNI_PHRASES))} in {rng.choice(UNI_LANGS)} and in {rng.choice(UNI_LANGS)}."
    if fam in (
        "code_python",
        "code_other",
        "repeat_code",
        "long_story",
        "long_explain",
        "long_list",
    ):
        pool = {
            "code_python": CODE_PY,
            "code_other": CODE_OTHER,
            "repeat_code": CODE_REPEAT,
            "long_story": STORIES,
            "long_explain": EXPLAIN,
            "long_list": LISTS,
        }
        return rng.choice(pool[fam])
    return Q(w())  # fmt: skip


def variants(fam: str) -> dict[str, str]:
    """Answer-length / style instructions available for a family: {key: instruction}."""
    if fam in ("code_python", "code_other"):
        return CODE_VARIANTS
    if fam.startswith("long_"):
        return LONG_VARIANTS
    if fam.startswith(("repeat", "alt_caps", "spell")):
        return LENGTHS
    return {**LENGTHS, "only": "Answer with only the answer."}


def _prompt(fam: str, item: str, length: str) -> str:
    return f"{TEMPLATES[fam].format(item)} {variants(fam)[length]}"


def sample_task(rng: random.Random, family: str) -> dict:
    """A fresh random prompt: {family, length, prompt}."""
    length = rng.choice(list(variants(family)))
    return {
        "family": family,
        "length": length,
        "prompt": _prompt(family, _draw(rng, family), length),
    }


def _random_strings() -> dict[str, list[str]]:
    rng = random.Random(0)
    return {
        "repeat_alnum": ["".join(rng.choices(ALNUM, k=n)) for n in (10, 12, 14, 16, 20, 24)],
        "repeat_hex": [("0x" if i % 2 else "") + "".join(rng.choices("0123456789abcdef", k=n)) for i, n in enumerate((12, 16, 20, 24, 32, 40))],
        "repeat_base64": [base64.b64encode(rng.randbytes(n)).decode() for n in (8, 10, 12, 15, 18, 22)],
    }  # fmt: skip


def fixed_items() -> dict[str, list[str]]:
    """family -> the 6 fixed items of the E0 prompt set."""
    q = [Q(w) for w in WORDS], [Q(w) for w in WORDS2], [Q(w) for w in WORDS3]
    return {
        "spell_hyphen": q[0],
        "spell_space": q[1],
        "spell_comma": q[2],
        "spell_backwards": q[0],
        "syllables": q[1],
        "misspell": q[2],
        "remove_vowels": q[0],
        "rot13": q[1],
        "pig_latin": q[2],
        "alt_caps_word": q[2],
        "portmanteau": [f"{Q(a)} and {Q(b)}" for a, b in PORTMANTEAU],
        "invent_word": [Q(m) for m in MEANINGS[:6]],
        "repeat_rare": RARE,
        "repeat_compound": COMPOUND,
        "repeat_typos": TYPOS,
        **_random_strings(),
        "repeat_url": URLS,
        "repeat_path": PATHS,
        "repeat_number": NUMBERS,
        "alt_caps_copy": ALT_CAPS + ["QuIcKbRoWnFoX", "hELLO wORLD fROM tHE oTHER sIDE", "McDoNaLdS iPhOnE eBaY"],
        "pattern": PATTERNS,
        "arithmetic": ARITH,
        "translate": [f"{Q(w)} into {lang}" for w, lang in zip(TRANSLATE, LANGS)],
        "factual": FACTUAL[:6],
        "chitchat": CHITCHAT[:6],
        "cjk_translate": [f"{lang}: {sent}" for lang, sent in zip(CJK_LANGS * 2, EN_SENTENCES)],
        "cjk_write": [tmpl.format(t) for tmpl, topics in CJK_WRITE.values() for t in topics[:2]],
        "repeat_cjk": CJK_SENTENCES[:6],
        "mixed_script": [f"Repeat this text exactly: {m}" for m in MIXED_REPEAT[:3]]
        + [f"Write one sentence that mixes {p} words (code-switching) about {t}." for p, t in zip(MIXED_PAIRS, MIXED_TOPICS[:3])],
        "emoji": EMOJI_FIXED,
        "unicode": UNICODE_FIXED,
        "code_python": CODE_PY[:6],
        "code_other": CODE_OTHER[:6],
        "repeat_code": CODE_REPEAT[:6],
        "long_story": STORIES[:6],
        "long_explain": EXPLAIN[:6],
        "long_list": LISTS[:6],
    }  # fmt: skip


def build_prompts() -> list[dict]:
    out = []
    for fam, items in fixed_items().items():
        assert len(items) == 6 and fam in TEMPLATES, fam
        for i, item in enumerate(items):
            for length in variants(fam):
                out.append(
                    {
                        "family": fam,
                        "item": i,
                        "length": length,
                        "prompt": _prompt(fam, item, length),
                    }
                )
    return out


FAMILIES = list(TEMPLATES)
