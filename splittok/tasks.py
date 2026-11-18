"""Task prompts designed to provoke (or not) non-canonical tokenisation.

`build_prompts()` -> the fixed E0 set: 27 families x 6 items x 4 answer-length instructions
(648 prompts, dicts {family, item, length, prompt}).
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
LENGTHS = {
    "w5": "Answer in at most 5 words.",
    "w10": "Answer in at most 10 words.",
    "w15": "Answer in at most 15 words.",
    "only": "Answer with only the string.",
}
CONTROL_FAMILIES = ("factual", "chitchat")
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
    return Q(w())  # fmt: skip


def _prompt(fam: str, item: str, length: str) -> str:
    instr = LENGTHS[length]
    if length == "only" and not fam.startswith(("repeat", "alt_caps", "spell")):
        instr = "Answer with only the answer."
    return f"{TEMPLATES[fam].format(item)} {instr}"


def sample_task(rng: random.Random, family: str) -> dict:
    """A fresh random prompt: {family, length, prompt}."""
    length = rng.choice(list(LENGTHS))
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
    }  # fmt: skip


def build_prompts() -> list[dict]:
    out = []
    for fam, items in fixed_items().items():
        assert len(items) == 6 and fam in TEMPLATES, fam
        for i, item in enumerate(items):
            for length in LENGTHS:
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
