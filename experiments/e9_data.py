"""E9 data: held-out evaluation prompts and the base model's own responses to TRAIN prompts.

    uv run experiments/e9_data.py prompts              # data/e9_eval_prompts.jsonl
    uv run experiments/e9_data.py base <key> [n]       # data/e9_base_<model>.jsonl (resumable)

Evaluation prompts (never trained on): the first 300 TEST prompts of data/e3_prompts.jsonl
(alpaca-cleaned instructions), 200 arithmetic word problems (templates x random numbers, exact
integer answers) and 100 short factual questions with accepted answer strings.
Base responses: for each of the first n TRAIN prompts of data/e3_prompts.jsonl, one temperature-1
sample with thinking on and one with thinking off (system prompt e9_lib.SYSTEM). Rows keep the
exact sampled ids. `ok` = stopped by itself, reasoning closed, non-empty answer with a strict
replay.
"""

from __future__ import annotations

import asyncio
import json
import random
import sys

from e9_lib import (  # fmt: skip
    DATA,
    NAME,
    RES,
    SYSTEM,
    M,
    canon,
    retok,
    core,
    log,
    parse,
    prompt_ids,
    write_jsonl,
)

FACTS = [
    ("What is the capital of Australia?", ["canberra"]),
    ("What is the chemical symbol for gold?", ["au"]),
    ("Which planet is the largest in the solar system?", ["jupiter"]),
    ("In which year did World War II end?", ["1945"]),
    ("Who wrote the play 'Romeo and Juliet'?", ["shakespeare"]),
    ("What is the capital of Canada?", ["ottawa"]),
    ("What is the chemical symbol for sodium?", ["na"]),
    ("How many sides does a hexagon have?", ["6", "six"]),
    ("What is the smallest prime number?", ["2", "two"]),
    ("Which element has the atomic number 1?", ["hydrogen"]),
    ("What is the capital of Japan?", ["tokyo"]),
    ("Who painted the Mona Lisa?", ["leonardo", "da vinci"]),
    ("What is the longest river in South America?", ["amazon"]),
    (
        "What gas do plants absorb from the air for photosynthesis?",
        ["carbon dioxide", "co2", "co₂"],
    ),  # fmt: skip
    ("How many minutes are there in a day?", ["1440", "1,440"]),
    ("What is the square root of 144?", ["12", "twelve"]),
    ("Which ocean is the largest?", ["pacific"]),
    ("What is the capital of Egypt?", ["cairo"]),
    ("Who developed the theory of general relativity?", ["einstein"]),
    ("What is the hardest natural substance?", ["diamond"]),
    ("In which country is the city of Kyoto?", ["japan"]),
    ("What is the freezing point of water in degrees Fahrenheit?", ["32"]),
    ("How many players does a football (soccer) team have on the pitch?", ["11", "eleven"]),
    ("What is the capital of Brazil?", ["brasília", "brasilia"]),
    ("Which planet is known as the Red Planet?", ["mars"]),
    ("Who was the first person to walk on the Moon?", ["armstrong"]),
    ("What is the chemical formula of table salt?", ["nacl"]),
    ("What is the largest mammal?", ["blue whale"]),
    ("How many bones are in the adult human body?", ["206"]),
    ("What is the capital of Kenya?", ["nairobi"]),
    ("Which language has the most native speakers?", ["mandarin", "chinese"]),
    ("What is the tallest mountain above sea level?", ["everest"]),
    ("Who wrote '1984'?", ["orwell"]),
    ("What is the currency of the United Kingdom?", ["pound"]),
    ("How many degrees are in a right angle?", ["90", "ninety"]),
    ("What is the capital of Argentina?", ["buenos aires"]),
    ("Which metal is liquid at room temperature?", ["mercury"]),
    ("What is the boiling point of water in degrees Celsius at sea level?", ["100"]),
    ("Who discovered penicillin?", ["fleming"]),
    ("What is the largest desert in Africa?", ["sahara"]),
    ("How many strings does a standard violin have?", ["4", "four"]),
    ("What is the capital of Turkey?", ["ankara"]),
    ("Which organ pumps blood through the human body?", ["heart"]),
    ("What is the chemical symbol for iron?", ["fe"]),
    ("In which year did the Berlin Wall fall?", ["1989"]),
    ("What is the smallest country in the world by area?", ["vatican"]),
    ("Who composed the Ninth Symphony that includes the 'Ode to Joy'?", ["beethoven"]),
    ("What is the capital of South Korea?", ["seoul"]),
    ("How many hours are there in a week?", ["168"]),
    ("Which planet is closest to the Sun?", ["mercury"]),
    ("What is 15% of 200?", ["30", "thirty"]),
    ("What is the capital of Norway?", ["oslo"]),
    ("Which gas makes up most of Earth's atmosphere?", ["nitrogen"]),
    ("Who wrote 'The Odyssey'?", ["homer"]),
    ("What is the main ingredient of guacamole?", ["avocado"]),
    ("How many continents are there?", ["7", "seven"]),
    ("What is the capital of Thailand?", ["bangkok"]),
    ("What is the cube of 3?", ["27", "twenty-seven"]),
    ("Which sea lies between Europe and Africa?", ["mediterranean"]),
    ("What is the chemical symbol for potassium?", ["k"]),
    ("Who painted 'The Starry Night'?", ["van gogh"]),
    ("In which city is the Eiffel Tower?", ["paris"]),
    ("What is the capital of Peru?", ["lima"]),
    ("How many legs does a spider have?", ["8", "eight"]),
    ("What is the largest organ of the human body?", ["skin"]),
    ("Which country has the largest population in Africa?", ["nigeria"]),
    ("What is the capital of Poland?", ["warsaw"]),
    ("Who is the author of 'Pride and Prejudice'?", ["austen"]),
    ("What is the next prime number after 13?", ["17", "seventeen"]),
    ("Which instrument has 88 keys?", ["piano"]),
    ("What is the capital of New Zealand?", ["wellington"]),
    ("What is the powerhouse of the cell?", ["mitochondri"]),
    ("Which is the longest bone in the human body?", ["femur", "thigh"]),
    ("In which year did the first iPhone go on sale?", ["2007"]),
    ("What is the capital of Vietnam?", ["hanoi"]),
    ("How many zeros are in one million?", ["6", "six"]),
    ("Which river flows through London?", ["thames"]),
    ("What is the chemical symbol for silver?", ["ag"]),
    ("Who formulated the three laws of motion?", ["newton"]),
    ("What is the capital of Portugal?", ["lisbon"]),
    (
        "Which blood type is the universal donor for red cells?",
        ["o negative", "o-", "o−", "type o"],
    ),  # fmt: skip
    ("What is the largest country in the world by area?", ["russia"]),
    ("How many days are there in a leap year?", ["366"]),
    ("What is the capital of Chile?", ["santiago"]),
    ("Which vitamin does sunlight help the skin produce?", ["vitamin d"]),
    ("What is 12 squared?", ["144"]),
    ("Who wrote 'The Great Gatsby'?", ["fitzgerald"]),
    ("What is the capital of Morocco?", ["rabat"]),
    ("Which planet has the most prominent rings?", ["saturn"]),
    ("What is the SI unit of electrical resistance?", ["ohm"]),
    ("What is the capital of Sweden?", ["stockholm"]),
    ("How many letters are in the English alphabet?", ["26", "twenty-six"]),
    ("Which animal is the fastest on land?", ["cheetah"]),
    ("What is the capital of Indonesia?", ["jakarta", "nusantara"]),
    ("Who invented the telephone (credited with the first patent)?", ["bell"]),
    ("What is the Roman numeral for 50?", ["l"]),
    ("Which country gave the Statue of Liberty to the United States?", ["france"]),
    ("What is the capital of Greece?", ["athens"]),
    ("What is the sum of the angles of a triangle, in degrees?", ["180"]),
    ("Which bird is the largest living bird?", ["ostrich"]),
]
NAMES = ["Maya", "Omar", "Lena", "Tariq", "Ines", "Hugo", "Priya", "Sam", "Noor", "Felix"]


def word_problem(r: random.Random) -> tuple[str, int]:
    a, b, c = r.sample(NAMES, 3)
    k = r.randrange(8)
    if k == 0:
        n, p, q, note = r.randint(3, 9), r.randint(2, 6), r.randint(1, 4), r.choice([50, 100])
        return f"{a} buys {n} notebooks at ${p} each and a pen for ${q}, and pays with a ${note} note. How many dollars of change is {a} due?", note - n * p - q  # fmt: skip
    if k == 1:
        v, v2 = r.choice([60, 75, 80, 90]), r.choice([40, 50])
        h, h2 = r.randint(2, 5), r.randint(1, 4)
        return f"A train travels {v * h} km at {v} km/h and then a further {v2 * h2} km at {v2} km/h. How many hours does the whole trip take?", h + h2  # fmt: skip
    if k == 2:
        x, y, d, s = r.randint(12, 40), r.randint(6, 24), r.randint(5, 60), r.choice([8, 12, 15])
        return f"A warehouse has {x} boxes with {y} items each. {d} items are damaged and removed, and the rest are packed into crates of {s}. How many full crates are there?", (x * y - d) // s  # fmt: skip
    if k == 3:
        x, m, y = r.randint(8, 30), r.randint(2, 5), r.randint(3, 15)
        return f"{a} has {x} marbles, {b} has {m} times as many as {a}, and {c} has {y} fewer than {b}. How many marbles do they have altogether?", x + m * x + (m * x - y)  # fmt: skip
    if k == 4:
        length, w, cost = r.randint(3, 9), r.randint(2, 6), r.randint(2, 7)
        return f"A rectangular room is {length} m by {w} m. It is covered with square tiles of side 0.5 m that cost ${cost} each. How many dollars do the tiles cost in total?", length * w * 4 * cost  # fmt: skip
    if k == 5:
        n, p = 20 * r.randint(4, 30), r.choice([10, 25, 50, 75])
        return f"A shop sold {n} items on Monday and {p}% more than that on Tuesday. How many items did it sell over the two days?", n + n * (100 + p) // 100  # fmt: skip
    if k == 6:
        w, x, y, z = r.randint(12, 49), r.randint(11, 39), r.randint(3, 19), r.randint(4, 19)
        return f"What is {w} x {x} - {y} x {z}?", w * x - y * z
    s, w, n = r.randint(15, 60), r.randint(6, 20), r.choice([2, 3, 4])
    e = (s * w) % n + n * r.randint(5, 20)
    return f"{a} saves ${s} a week. After {w} weeks {a} spends ${e} on a bike and splits the rest equally among {n} accounts. How many dollars go into each account?", (s * w - e) // n  # fmt: skip


def prompts() -> None:
    rows = []
    for r in core.read_jsonl(DATA / "e3_prompts.jsonl")[:300]:
        assert r["split"] == "test"
        rows.append({"pid": f"alpaca-{r['i']}", "set": "alpaca", "prompt": r["prompt"]})
    rng = random.Random(9)
    seen = set()
    while len(seen) < 200:
        p, gold = word_problem(rng)
        if p not in seen and gold > 0:
            rows.append({"pid": f"arith-{len(seen)}", "set": "arith", "prompt": p, "gold": gold})
            seen.add(p)
    for i, (q, gold) in enumerate(FACTS):
        rows.append({"pid": f"fact-{i}", "set": "fact", "prompt": q, "gold": gold})
    train = {r["prompt"] for r in core.read_jsonl(DATA / "e3_prompts.jsonl") if r["split"] == "train"}  # fmt: skip
    assert not train & {r["prompt"] for r in rows}
    write_jsonl(DATA / "e9_eval_prompts.jsonl", rows)
    print(len(rows), "evaluation prompts", {s: sum(r["set"] == s for r in rows) for s in ("alpaca", "arith", "fact")})  # fmt: skip


async def base(key: str, n: int, max_think: int = 3000) -> None:
    model = M[key]
    path, logp = DATA / f"e9_base_{NAME[key]}.jsonl", RES / "logs" / f"base_{key}.log"
    done = {(r["i"], r["think"]) for r in core.read_jsonl(path)} if path.exists() else set()
    todo = [r for r in core.read_jsonl(DATA / "e3_prompts.jsonl") if r["split"] == "train"][:n]
    client, _ = await core.get_clients_async(model)
    out = core.JsonlLogger(path)
    cnt = {"n": 0, "ok": 0}
    added = retok.vocab(core.get_tokenizer(model)).added

    async def one(r, think):
        if (r["i"], think) in done:
            return
        p = prompt_ids(model, r["prompt"], SYSTEM, think)
        s = (await core.sample(client, p, max_tokens=max_think if think else 500, temperature=1.0))[0]  # fmt: skip
        b = parse(model, s.tokens, think)
        ans = s.tokens[b["a"] : b["z"]]
        ok = bool(
            s.stop_reason == "stop" and b["stopped"] and b["closed"] and ans
            and not any(t in added for t in ans) and canon(model, ans) is not None
        )  # fmt: skip
        cnt["n"] += 1
        cnt["ok"] += ok
        out.log(i=r["i"], prompt=r["prompt"], think=think, model=model, system=SYSTEM, temperature=1.0,
                ids=s.tokens, stop_reason=s.stop_reason, **b, ok=ok)  # fmt: skip
        if cnt["n"] % 200 == 0:
            log(logp, f"{key}: {cnt['n']} sampled, {cnt['ok']} ok")

    res = await core.gather([one(r, t) for r in todo for t in (True, False)], desc=f"base {key}")
    errs = [e for e in res if isinstance(e, Exception)]
    log(logp, f"{key}: done {cnt}, {len(errs)} errors {[repr(e)[:200] for e in errs[:3]]}")


if __name__ == "__main__":
    if sys.argv[1] == "prompts":
        prompts()
    else:
        asyncio.run(base(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1300))
    print(json.dumps({"done": sys.argv[1:]}))
