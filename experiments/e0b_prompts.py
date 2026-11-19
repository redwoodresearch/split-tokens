"""Prompt pools for E0b: ordinary everyday assistant tasks (no letter games, no string copying)
and long reasoning-heavy "agentic-style" tasks. Hand-written, plus a filtered slice of the public
alpaca-cleaned sample in data/alpaca_cleaned_sample.jsonl.

`sample_ordinary(rng, first)` -> {family, length, prompt}; `AGENTIC` -> list of long task prompts.
"""

from __future__ import annotations

import json
import random
import re
from functools import cache
from pathlib import Path

from splittok.tasks import CHITCHAT, CODE_OTHER, CODE_PY, FACTUAL

ROOT = Path(__file__).resolve().parents[1]

FACTUAL_MORE = [
    "What's the difference between weather and climate?",
    "How far is the Moon from Earth?",
    "Why do leaves change colour in autumn?",
    "What is the capital of New Zealand?",
    "Who invented the telephone?",
    "How many time zones does Russia have?",
    "What causes tides?",
    "What's the population of Canada, roughly?",
    "When was the printing press invented?",
    "What is the difference between a virus and a bacterium?",
    "How long does it take light from the Sun to reach Earth?",
    "What is the largest desert in the world?",
    "Which vitamin do we get from sunlight?",
    "What does GDP stand for and what does it measure?",
    "How many strings does a violin have?",
    "Who was the first woman to win a Nobel Prize?",
    "What is the tallest building in the world right now, as far as you know?",
    "Why is the sea salty?",
    "What's the difference between a frog and a toad?",
    "How many chambers does the human heart have?",
    "What year did the Berlin Wall fall?",
    "What is the main language spoken in Brazil?",
    "How does a rainbow form?",
    "What is the most abundant gas in Earth's atmosphere?",
    "Who wrote 'One Hundred Years of Solitude'?",
    "What's the difference between a lake and a pond?",
    "How many teeth does an adult human normally have?",
    "Which country has the most islands?",
    "What is the half-life of carbon-14, approximately?",
    "Who was the Roman emperor when the Colosseum opened?",
    "How many calories are in a gram of fat?",
    "What's the deepest point in the ocean?",
    "Why do cats purr?",
    "What does a central bank do?",
    "What is the smallest country in the world by area?",
    "How fast does sound travel in air?",
    "Which planet has the most moons?",
    "What's the difference between baking soda and baking powder?",
    "What are the primary colours of light?",
    "How long is a marathon in kilometres?",
    "What is an eclipse, briefly?",
    "Who composed The Four Seasons?",
    "Why does bread go stale?",
    "What is the longest bone in the human body?",
]
ADVICE = [
    "I have a job interview on Friday. How should I prepare?",
    "How can I get better at waking up early?",
    "My landlord hasn't fixed the heating for two weeks. What should I do?",
    "What's a good way to start saving money on a modest salary?",
    "I want to start running but I get bored quickly. Any advice?",
    "How do I politely decline a colleague's invitation?",
    "I keep procrastinating on my thesis. How do I get going?",
    "What should I look for when buying a used car?",
    "How can I improve my posture when working at a desk all day?",
    "I'm moving to a new city where I don't know anyone. How do I make friends?",
    "What's the best way to learn a new language as an adult?",
    "How do I ask my manager for a raise?",
    "My toddler refuses to eat vegetables. Any ideas?",
    "How should I prepare for a long-haul flight?",
    "I have trouble falling asleep. What can I try?",
    "What should I pack for a three-day hiking trip?",
    "How do I get red wine out of a carpet?",
    "I'm hosting a dinner for eight people on a budget. What should I make?",
    "How can I be more confident when speaking in meetings?",
    "What's a sensible way to organise my week?",
    "My houseplant has yellow leaves. What could be wrong?",
    "How do I write a good cover letter?",
    "Is it better to rent or buy a home? What should I think about?",
    "How can I reduce my screen time in the evenings?",
    "I want to start cooking at home more. Where do I begin?",
    "How do I deal with a noisy neighbour without starting a feud?",
    "What should I consider before adopting a dog?",
    "How can I remember people's names better?",
    "I have three exams next week. How should I plan my revision?",
    "What's a good routine for stretching in the morning?",
    "How do I choose a laptop for university?",
    "My friend is going through a breakup. How can I support them?",
    "How do I give constructive feedback to a teammate?",
    "What's the best way to keep a small flat tidy?",
    "How can I make my commute less stressful?",
    "I'd like to read more books this year. How do I build the habit?",
    "How should I prepare my bike for winter?",
    "I'm nervous about my first day at a new job. Any tips?",
    "How do I plan a surprise birthday party without it getting out?",
    "What should I do if I think I've been charged twice for something?",
]
CODING = [
    "What's the difference between a list and a tuple in Python?",
    "How do I reverse a list in Python?",
    "In JavaScript, what is the difference between == and ===?",
    "How do I read a JSON file in Python?",
    "What does `git rebase` do, in simple terms?",
    "How do I undo my last git commit but keep the changes?",
    "What is a race condition? Give a tiny example.",
    "How do I center a div horizontally with CSS?",
    "What is the difference between INNER JOIN and LEFT JOIN in SQL?",
    "How do I remove duplicates from a list in Python while keeping the order?",
    "What does the `static` keyword mean in Java?",
    "How do I check whether a key exists in a Python dictionary?",
    "What's a good way to time how long a Python function takes?",
    "How do I find the largest file in a directory from the command line?",
    "What is the difference between a process and a thread?",
    "Can you show me a simple example of a Python decorator?",
    "How do I sort a list of dictionaries by one of their keys in Python?",
    "What is Big O notation? Keep it short.",
    "How do I write a for loop in Bash that goes over all .txt files?",
    "What's the difference between `let`, `const` and `var` in JavaScript?",
    "How do I catch an exception in Python and print the error message?",
    "What does a 404 status code mean, and how is it different from a 500?",
    "How can I merge two dictionaries in Python?",
    "What is a virtual environment in Python and why would I use one?",
    "How do I count the rows in each group with SQL?",
    "Why is my recursive function hitting a maximum recursion depth error? What are common causes?",
    "How do I convert a string to an integer in JavaScript?",
    "What is the difference between a stack and a queue?",
    "How do I add a new column to a pandas DataFrame based on two other columns?",
    "What's the difference between PUT and PATCH in a REST API?",
    "How do I make a Python script executable from the command line?",
    "What is a foreign key in a database?",
    "How do I get the current date in Python formatted as year-month-day?",
    "Explain what `async` and `await` do in Python, briefly.",
    "How do I find and replace text in many files from the terminal?",
    "What is unit testing and why does it matter?",
    "How do I swap two variables without a temporary variable in Python?",
    "What does `chmod 755` do?",
    "How can I check which process is using port 8080 on Linux?",
    "What's the difference between a shallow copy and a deep copy?",
]
PARAGRAPHS = [
    "The city council voted on Tuesday to extend the weekend bus service until midnight, following a six-month trial that saw ridership grow by nearly a fifth. Supporters argued that late buses help hospitality workers get home safely and reduce drunk driving. Opponents worried about the cost, which will be covered by a small rise in parking fees in the centre. The new timetable starts next month and will be reviewed after a year.",
    "Sourdough bread relies on a starter, a mixture of flour and water that captures wild yeast and bacteria from the environment. The bacteria produce acids that give the loaf its tangy flavour, while the yeast produces the gas that makes it rise. Because the fermentation is slow, a loaf can take a full day to make, but many bakers find that the long process improves both texture and shelf life.",
    "Hi team, a quick update on the website migration. We moved the blog and the help pages over the weekend without any downtime. The shop pages are next, but we found that some product images are much larger than they need to be, so we are compressing them first. That pushes the final switch to Thursday instead of Tuesday. Please hold off on publishing new product pages until then, and let me know if you spot broken links.",
    "Researchers tracking urban foxes found that animals living in city centres travel much shorter distances each night than their rural cousins. Food is easier to find in towns, mostly from bins and from people who feed them deliberately. The study also found that city foxes are bolder around humans but live shorter lives on average, largely because of road traffic. The authors suggest that simple measures such as secure bins could reduce conflict.",
    "The library will close its main reading room for renovation from the first of June until the end of August. During that time, books can still be borrowed from the temporary desk on the ground floor, and study spaces will be available in the annex across the street. The renovation will add more power outlets, better lighting and a quiet room for phone calls. Opening hours stay the same throughout the summer.",
    "Compound interest means that you earn interest not only on the money you put in but also on the interest that money has already earned. Over short periods the effect is small, but over decades it becomes dramatic. Someone who saves a modest amount every month from the age of twenty five will usually end up with far more than someone who saves twice as much but starts at forty five. The key ingredients are time and consistency.",
    "Our flight was delayed by three hours because of fog, so we missed the connection in Lisbon and had to spend the night there. The airline gave us a hotel voucher and rebooked us on the first flight in the morning. In the end we lost half a day of the holiday, but we did get an unexpected evening walk through the old town and a very good dinner, so nobody was too upset about it.",
    "The new phone has a slightly larger screen than last year's model and a battery that lasts about two hours longer in everyday use. The camera is better in low light, although photos can look a little too sharpened. It charges quickly, but the charger is not included in the box. At this price it is a solid choice, though owners of last year's model have little reason to upgrade.",
    "During the meeting we agreed on three things. First, the survey will go out on Monday and stay open for two weeks. Second, Maria will draft the summary report and share it with the group by the end of the month. Third, we will not book the venue for the spring event until the budget is confirmed, which should happen at the board meeting on the twelfth. The next meeting is in three weeks.",
    "Honeybees communicate the location of food through a movement known as the waggle dance. A returning forager walks in a figure of eight, waggling her body during the straight part. The angle of that straight run relative to vertical tells the other bees the direction of the food relative to the sun, and the length of the waggle indicates the distance. Other workers follow the dance closely and then fly out to find the flowers.",
    "The café on the corner has changed hands and reopened with a shorter menu. The coffee is noticeably better than before and they now bake their own pastries each morning. Prices have gone up a little and there are fewer tables, so it can be hard to find a seat at lunchtime. Service was friendly on both of my visits. I would recommend the cinnamon bun and the filter coffee.",
    "Remote work has changed how many companies think about office space. Some have given up large headquarters in favour of smaller hubs where teams meet a few days a month. Employees often report better focus and less time lost to commuting, but managers worry about how new staff learn the informal parts of a job. Many firms have settled on a hybrid arrangement, though the right balance still varies widely by team.",
    "To set up the printer, first remove all the orange tape and install the ink cartridges until they click into place. Load plain paper into the lower tray and switch the printer on. It will spend a few minutes preparing the ink. Then install the app on your phone and follow the steps to connect the printer to your home wireless network. Print the alignment page when asked and check that the lines are straight.",
    "The Roman road network at its height covered more than eighty thousand kilometres. Roads were built in layers of stone and gravel with a slight curve so that rain would run off the sides. They allowed armies to move quickly, but they also carried merchants, messengers and ordinary travellers. Many modern European roads still follow the same routes, and a few stretches of original paving can be walked today.",
    "Dear residents, the water supply to the building will be switched off on Wednesday between nine in the morning and one in the afternoon while the main valve is replaced. Please fill a few containers beforehand if you will be at home. When the water comes back it may look cloudy for a few minutes, which is harmless. Run the cold tap until it clears. We apologise for the inconvenience.",
    "Sleep researchers generally recommend keeping a regular schedule, even at weekends. Going to bed and getting up at the same time helps the body's internal clock stay in step with the day. Bright light in the morning and dim light in the evening support that rhythm. Caffeine late in the afternoon and long naps tend to work against it. Most adults need between seven and nine hours a night.",
    "The school is introducing a new lunch system after the holidays. Parents will top up an account online, and children will pay by scanning a card instead of bringing cash. Menus will be published two weeks ahead, with a vegetarian option every day. Families who qualify for free meals do not need to do anything, as their accounts will be credited automatically. Paper forms are available at the office for anyone without internet access.",
    "Electric cars are cheaper to run per kilometre than petrol cars, and they need less routine maintenance because they have far fewer moving parts. The purchase price is still higher in most cases, although the gap is shrinking. Charging at home overnight is convenient for people with a driveway, but drivers who rely on public chargers face higher prices and occasional queues. Range is rarely a problem for daily commuting.",
    "The marathon route has been changed this year to avoid the roadworks on the riverside. Runners will now cross the old bridge twice and finish in the park rather than in the main square. Organisers say the new course is slightly flatter and should be faster. Roads along the route will be closed from seven in the morning until mid afternoon, and spectators are encouraged to use the tram.",
    "Our volunteer group cleaned the beach on Saturday morning. About forty people came, more than twice as many as last time, and together we filled sixty bags. Most of what we collected was plastic bottles, food wrappers and fishing line. The council has agreed to place two more bins near the car park. The next clean-up is planned for the first Saturday of next month, and gloves and bags will be provided.",
]
SUMMARISE = [
    "Summarise this paragraph in one sentence:\n\n{}",
    "Can you give me the key points of this in two or three short bullet points?\n\n{}",
    "Please summarise the following in a couple of sentences.\n\n{}",
    "TL;DR?\n\n{}",
]
NAMES = [
    "Maya",
    "Tom",
    "Aisha",
    "Lucas",
    "Priya",
    "Ben",
    "Sofia",
    "Omar",
    "Hannah",
    "Diego",
    "Mei",
    "Jonas",
    "Nora",
    "Sam",
    "Elena",
    "Kofi",
]
WORD_PROBLEMS = [
    lambda r, a, b: (
        f"{a} buys {r.randint(3, 9)} notebooks at ${r.randint(2, 6)}.{r.choice(['25', '50', '75'])} each and a pen for ${r.randint(1, 4)}, and pays with a $50 note. How much change is due?"
    ),
    lambda r, a, b: (
        f"A train leaves at {r.randint(6, 11)}:{r.choice(['05', '15', '40'])} and travels {r.randint(150, 420)} km at an average speed of {r.choice([60, 75, 80, 90, 100])} km/h. At what time does it arrive?"
    ),
    lambda r, a, b: (
        f"{a} and {b} share a restaurant bill of ${r.randint(40, 180)}. They add a {r.choice([10, 15, 18, 20])}% tip and split the total equally. How much does each pay?"
    ),
    lambda r, a, b: (
        f"A recipe for {r.choice([4, 6])} people needs {r.choice([250, 300, 450])} g of flour and {r.randint(2, 4)} eggs. How much flour and how many eggs are needed for {r.choice([9, 10, 14, 15])} people?"
    ),
    lambda r, a, b: (
        f"A jacket costs ${r.randint(60, 240)}. It is reduced by {r.choice([15, 20, 25, 30])}% in a sale, and then a further {r.choice([5, 10])}% is taken off at the till. What is the final price?"
    ),
    lambda r, a, b: (
        f"{a} cycles to work at {r.choice([15, 18, 20])} km/h and it takes {r.choice([24, 30, 36, 40])} minutes. How long would the same trip take at {r.choice([24, 25, 30])} km/h?"
    ),
    lambda r, a, b: (
        f"A rectangular garden is {r.randint(8, 25)} m long and {r.randint(4, 12)} m wide. A path {r.choice([1, 2])} m wide runs all the way around the outside. What is the area of the path?"
    ),
    lambda r, a, b: (
        f"{a} saves ${r.randint(120, 480)} a month. How many months will it take to save for a ${r.randint(2, 9)},{r.choice(['200', '500', '750'])} trip if they already have ${r.randint(300, 900)}?"
    ),
    lambda r, a, b: (
        f"A tank holds {r.randint(400, 1200)} litres. One pipe fills it at {r.randint(15, 40)} litres per minute while a leak drains {r.randint(3, 9)} litres per minute. How long does it take to fill from empty?"
    ),
    lambda r, a, b: (
        f"In a class of {r.randint(24, 36)} students, {r.randint(9, 15)} play football, {r.randint(8, 14)} play basketball and {r.randint(3, 6)} play both. How many play neither?"
    ),
    lambda r, a, b: (
        f"{a} is {r.randint(3, 6)} times as old as {b}. In {r.randint(4, 10)} years the sum of their ages will be {r.randint(50, 90)}. Is that possible with whole-number ages, and if so how old are they now?"
    ),
    lambda r, a, b: (
        f"A phone plan costs ${r.randint(12, 30)} a month plus ${r.choice(['0.05', '0.08', '0.10'])} per text. {a} sent {r.randint(120, 600)} texts last month. What was the bill?"
    ),
    lambda r, a, b: (
        f"A car uses {r.choice(['5.8', '6.4', '7.2', '8.5'])} litres of fuel per 100 km. Fuel costs ${r.choice(['1.45', '1.62', '1.79'])} per litre. How much does a {r.randint(180, 650)} km trip cost?"
    ),
    lambda r, a, b: (
        f"{a} read {r.randint(18, 45)} pages on Monday and then {r.randint(4, 9)} more pages each day than the day before. How many pages had they read in total by the end of Friday?"
    ),
    lambda r, a, b: (
        f"A shop sells apples at {r.randint(3, 6)} for ${r.randint(2, 4)} and oranges at {r.randint(4, 8)} for ${r.randint(3, 6)}. How much do {r.randint(9, 18)} apples and {r.randint(8, 24)} oranges cost, assuming you can buy them individually at the same rate?"
    ),
    lambda r, a, b: (
        f"If {r.randint(3, 6)} painters can paint a house in {r.randint(6, 12)} days, how long would {r.randint(7, 10)} painters take, working at the same rate?"
    ),
]
CHAT_MORE = [
    "Good morning! Any plans for today?",
    "I just finished a really good book and now I feel a bit lost.",
    "What's your favourite season, if you had to pick?",
    "I think I drank too much coffee today.",
    "Ugh, Mondays.",
    "We finally booked our summer holiday!",
    "My cat knocked a glass off the table again.",
    "Do you ever get tired of answering questions?",
    "I tried making pancakes this morning and they actually turned out okay.",
    "It's so hot here today I can barely think.",
    "Tell me a short joke.",
    "I've got the afternoon off. What should I do with it?",
    "My team won last night, I'm still buzzing.",
    "I can't decide what to watch tonight.",
    "Do you think aliens exist?",
    "I've been feeling a bit unmotivated lately.",
    "Just got back from the gym, I'm exhausted.",
    "What's something interesting you know about octopuses?",
    "I'm trying to drink more water. It's harder than it sounds.",
    "Happy Friday!",
    "I had the weirdest dream last night.",
    "My neighbour brought over some homemade jam, how nice is that?",
    "Is cereal a soup? Settle this for me.",
    "I think I'm getting a cold.",
    "Thanks for keeping me company.",
    "What would you do with a free weekend and no obligations?",
]
FOLLOWUPS = [
    "Thanks. Can you explain that a bit more simply?",
    "Can you give me a concrete example?",
    "Could you make that shorter?",
    "Why is that?",
    "Okay, and what would you do in my place?",
    "Are you sure about that?",
    "Interesting. Tell me a bit more.",
    "Can you put that as a short list?",
    "What's the most important part of that to remember?",
    "Hmm, is there another way to look at it?",
    "Got it, thanks! Anything else I should know?",
    "Can you say that again in one sentence?",
    "What's a common mistake people make with this?",
    "Could you rewrite that in a friendlier tone?",
    "Thanks, that helps. How would I get started today?",
    "Wait, can you double-check that?",
]
# alpaca instructions we do not want in an "ordinary usage, no letter games" mix: word / letter /
# string manipulation, translation and encodings, and long-form writing (too long for a turn cap)
ALPACA_EXCLUDE = re.compile(
    r"spell|anagram|rhym|acronym|palindrom|letter|scrambl|rearrang|arrange the|revers|alphabet|"
    r"syllab|pig latin|hexadecimal|binary|translat|morse|cipher|encode|decode|capitali|uppercase|"
    r"lowercase|vowel|consonant|portmanteau|new word|made-up|invent a|coin a|ascii|regex|"
    r"regular expression|essay|article|story|speech|blog|report|poem|sonnet|limerick|script|"
    r"\bsong\b|lyrics|novel|website|character|password|abbreviat|pronounc|crossword|"
    r"repeat|copy|emoji|french|spanish|german|chinese|japanese|latin|compile",
    re.IGNORECASE,
)
ORDINARY_WEIGHTS = {
    "factual": 0.18,
    "advice": 0.14,
    "coding": 0.16,
    "summarise": 0.12,
    "word_problem": 0.12,
    "chat": 0.13,
    "alpaca": 0.15,
}
FOLLOWUP_P = 0.2  # after the first exchange


@cache
def alpaca_pool() -> list[str]:
    out = []
    with (ROOT / "data" / "alpaca_cleaned_sample.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            text = r["instruction"].strip() + ("\n\n" + r["input"].strip() if r["input"] else "")
            if not ALPACA_EXCLUDE.search(text) and len(text) < 600 and text.isascii():
                out.append(text)
    return out


def ordinary_pool_sizes() -> dict[str, int]:
    return {
        "factual": len(FACTUAL) + len(FACTUAL_MORE),
        "advice": len(ADVICE),
        "coding": len(CODING) + len(CODE_PY) + len(CODE_OTHER),
        "summarise": len(PARAGRAPHS) * len(SUMMARISE),
        "word_problem (templates x random numbers)": len(WORD_PROBLEMS),
        "chat": len(CHITCHAT) + len(CHAT_MORE),
        "alpaca": len(alpaca_pool()),
        "followup": len(FOLLOWUPS),
    }


def sample_ordinary(rng: random.Random, first: bool) -> dict:
    """One everyday user turn: {family, length, prompt} (length is always 'free')."""
    if not first and rng.random() < FOLLOWUP_P:
        return {"family": "followup", "length": "free", "prompt": rng.choice(FOLLOWUPS)}
    fam = rng.choices(list(ORDINARY_WEIGHTS), weights=list(ORDINARY_WEIGHTS.values()))[0]
    if fam == "factual":
        p = rng.choice(FACTUAL + FACTUAL_MORE)
    elif fam == "advice":
        p = rng.choice(ADVICE)
    elif fam == "coding":
        p = rng.choice(
            CODING + [f"Write a Python function that {c}." for c in CODE_PY] + CODE_OTHER
        )
    elif fam == "summarise":
        p = rng.choice(SUMMARISE).format(rng.choice(PARAGRAPHS))
    elif fam == "word_problem":
        a, b = rng.sample(NAMES, 2)
        p = rng.choice(WORD_PROBLEMS)(rng, a, b)
    elif fam == "chat":
        p = rng.choice(CHITCHAT + CHAT_MORE)
    else:
        p = rng.choice(alpaca_pool())
    return {"family": fam, "length": "free", "prompt": p}


# ----------------------------------------------------------------------------- agentic-style

_DETAIL = (
    " Work through it step by step and show all of your working before giving the final result."
)
AGENTIC = [
    "A small bakery sells three products. Bread costs $1.20 to make and sells for $3.50; croissants cost $0.90 and sell for $2.80; cakes cost $7.50 and sell for $22. Daily oven capacity is 400 units of 'oven time', where bread takes 1 unit, a croissant 0.5 and a cake 6. Demand caps are 220 breads, 300 croissants and 25 cakes. Labour is 30 hours per day; bread takes 3 minutes, a croissant 4 minutes and a cake 25 minutes. Find the production plan that maximises daily profit, check every constraint, and then say how the plan changes if cake demand doubles.",
    "Plan and then write a Python command-line tool that scans a directory tree, finds duplicate files by content hash, and prints groups of duplicates sorted by wasted space. First list the design decisions (hashing strategy, handling of large files, symlinks, permissions errors), then write the full code with type hints, then describe five test cases and what each should output.",
    "A loan of $240,000 is repaid monthly over 25 years at 4.8% annual interest compounded monthly. Compute the monthly payment, the total interest paid, the outstanding balance after 5 and after 10 years, and how many months are saved if the borrower pays an extra $150 every month from the start.",
    "Design a rate limiter for an HTTP API that must support per-user and per-IP limits, burst allowances, and several server instances sharing state. Compare token bucket, leaky bucket and sliding-window approaches, pick one, and then write the core implementation in Python with a Redis-like key-value interface, including the atomicity concerns and how you would test it.",
    "Three machines A, B and C produce 50%, 30% and 20% of a factory's output with defect rates of 2%, 3% and 5%. An inspector samples 4 items at random from the day's mixed output. Compute the probability that exactly one is defective, the probability that at least one is defective, and, given that exactly one is defective, the probability that it came from machine C. Then repeat the last part if machine C's defect rate is halved.",
    "Write a plan for migrating a monolithic Django application with a single PostgreSQL database to a set of services, without downtime. Cover how to pick the first service to extract, how to split the data, how to handle transactions that used to be atomic, the rollout and rollback steps, and what to monitor. Then write example code for one extracted endpoint and the dual-write shim.",
    "Solve this scheduling puzzle. Six talks (A to F) must be placed in three rooms over two time slots. A and B share a speaker and cannot be in the same slot. C needs the big room (room 1). D must be before E. F and A attract the same audience and should not clash. B cannot be in room 3. List all valid schedules, explaining how you prune the search, and say how many there are.",
    "Implement an LRU cache with time-to-live expiry in Python without using functools or OrderedDict. Explain the data structures first, then give the code for get, put and delete with O(1) average time, then walk through a sequence of at least twelve operations by hand showing the internal state after each one.",
    "A cylindrical tank of radius 1.2 m and height 3 m is filled by a pipe at 40 litres per minute and drained through a hole at the bottom at a rate proportional to the square root of the water height, equal to 25 litres per minute when the height is 1 m. Find the equilibrium height, set up the differential equation, and estimate numerically how long it takes to go from empty to 90% of the equilibrium height using steps of 5 minutes for the first hour.",
    "You are given a log file where each line has a timestamp, a user id, an endpoint and a latency in milliseconds. Plan and write a Python script that reports, for each endpoint, the request count, the median and 95th percentile latency, and the five slowest users, using only the standard library and constant memory per endpoint where possible. Discuss the trade-offs of exact versus approximate percentiles and then give the code.",
    "Find all integer solutions of x^2 + y^2 = 2025 and of x^2 - y^2 = 2025, explaining the method for each, and then count the lattice points strictly inside the circle x^2 + y^2 = 2025 that also satisfy x > y > 0.",
    "Write a step-by-step plan and then the code for a text-based adventure game engine in Python: rooms, items, an inventory, locked doors, and a simple parser for commands such as 'take key' or 'go north'. Include a small three-room example world defined as data, and trace one complete winning play-through.",
    "A project has ten tasks with durations (in days) and dependencies: A3, B5 after A, C2 after A, D4 after B and C, E6 after C, F3 after D, G2 after D and E, H4 after E, I1 after F and G, J2 after H and I. Compute the earliest and latest start for every task, the critical path, the total float of each task, and the effect on the finish date if E slips by 2 days or if B is shortened by 2 days.",
    "Explain, plan and implement Dijkstra's algorithm and A* for a grid with weighted cells in Python. Then, on a 6 by 6 grid that you define explicitly with a few walls and some expensive cells, trace both algorithms by hand for the first ten node expansions and compare the number of nodes each one expands in total.",
    "An investor splits $50,000 between three funds with expected annual returns of 4%, 7% and 11% and standard deviations of 3%, 9% and 18%. The correlations are 0.2 between the first two, 0.1 between the first and third, and 0.5 between the second and third. Compute the expected return and standard deviation for an equal split, for a 50/30/20 split and for a 20/30/50 split, and then find, by reasoning rather than software, roughly which split maximises return for a standard deviation no greater than 8%.",
    "Design the database schema and the main queries for a library system: books with multiple copies, members, loans, reservations, and late fees. Give the CREATE TABLE statements, explain the keys and indexes, and write SQL for: currently overdue loans with member contact details, the ten most borrowed books this year, members who have never returned a book late, and the reservation queue for a given title.",
    "Prove that the sum of the first n odd numbers is n squared in three different ways (induction, a geometric argument, and by using the formula for an arithmetic series). Then use the result to compute the sum of all odd numbers between 101 and 999 inclusive, and the sum of all odd numbers between 101 and 999 that are not divisible by 3.",
    "Write a detailed plan for adding offline support to a note-taking web app: local storage choice, a sync protocol, conflict resolution when the same note is edited on two devices, and how to test it. Then write the core merge function in TypeScript for notes made of ordered paragraphs, and walk through two conflict scenarios step by step.",
    "A river flows east at 3 km/h. A boat that travels at 10 km/h in still water must cross from a point on the south bank to a point on the north bank that is 2 km north and 0.8 km upstream. Find the heading, the crossing time, and compare with the time taken if the boat instead points straight across and then travels along the far bank at 5 km/h on foot to reach the target. Then find the river speed at which the two strategies take the same time.",
    "Plan and implement a simple spreadsheet formula evaluator in Python that supports numbers, cell references like B12, the four arithmetic operators with correct precedence, parentheses, and the functions SUM and MAX over ranges such as A1:A5. Detect circular references. Explain the tokenizer, the parser and the evaluation order, then give the code and trace the evaluation of a five-cell example with one cycle.",
    "A committee of 5 is chosen from 7 engineers, 5 designers and 4 managers. Count the committees with at least one person from each group, the committees with more engineers than designers, and the probability that a random committee has exactly two managers. Then count seating arrangements of one such committee (2 engineers, 2 designers, 1 manager) around a round table where the two designers do not sit together.",
    "Write a migration plan and the scripts for moving a 200 GB PostgreSQL table to a partitioned table by month with no more than a few seconds of write downtime. Cover the creation of the partitions, copying in batches, keeping the new table in sync with triggers, validation, the cut-over, and the rollback. Give the SQL for each stage.",
    "Using only pen-and-paper methods, estimate the square root of 7 to six decimal places with Newton's method starting from 2.5, showing each iteration; then compute the continued fraction expansion of the square root of 7 to eight terms and the convergents, and compare the convergents with the Newton iterates.",
    "Design and write a small job queue in Python with worker threads, retries with exponential backoff, a dead-letter list, and graceful shutdown. Describe the invariants you need to hold, where locks are required, and what can go wrong on shutdown, then give the implementation and a short demonstration script with its expected output.",
    "A shop tracks stock of one item. Demand per day is 0, 1, 2 or 3 units with probabilities 0.1, 0.4, 0.3 and 0.2. The shop reorders up to 5 units whenever stock at the end of the day is 1 or less, and the order arrives before opening the next morning. Unmet demand is lost. Set up the Markov chain for the end-of-day stock, compute the stationary distribution, the long-run fraction of days with lost sales, and the average number of units ordered per day.",
    "Plan and write a Python program that solves any valid Sudoku using constraint propagation followed by backtracking. Explain the representation, the propagation rules you implement, the choice of the next cell, and then give the code. Finally trace by hand the first eight deductions on a specific puzzle that you write out in full.",
    "Two cyclists start 120 km apart and ride towards each other at 18 km/h and 22 km/h. A drone starts with the first cyclist and flies back and forth between them at 60 km/h until they meet. Compute the total distance flown by the drone, the positions of its first four turnarounds, and the time of each. Then redo the total if the second cyclist starts 30 minutes late.",
    "Write a design document and then code for a URL shortener service: the API, how ids are generated without collisions across several servers, the storage schema, caching, handling of expired links, and abuse prevention. Provide a working single-file implementation in Python using sqlite3 and the standard library HTTP server.",
    "A tetrahedron has vertices at (0,0,0), (4,0,0), (1,5,0) and (2,1,6). Compute its volume, the area of each face, the height from each vertex to the opposite face, the centroid, and the radius of the inscribed sphere. Verify the inscribed radius using the relation between volume, surface area and radius.",
    "Explain how you would debug a web service whose 99th percentile latency doubled after a deploy while the median stayed the same. Give a step-by-step investigation plan with the specific commands, queries or dashboards you would use at each step, at least six candidate causes with how to confirm or rule out each, and example code for one fix (for instance adding a bounded connection pool with timeouts).",
]
AGENTIC = [p + _DETAIL for p in AGENTIC]
