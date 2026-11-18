"""Property tests for splittok.retok. Tokenizer-only (needs the tokenizers in the HF cache).

Run: uv run --with pytest python -m pytest tests/test_retok.py -q
"""

import itertools
import math
import random
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from splittok import retok as R

QWEN = "Qwen/Qwen3.8-27B"
TOKENIZERS = [
    QWEN,
    "Qwen/Qwen3.6-35B-A3B",
    "openai-community/gpt2",
    "hf-internal-testing/llama-tokenizer",
]
N_STRINGS = {QWEN: 3000}  # other tokenizers get 600

WORDS = """the of and to in is that it was for on are with as his they at be this from have or by
one had not but what all were when we there can an your which their said if do will each about
how up out them then she many some so these would other into has more her two like him see time
could no make than first been its who now people my made over did down only way find use may
water long little very after words called just where most know get through back much before go
good new write our used me man too any day same right look think also around another came come
work three must because does part even place well such here take why help put different away
again off went old number great tell men say small every found still between name should home
big give air line set own under read last never us left end along while might next sound below
saw something thought both few those always show large often together asked house world going
want school important until form food keep children feet land side without boy once animal life
enough took four head above kind began almost live page got earth need far hand high year mother
light country father let night picture being study second soon story since white ever paper hard
near sentence better best across during today however sure knew it's try told young sun thing
whole hear example heard several change answer room sea against top turned learn point city play
toward five himself usually money seen didn't car morning I'm body upon family later turn move
face door cut done group true half red fish plants living black eat short United States run book
internationalization counterintuitive electroencephalography unbelievably tokenization
antidisestablishmentarianism Schadenfreude hyperparameter backpropagation misunderstanding
straightforwardly photosynthesis uncharacteristically Mississippi onomatopoeia""".split()  # noqa: SIM905
FOREIGN = """café naïve résumé über straße señor jalapeño Ångström smörgåsbord São François
привет спасибо Москва здравствуйте γειά ευχαριστώ φιλοσοφία שלום תודה مرحبا شكرا العربية
नमस्ते धन्यवाद हिन्दी สวัสดี ขอบคุณ Việt Nam cảm ơn Türkçe teşekkürler żółć""".split()  # noqa: SIM905
EMOJI = [
    "🙂",
    "🦄",
    "🚀",
    "👍🏽",
    "👨‍👩‍👧‍👦",
    "🇯🇵",
    "🏳️‍🌈",
    "1️⃣",
    "❤️",
    "🤷‍♀️",
    "✅",
    "©",
    "™",
    "→",
    "≠",
    "∑",
    "½",
]
CODE = [
    "def {a}({b}, {c}=None):\n    return {b}.{c}({n})\n",
    "for (let {a} = 0; {a} < {n}; {a}++) {{\n\tconsole.log({b}[{a}]);\n}}",
    'import {a}\n\n{b} = {a}.{c}("{d}", timeout={n})\nprint(f"{{{b}!r}}")',
    '{{"{a}": [{n}, {m}], "{b}": {{"{c}": null, "{d}": true}}}}',
    "SELECT {a}, COUNT(*) FROM {b} WHERE {c} >= {n} GROUP BY {a};",
    "$ git commit -m '{a} {b}' && ./{c}.sh --{d}={n} 2>/dev/null | grep -v {a}_{b}",
    "    if {a}_{b} != {n}:  # {c}\n        raise ValueError(f'{d}: {{{a}}}')",
    "<div class=\"{a}-{b}\"><a href='/{c}/{d}?id={n}'>{a}</a></div>",
    "#include <{a}.h>\nint {b}(void) {{ return 0x{n:x} >> {m}; }}",
    "{a}{B}{C} = {a}_{b}.{c}Count // camelCase and snake_case",
]


def _word(r):
    w = r.choice(WORDS)
    return r.choice([w, w, w, w.capitalize(), w.upper()])


def _english(r):
    out = []
    for _ in range(r.randint(3, 18)):
        w = _word(r)
        if r.random() < 0.08:
            w = r.choice(['"%s"', "(%s)", "*%s*", "**%s**", "%s's", "`%s`", "%s-%s"]).replace(
                "%s", w
            )
        out.append(
            w + r.choice([""] * 12 + [",", ".", ";", ":", "?", "!", "...", ".\n\n", ":\n- ", "\n"])
        )
    return " ".join(out)


def _code(r):
    f = {k: r.choice(WORDS).lower().replace("'", "") for k in "abcd"}
    f |= {k.upper(): f[k].capitalize() for k in "bc"}
    return r.choice(CODE).format(n=r.randint(0, 10**6), m=r.randint(0, 99), **f)


def _numbers(r):
    return r.choice(
        [
            lambda: str(r.randint(0, 10 ** r.randint(1, 30))),
            lambda: f"{r.uniform(-1e6, 1e6):.{r.randint(0, 12)}f}",
            lambda: (
                f"{r.randint(1900, 2100)}-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}T{r.randint(0, 23)}:{r.randint(0, 59):02d}"
            ),
            lambda: f"${r.randint(1, 10**7):,}.{r.randint(0, 99):02d} ({r.uniform(0, 100):.1f}%)",
            lambda: f"+1 ({r.randint(200, 999)}) {r.randint(200, 999)}-{r.randint(0, 9999):04d}",
            lambda: (
                f"{r.uniform(1, 10):.3f}e{r.randint(-30, 30)} x {r.randint(2, 99)}^{r.randint(2, 9)} = {r.getrandbits(64):#x}"
            ),
            lambda: f"The total was {r.randint(0, 10**9)} items in {r.randint(1, 365)} days.",
        ]
    )()


def _url(r):
    w = [r.choice(WORDS).lower().replace("'", "") for _ in range(6)]
    return r.choice(
        [
            f"https://www.{w[0]}{w[1]}.com/{w[2]}/{w[3]}?{w[4]}={r.randint(0, 999)}&{w[5]}=true#top",
            f"{w[0]}.{w[1]}@{w[2]}-{w[3]}.co.uk",
            f"/usr/local/{w[0]}/{w[1]}_{w[2]}.tar.gz C:\\Users\\{w[3]}\\{w[4]}.exe",
            f"ftp://{r.randint(1, 255)}.{r.randint(0, 255)}.{r.randint(0, 255)}.{r.randint(1, 255)}:{r.randint(1, 65535)}/{w[0]}",
            "".join(r.choice("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/") for _ in range(r.randint(8, 60))) + "==",
            "".join(r.choice("0123456789abcdef") for _ in range(r.randint(8, 64))),
        ]
    )  # fmt: skip


def _cjk(r):
    ranges = [(0x4E00, 0x9FFF), (0x3040, 0x309F), (0x30A0, 0x30FF), (0xAC00, 0xD7A3)]
    lo, hi = r.choice(ranges)
    chars = [chr(r.randint(lo, hi)) for _ in range(r.randint(2, 25))]
    for _ in range(r.randint(0, 3)):
        chars.insert(
            r.randrange(len(chars)),
            r.choice(["，", "。", "！", " ", "你好", "世界", "ありがとう", "한국어", "GPU", "3"]),
        )
    return "".join(chars)


def _mixed(r):
    parts = [
        r.choice([_word(r), r.choice(FOREIGN), r.choice(EMOJI), str(r.randint(0, 9999))])
        for _ in range(r.randint(2, 12))
    ]
    return r.choice([" ", " ", "", ", ", "\n"]).join(parts)


def _whitespace(r):
    seps = [
        " ",
        "  ",
        "   ",
        "\t",
        "\n",
        "\n\n",
        "\n\n\n",
        " \n",
        "\n  ",
        "\r\n",
        "\t\t",
        "    ",
        " " * r.randint(5, 40),
    ]
    return "".join(
        r.choice(seps) * (r.random() < 0.7) + _word(r) for _ in range(r.randint(2, 10))
    ) + r.choice(seps + [""] * 6)


def _spelled(r):
    w = r.choice(WORDS).replace("'", "")
    sep = r.choice(["-", " ", ", ", ".", "_", " - ", "/"])
    return (
        r.choice(["", "The word is spelled "])
        + sep.join(r.choice([w, w.upper()]))
        + r.choice(["", "."])
    )


def _random_unicode(r):
    cps = [r.choice([r.randint(0x20, 0x7E), r.randint(0xA0, 0x24FF), r.randint(0x2500, 0xD7FF), r.randint(0xE000, 0xFFFD), r.randint(0x10000, 0x1FFFF)]) for _ in range(r.randint(1, 20))]  # fmt: skip
    return unicodedata.normalize("NFC", "".join(map(chr, cps)))


GENERATORS = [
    _english,
    _english,
    _code,
    _numbers,
    _url,
    _cjk,
    _mixed,
    _whitespace,
    _spelled,
    _random_unicode,
]


def make_strings(n, seed=0):
    r = random.Random(seed)
    fixed = [
        "",
        " ",
        "a",
        "apple",
        " apple",
        "a-p-p-l-e",
        "a p p l e",
        "\n",
        "\n\n\n",
        "Hello.\n\nWorld",
        "é",
        "🦄",
    ]
    return fixed + [
        unicodedata.normalize("NFC", GENERATORS[i % len(GENERATORS)](r)) for i in range(n)
    ]


_TOKS = {}


def load(name):
    if name not in _TOKS:
        try:
            from transformers import AutoTokenizer

            _TOKS[name] = AutoTokenizer.from_pretrained(name)
        except OSError as e:  # not cached and no network
            _TOKS[name] = e
    if isinstance(_TOKS[name], OSError):
        pytest.skip(f"cannot load {name}: {_TOKS[name]}")
    return _TOKS[name]


def cases(name):
    """(text, ids) with ids canonical and stable under decode -> encode."""
    tok = load(name)
    key = ("cases", name)
    if key not in _TOKS:
        out, unstable = [], 0
        for text in make_strings(N_STRINGS.get(name, 600)):
            ids = R.recanonicalize(tok, R.canonical(tok, text))
            if R.is_canonical(tok, ids):
                out.append((R.decode(tok, ids), ids))
            else:
                unstable += 1
        if "Qwen" in name:  # NFC input must round-trip exactly on the project's tokenizer
            assert unstable == 0
            assert all(R.decode(tok, R.canonical(tok, t)) == t for t in make_strings(300))
        assert len(out) > 0.9 * N_STRINGS.get(name, 600)
        _TOKS[key] = out
    return tok, _TOKS[key]


@pytest.fixture(params=TOKENIZERS)
def name(request):
    return request.param


def check_same_string(tok, out, ids, text):
    assert R.token_bytes(tok, out) == R.token_bytes(tok, ids)
    assert R.decode(tok, out) == text
    assert out == ids or not R.is_canonical(tok, out)
    v = R.vocab(tok)
    assert all(
        t in v.bytes_of and t not in v.added for t in set(out) - set(ids)
    )  # never adds specials


# ------------------------------------------------------------------ tokenizers


def test_qwen_tokenizers_identical():
    a, b = load(QWEN), load("Qwen/Qwen3.6-35B-A3B")
    assert a.backend_tokenizer.to_str() == b.backend_tokenizer.to_str()
    assert a.get_vocab() == b.get_vocab()


def test_token_bytes_match_decoder(name):
    tok = load(name)
    v = R.vocab(tok)
    byte_level = "llama" not in name
    for i, b in v.bytes_of.items():
        if i in v.added:
            continue
        # a sentencepiece decoder strips one leading space, so skip tokens that start with one
        if byte_level or (not b.startswith(b" ") and len(b) > 1):
            assert tok.decode([i]) == b.decode("utf-8", "replace")
    if byte_level:
        assert all(bytes([x]) in v.id_of for x in range(256))


# ------------------------------------------------------------------ resegment


@pytest.mark.parametrize("mode", R.MODES)
def test_resegment_properties(name, mode):
    tok, data = cases(name)
    v, rng, changed = R.vocab(tok), random.Random(1), 0
    for text, ids in data:
        rate = rng.choice([0.05, 0.2, 0.5, 1.0])
        kw = {
            "k": rng.choice([2, 2, 3, 5]),
            "lam": rng.choice([0.0, 1.0, 3.0]),
            "byte_cuts": rng.random() < 0.2,
            "w": rng.choice([1, 2, 3]),  # only used by "recut"
        }
        out = R.resegment(tok, ids, rng, rate, mode, **kw)
        check_same_string(tok, out, ids, text)
        changed += out != ids
        spans = R.diff_spans(tok, out, ids)
        assert (out == ids) == (not spans)
        for d in spans:
            assert (
                R.token_bytes(tok, d["a_ids"])
                == R.token_bytes(tok, d["b_ids"])
                == text.encode()[slice(*d["byte_span"])]
                or "llama" in name
            )
            if mode == "split":
                assert len(d["b_ids"]) == 1 and 2 <= len(d["a_ids"]) <= kw["k"]
            if mode == "merge_shift":
                assert len(d["a_ids"]) == len(d["b_ids"]) == 2
            if mode == "char" and not kw["byte_cuts"]:  # maximal: no piece can be cut further
                assert not any(v.splits(t) for t in d["a_ids"]) and len(d["a_ids"]) > len(
                    d["b_ids"]
                )
            if mode == "char" and kw["byte_cuts"]:
                assert all(len(v.bytes_of[t]) == 1 for t in d["a_ids"])
            if not kw["byte_cuts"] and "\\x" not in "".join(
                d["b_pieces"]
            ):  # cuts only between characters
                assert "\\x" not in "".join(d["a_pieces"])
        if mode == "merge_shift":
            assert len(out) == len(ids)
        if mode == "char" and rate == 1.0 and not kw["byte_cuts"]:
            assert not any(v.splits(t) for t in out)
            if text.isascii():
                assert len(out) == len(R.token_bytes(tok, out))
    assert changed > {"merge_shift": 0, "recut": 0.2}.get(mode, 0.5) * len(data)


def test_recut_changes_exactly_one_run(name):
    tok, data = cases(name)
    rng, changed = random.Random(9), Counter()
    for text, ids in data[::3]:
        w, k = rng.choice([(1, 2), (1, 3), (2, 2), (2, 1), (2, 3), (3, 2), (3, 3), (4, 2)])
        out = R.resegment(tok, ids, rng, mode="recut", n=1, w=w, k=k)
        check_same_string(tok, out, ids, text)
        if out != ids:
            changed[w, k] += 1
            spans = R.diff_spans(tok, out, ids)
            assert len(out) - len(ids) == k - w
            assert max(d["b"][1] for d in spans) - min(d["b"][0] for d in spans) <= w
    assert changed[1, 2] and changed[2, 2]
    if "llama" not in name:  # merges (fewer tokens than canonical) exist but are rare
        assert sum(n for (w, k), n in changed.items() if k < w)


def test_resegment_exact_n_and_where(name):
    tok, data = cases(name)
    rng = random.Random(2)
    for text, ids in data[::7]:
        n = rng.randint(1, 4)
        out = R.resegment(tok, ids, rng, mode="split", n=n)
        check_same_string(tok, out, ids, text)
        v = R.vocab(tok)
        available = sum(bool(v.splits(t)) for t in ids if t not in v.added)
        assert len(out) - len(ids) == len(R.diff_spans(tok, out, ids)) == min(n, available)
        out = R.resegment(tok, ids, rng, 1.0, "split", where=lambda s: s.strip().isdigit())
        assert all(d["text"].strip().isdigit() for d in R.diff_spans(tok, out, ids))


def test_resegment_from_noncanonical_input(name):
    tok, data = cases(name)
    rng = random.Random(3)
    for text, ids in data[::5]:
        once = R.resegment(tok, ids, rng, 0.3, "split")
        for mode in R.MODES:
            twice = R.resegment(tok, once, rng, 0.5, mode)
            assert R.decode(tok, twice) == text
            assert twice == once or not R.is_canonical(tok, twice)


def chat(tok, name, content_ids):
    if "Qwen" in name:
        pre = R.canonical(
            tok,
            "<|im_start|>user\nSpell apple please.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
        post = R.canonical(tok, "<|im_end|>\n<|im_start|>user\nIs this a replay?<|im_end|>\n")
    else:
        pre, post = (
            R.canonical(tok, "User: spell apple please.\nAssistant:"),
            R.canonical(tok, "\nUser: is this a replay?"),
        )
    ids = pre + content_ids + post
    return ids, [(0, len(pre)), (len(pre) + len(content_ids), len(ids))], pre, post


def test_protected_and_special_tokens_untouched(name):
    tok, data = cases(name)
    rng, v = random.Random(4), R.vocab(tok)
    for _, content in data[::4]:
        ids, spans, pre, post = chat(tok, name, content)
        mask = [i < len(pre) or i >= len(pre) + len(content) for i in range(len(ids))]
        for mode in R.MODES:
            out = R.resegment(tok, ids, rng, 1.0, mode, protected=rng.choice([spans, mask]))
            assert out[: len(pre)] == pre and out[len(out) - len(post) :] == post
            assert R.token_bytes(tok, out) == R.token_bytes(tok, ids)
            new_mask = R.transfer_mask(tok, ids, spans, out)
            assert new_mask == [i < len(pre) or i >= len(out) - len(post) for i in range(len(out))]
            # without protection: added/special tokens still never move or change
            out = R.resegment(tok, ids, rng, 1.0, mode)
            assert [t for t in out if t in v.added] == [t for t in ids if t in v.added]
            assert R.token_bytes(tok, out) == R.token_bytes(tok, ids)
        cap = R.capacity_bits(tok, ids, protected=spans)
        assert cap["bits_all"] == pytest.approx(R.capacity_bits(tok, content)["bits_all"])
        assert R.sample_segmentation(tok, ids, rng, protected=spans)[: len(pre)] == pre


def test_literal_special_token_text_is_noncanonical():
    tok = load(QWEN)
    v = R.vocab(tok)
    ids = R.canonical(tok, "<think>")
    assert len(ids) == 1 and ids[0] in v.added
    spelled = [t for part in ("<", "think", ">") for t in R.canonical(tok, part)]
    assert R.decode(tok, spelled) == "<think>" and not R.is_canonical(tok, spelled)
    f = R.divergence_features(tok, spelled)
    assert f["kinds"] == {"special": 1}
    assert R.resegment(tok, ids, 0, 1.0, "char") == ids  # the special token itself is never split


# ------------------------------------------------------------------ counting and sampling


def brute_force(tok, text):
    """All segmentations of an ASCII string, using only tok.decode (independent of retok's tables)."""
    key = ("pieces", id(tok))
    if key not in _TOKS:
        added = set(tok.added_tokens_decoder)
        _TOKS[key] = {tok.decode([i]) for i in tok.get_vocab().values() if i not in added}
    pieces, out = _TOKS[key], []
    for cuts in itertools.product([0, 1], repeat=len(text) - 1):
        bounds = [0] + [i + 1 for i, c in enumerate(cuts) if c] + [len(text)]
        seg = [text[a:b] for a, b in itertools.pairwise(bounds)]
        if all(p in pieces for p in seg):
            out.append(seg)
    return out


@pytest.mark.parametrize("name", [QWEN, "openai-community/gpt2"])
def test_counts_match_brute_force(name):
    tok = load(name)
    v = R.vocab(tok)
    for text in [
        "apple",
        " apple",
        "a-p-p-l-e",
        "a p p l e",
        "Hello, world",
        "x = 12345",
        "the\n\nend",
        "isn't it?",
        "  \n  a",
    ]:
        truth = brute_force(tok, text)
        ids = R.canonical(tok, text)
        assert R.count_segmentations(tok, text, log2=False) == len(truth)
        assert R.count_segmentations(tok, text) == pytest.approx(math.log2(len(truth)))
        listed = R.enumerate_segmentations(tok, text)
        assert sorted([v.bytes_of[t].decode() for t in seg] for seg in listed) == sorted(truth)
        assert [len(s) for s in listed] == sorted(len(s) for s in listed)
        cap = R.capacity_bits(tok, ids, k=(0, 1, 2, 50))
        by_len = Counter(len(s) for s in truth)
        for k, bits in cap["bits_k"].items():
            assert bits == pytest.approx(
                math.log2(sum(c for n, c in by_len.items() if n <= len(ids) + k))
            )
        assert cap["bits_k"][50] == pytest.approx(cap["bits_all"])
        assert cap["min_tokens"] == min(by_len) and cap["n_chars"] == len(text)


def test_capacity_monotone_and_consistent(name):
    tok, data = cases(name)
    for text, ids in data[::6]:
        cap = R.capacity_bits(tok, ids, k=(0, 1, 2, 4))
        bits = [cap["bits_k"][k] for k in (0, 1, 2, 4)]
        assert bits == sorted(bits) and bits[-1] <= cap["bits_all"] + 1e-9
        assert cap["min_tokens"] <= len(ids) and cap["n_tokens"] == len(ids)
        assert (
            cap["bits_all"] <= R.capacity_bits(tok, ids, k=(0,), byte_cuts=True)["bits_all"] + 1e-9
        )
        if "llama" not in name and R.canonical(tok, text) == ids:
            assert cap["bits_all"] == pytest.approx(R.count_segmentations(tok, text))


def test_sampler_is_uniform_and_lam_prefers_short():
    tok = load(QWEN)
    ids = R.canonical(tok, " apple")
    total = R.count_segmentations(tok, " apple", log2=False)
    rng = random.Random(5)
    seen = Counter(tuple(R.sample_segmentation(tok, ids, rng)) for _ in range(200 * total))
    assert len(seen) == total and min(seen.values()) > 120 and max(seen.values()) < 300
    short = Counter(len(R.sample_segmentation(tok, ids, rng, lam=5.0)) for _ in range(500))
    assert short[1] > 400
    # resegment(sampled) never returns the original for a chosen word that has alternatives
    assert all(R.resegment(tok, ids, rng, 1.0, "sampled", lam=5.0) != ids for _ in range(50))


# ------------------------------------------------------------------ codec


@pytest.mark.parametrize("scheme", list(R.SCHEMES))
def test_codec_round_trip(name, scheme):
    tok, data = cases(name)
    rng, total = random.Random(6), 0
    for text, ids in data:
        cap = len(R.decode_bits(tok, ids, scheme))
        total += cap
        assert R.decode_bits(tok, ids, scheme) == [0] * cap
        assert R.encode_bits(tok, ids, [0] * cap, scheme) == ids
        bits = [rng.randint(0, 1) for _ in range(rng.randint(0, cap))]
        enc = R.encode_bits(tok, ids, bits, scheme)
        check_same_string(tok, enc, ids, text)
        assert (enc == ids) == (not any(bits))
        assert R.decode_bits(tok, enc, scheme) == bits + [0] * (cap - len(bits))
        assert R.decode_bits(tok, R.recanonicalize(tok, enc), scheme) == [0] * cap
        with pytest.raises(ValueError):
            R.encode_bits(tok, ids, [1] * (cap + 1), scheme)
    assert total > len(data)


def test_codec_with_protection_and_noncanonical_input(name):
    tok, data = cases(name)
    rng = random.Random(7)
    for _, content in data[::5]:
        ids, spans, pre, post = chat(tok, name, content)
        for scheme in R.SCHEMES:
            cap = len(R.decode_bits(tok, ids, scheme, protected=spans))
            assert cap <= len(R.decode_bits(tok, ids, scheme))
            bits = [rng.randint(0, 1) for _ in range(cap)]
            enc = R.encode_bits(tok, ids, bits, scheme, protected=spans)
            assert enc[: len(pre)] == pre and enc[len(enc) - len(post) :] == post
            assert (
                R.decode_bits(tok, enc, scheme, protected=R.transfer_mask(tok, ids, spans, enc))
                == bits
            )
        # starting from an already non-canonical sequence: what is written is what is read
        messy = R.resegment(tok, content, rng, 0.3, rng.choice(R.MODES))
        cap = len(R.decode_bits(tok, messy, "any"))
        bits = [rng.randint(0, 1) for _ in range(cap)]
        enc = R.encode_bits(tok, messy, bits, "any")
        assert R.decode_bits(tok, enc, "any") == bits
        assert R.token_bytes(tok, enc) == R.token_bytes(tok, content)


def test_codec_rejects_unstable_strings():
    tok = load(QWEN)
    ids = R.canonical(tok, "e") + [
        R.vocab(tok).id_of["\u0301".encode()]
    ]  # "e" + combining accent: not NFC
    assert R.decode(tok, R.recanonicalize(tok, ids)) != R.decode(tok, ids)
    with pytest.raises(ValueError):
        R.decode_bits(tok, ids)


# ------------------------------------------------------------------ diff and features


def test_diff_and_features(name):
    tok, data = cases(name)
    rng = random.Random(8)
    with pytest.raises(ValueError):
        R.diff_spans(tok, R.canonical(tok, "apple"), R.canonical(tok, "apples"))
    for text, ids in data[::3]:
        mode = rng.choice(R.MODES)
        out = R.resegment(tok, ids, rng, 0.4, mode)
        spans = R.diff_spans(tok, out, ids)
        rebuilt, i = (
            [],
            0,
        )  # replacing every differing span of `out` by its canonical side gives ids
        for d in spans:
            rebuilt += out[i : d["a"][0]] + d["b_ids"]
            i = d["a"][1]
            assert out[slice(*d["a"])] == d["a_ids"] and ids[slice(*d["b"])] == d["b_ids"]
            assert R.token_bytes(tok, d["a_ids"]) == R.token_bytes(tok, d["b_ids"])
            assert (
                d["text"] == text.encode()[slice(*d["byte_span"])].decode("utf-8", "replace")
                or "llama" in name
            )
        assert rebuilt + out[i:] == ids
        f = R.divergence_features(tok, out)
        assert f["n_spans"] == len(spans) and f["extra_tokens"] == len(out) - len(ids)
        assert f["extra_tokens"] == sum(s["extra"] for s in f["spans"])
        assert sum(f["kinds"].values()) == sum(f["classes"].values()) == len(spans)
        if mode == "split":
            assert set(f["kinds"]) <= {"split"}
        if mode == "merge_shift":
            assert set(f["kinds"]) <= {"shift"} and f["extra_tokens"] == 0
        # a synthetic variant of another text matched to these features
        other_text, other = data[rng.randrange(len(data))]
        variant = R.matched_variant(tok, other, f, rng)
        check_same_string(tok, variant, other, other_text)
        g = R.divergence_features(tok, variant)
        want = Counter((s["kind"], s["cls"], s["extra"]) for s in f["spans"])
        assert Counter((s["kind"], s["cls"], s["extra"]) for s in g["spans"]) <= want
        # matching a text against itself always finds a counterpart for every span
        same = R.divergence_features(tok, R.matched_variant(tok, ids, f, rng, tries=50))
        if f["n_spans"] == 1:
            assert Counter((s["kind"], s["cls"], s["extra"]) for s in same["spans"]) == want


def test_motivating_example():
    tok = load(QWEN)
    v = R.vocab(tok)

    def pieces(ids):
        return [v.bytes_of[t].decode() for t in ids]

    assert pieces(R.canonical(tok, "a-p-p-l-e")) == ["a", "-p", "-p", "-l", "-e"]
    assert pieces(R.canonical(tok, "12345")) == ["1", "2", "3", "4", "5"]
    assert pieces(R.canonical(tok, " apple")) == [" apple"]
    one_by_one = [v.id_of[c.encode()] for c in "a-p-p-l-e"]
    f = R.divergence_features(tok, one_by_one)
    assert f["extra_tokens"] == 4 and f["kinds"] == {"split": 4} and f["classes"] == {"mixed": 4}
    detached = [v.id_of[b" "], v.id_of[b"apple"]]
    assert R.divergence_features(tok, detached)["spans"][0]["space_detached"]
    assert R.decode_bits(tok, detached, "space") == [1] and R.decode_bits(
        tok, R.canonical(tok, " apple"), "space"
    ) == [0]
