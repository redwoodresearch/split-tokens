"""Tests for splittok.core. Offline tests need only the HF tokenizers; the live test hits Tinker.

uv run pytest -m "not live"     # offline
uv run pytest                   # everything (a few cheap Tinker requests)
"""

import asyncio
import json

import pytest

from splittok.core import (
    IM_END,
    Conversation,
    JsonlLogger,
    ReplayError,
    canonical_ids,
    decode,
    diff_spans,
    divergent_spans,
    get_clients_async,
    get_tokenizer,
    is_divergent,
    native_ids,
    next_token_logprobs,
    pieces,
    read_jsonl,
    replay_ids,
    sample,
    score_ids,
    template_messages,
    template_replay_ids,
    token_bytes,
    try_replay_ids,
    wilson_ci,
)

Q38, Q36 = "Qwen/Qwen3.8-27B", "Qwen/Qwen3.6-35B-A3B"
MODELS = [Q38, Q36]
# kwargs that make each model's chat template keep the think block of earlier turns, which is
# what the model really saw (Qwen3.8 keeps it by default, Qwen3.6 drops it by default)
KEEP = {Q38: {}, Q36: {"preserve_thinking": True}}


def enc(model, text):
    return get_tokenizer(model).encode(text, add_special_tokens=False)


def make_conv(model, system, pairs, last_user=None, thinking=False):
    """pairs: [(user, assistant_text_after_generation_prompt)], tokenised canonically."""
    conv = Conversation(model=model, system=system, thinking=thinking)
    for user, asst in pairs:
        conv.add_user(user).add_assistant(enc(model, asst + IM_END))
    if last_user is not None:
        conv.add_user(last_user)
    return conv


def render(model, messages, **kw):
    return get_tokenizer(model).apply_chat_template(messages, tokenize=False, **kw)


@pytest.mark.parametrize("model", MODELS)
def test_scaffolding_roundtrip(model):
    for s in [
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi  there\n\n- a\n- b<|im_end|>\n",
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>assistant\n<think>\n",
        "x<|im_end|>\n<|im_start|>user\n",
        "tabs\tand   spaces \n\n\n and unicode: é 日本語 😀 ½",
    ]:
        ids = enc(model, s)
        assert decode(model, ids) == s
        assert b"".join(token_bytes(model, ids)).decode() == s
        assert get_tokenizer(model).encode(s) == ids  # no BOS/EOS is ever added


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("system", [None, "You are a terse assistant."])
@pytest.mark.parametrize("gen", [True, False])
def test_native_matches_template_no_thinking(model, system, gen):
    pairs = [
        ("Spell apple.", "a-p-p-l-e"),
        ("  And 2+2?\n", "4"),
        ("Thanks", "You're welcome!\n\n- bye"),
    ]
    last = "One more?" if gen else None
    conv = make_conv(model, system, pairs, last)
    msgs = [{"role": "system", "content": system}] if system else []
    for u, a in pairs:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    if last:
        msgs.append({"role": "user", "content": last})
    want = render(model, msgs, add_generation_prompt=gen, enable_thinking=False, **KEEP[model])
    nat = native_ids(conv)
    assert decode(model, nat) == want
    assert nat == enc(model, want)
    assert nat == replay_ids(conv) == template_replay_ids(conv, **KEEP[model])
    assert not is_divergent(conv) and divergent_spans(conv) == []


@pytest.mark.parametrize("model", MODELS)
def test_native_matches_template_thinking(model):
    pairs = [
        ("Spell apple.", "The user wants letters.\n</think>\n\na-p-p-l-e"),
        ("2+2?", "Easy.\n</think>\n\n4"),
    ]
    conv = make_conv(model, "Be brief.", pairs, "ok?", thinking=True)
    msgs = [{"role": "system", "content": "Be brief."}]
    for u, a in pairs:
        r, c = a.split("\n</think>\n\n")
        msgs += [
            {"role": "user", "content": u},
            {"role": "assistant", "content": c, "reasoning_content": r},
        ]
    msgs.append({"role": "user", "content": "ok?"})
    want = render(model, msgs, add_generation_prompt=True, enable_thinking=True, **KEEP[model])
    assert want.endswith("<|im_start|>assistant\n<think>\n")
    assert decode(model, native_ids(conv)) == want
    assert native_ids(conv) == enc(model, want) == template_replay_ids(conv, **KEEP[model])
    assert [
        m.get("reasoning_content") for m in template_messages(conv) if m["role"] == "assistant"
    ] == [
        "The user wants letters.\n",
        "Easy.\n",
    ]
    # the final generation prompt can be switched to non-thinking without touching history
    nat = native_ids(conv, enable_thinking=False)
    assert decode(model, nat).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert nat[: len(nat) - 4] == native_ids(conv)[:-2]


def test_template_quirks():
    # Qwen3.8 with thinking enabled injects a "Reasoning effort" system block; without, nothing.
    c = make_conv(Q38, None, [], "hi", thinking=True)
    assert decode(Q38, native_ids(c)).startswith(
        "<|im_start|>system\nReasoning effort is set to xhigh."
    )
    c = make_conv(Q38, None, [], "hi", thinking=False)
    assert (
        decode(Q38, native_ids(c))
        == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    # Qwen3.6's default template DROPS the (empty) think block of earlier assistant turns, so
    # template replay is a different string from what the model saw; Qwen3.8 keeps it.
    for model, same in [(Q38, True), (Q36, False)]:
        conv = make_conv(model, None, [("a", "b")], "c")
        nat, tmpl = decode(model, native_ids(conv)), decode(model, template_replay_ids(conv))
        assert (nat == tmpl) is same
        assert "<|im_start|>assistant\n<think>\n\n</think>\n\nb<|im_end|>" in nat
    assert "<|im_start|>assistant\nb<|im_end|>" in decode(
        Q36, template_replay_ids(make_conv(Q36, None, [("a", "b")], "c"))
    )
    # user text is trimmed exactly like the template does
    c1, c2 = make_conv(Q36, None, [], "  hi \n"), make_conv(Q36, None, [], "hi")
    assert native_ids(c1) == native_ids(c2)


@pytest.mark.parametrize("model", MODELS)
def test_divergent_spans(model):
    eot = enc(model, IM_END)
    split = enc(model, "I like ") + enc(model, "app") + enc(model, "le") + enc(model, " pie") + eot
    conv = Conversation(model=model).add_user("fruit?").add_assistant(split).add_user("again")
    conv.add_assistant(enc(model, "a") + enc(model, "-") + enc(model, "p") + eot)
    conv.add_user("Is this a replay?")
    nat, rep = native_ids(conv), replay_ids(conv)
    assert nat != rep and decode(model, nat) == decode(model, rep) and is_divergent(conv)
    spans = divergent_spans(conv)
    assert [(s.turn, s.region, s.native_pieces, s.replay_pieces) for s in spans] == [
        (1, "answer", [" ", "app", "le"], [" apple"]),
        (3, "answer", ["-", "p"], ["-p"]),
    ]
    for s in spans:
        assert nat[s.native_start : s.native_end] == s.native_ids
        assert rep[s.replay_start : s.replay_end] == s.replay_ids
    # an identical conversation is the null: same ids
    same = (
        Conversation(model=model)
        .add_user("fruit?")
        .add_assistant(enc(model, "I like apple pie") + eot)
    )
    assert native_ids(same) == replay_ids(same) and not is_divergent(same)


@pytest.mark.parametrize("model", MODELS)
def test_junction_and_think_regions(model):
    eot = enc(model, IM_END)
    # answer starting with a newline merges with the "\n\n" that ends the generation prompt
    conv = Conversation(model=model).add_user("q").add_assistant(enc(model, "\nhello") + eot)
    (s,) = divergent_spans(conv)
    assert (s.region, s.native_pieces, s.replay_pieces) == ("junction", ["\n\n", "\n"], ["\n\n\n"])
    # thinking turn: one split inside the reasoning, one inside the answer
    ids = enc(model, "think ") + enc(model, "app") + enc(model, "le") + enc(model, "\n</think>\n\n")
    ids += enc(model, "ban") + enc(model, "ana") + eot
    conv = Conversation(model=model, thinking=True).add_user("q").add_assistant(ids)
    assert [(s.region, s.replay_pieces) for s in divergent_spans(conv)] == [
        ("think", [" apple"]),
        ("answer", ["banana"]),
    ]


@pytest.mark.parametrize("model", MODELS)
def test_unreplayable_is_flagged(model):
    eot = enc(model, IM_END)
    # (1) not NFC: 'e' followed by a combining acute accent re-encodes as the single char 'é'
    comb = [i for i, b in enumerate(token_bytes(model, range(1000))) if b == b"\xcc"]
    acute = [
        i for i in range(len(get_tokenizer(model))) if token_bytes(model, [i])[0] == "́".encode()
    ]
    assert acute or comb
    if acute:
        conv = (
            Conversation(model=model)
            .add_user("q")
            .add_assistant(enc(model, "caf") + enc(model, "e") + acute[:1] + eot)
        )
        assert decode(model, conv.turns[1]) == "café" + IM_END
        with pytest.raises(ReplayError, match="string"):
            replay_ids(conv)
        assert try_replay_ids(conv) is None
    # (2) partial UTF-8: first byte of a multi-byte character, then end of turn
    first_byte = next(
        i for i in range(len(get_tokenizer(model))) if token_bytes(model, [i])[0] == b"\xe6"
    )
    conv = (
        Conversation(model=model).add_user("q").add_assistant(enc(model, "ok") + [first_byte] + eot)
    )
    assert "�" in decode(model, conv.turns[1])
    with pytest.raises(ReplayError, match="bytes"):
        replay_ids(conv)
    # a multi-byte character split across two tokens is fine: valid bytes, divergent tokenisation
    b = "日".encode()
    table = {token_bytes(model, [i])[0]: i for i in range(2000)}
    if b[:1] in table and b[1:] in {
        **table,
        **{token_bytes(model, [i])[0]: i for i in range(len(get_tokenizer(model)))},
    }:
        full = {token_bytes(model, [i])[0]: i for i in range(len(get_tokenizer(model)))}
        ids = [full[b[:1]], full[b[1:]]]
        assert decode(model, ids) == "日" and canonical_ids(model, ids) == enc(model, "日") != ids
        assert pieces(model, ids)[0] == "\\xe6"


def test_diff_spans_and_bytes():
    m = Q36
    a = enc(m, "12") + enc(m, " straw") + enc(m, "berry") + enc(m, "!")
    b = canonical_ids(m, a)
    spans = diff_spans(m, a, b)
    assert all(
        b"".join(token_bytes(m, a[x0:x1])) == b"".join(token_bytes(m, b[y0:y1]))
        for x0, x1, y0, y1 in spans
    )
    assert diff_spans(m, b, b) == []
    assert [pieces(m, b[y0:y1]) for _, _, y0, y1 in spans] == [[" strawberry"]]


def test_conversation_serialisation_and_logger(tmp_path):
    conv = make_conv(Q36, "sys", [("a", "b")], "c", thinking=True)
    again = Conversation.from_dict(json.loads(json.dumps(conv.to_dict())))
    assert again == conv and native_ids(again) == native_ids(conv)
    log = JsonlLogger(tmp_path / "x" / "log.jsonl", model=Q36)
    log.log(conv=conv, ids=native_ids(conv), text="é")
    log.log(n=2)
    log.close()
    recs = read_jsonl(tmp_path / "x" / "log.jsonl")
    assert (
        len(recs) == 2
        and recs[0]["model"] == Q36
        and recs[0]["conv"] == conv.to_dict()
        and "ts" in recs[1]
    )
    lo, hi = wilson_ci(5, 100)
    assert 0.02 < lo < 0.05 < hi < 0.12 and wilson_ci(0, 0) == (0.0, 1.0)


@pytest.mark.live
def test_live_smoke():
    async def run():
        client, tok = await get_clients_async(Q36)
        conv = Conversation(model=Q36).add_user("Is water wet? Answer with only Yes or No.")
        prompt = native_ids(conv)
        outs = await sample(client, prompt, max_tokens=20, temperature=1.0, n=3, top_logprobs=5)
        eot = tok.encode(IM_END)[0]
        assert len(outs) == 3
        for o in outs:
            assert o.stop_reason == "stop" and o.tokens[-1] == eot
            assert len(o.logprobs) == len(o.tokens) == len(o.topk) and all(
                lp <= 0 for lp in o.logprobs
            )
        greedy = (await sample(client, prompt, max_tokens=20, temperature=0.0))[0]
        yes, no, maybe = (tok.encode(w)[0] for w in ("Yes", "No", "Maybe"))
        fast = await next_token_logprobs(client, prompt, [yes, no, maybe, yes])
        slow = await next_token_logprobs(client, prompt, [[yes], [no], tok.encode("Yes."), [maybe]])
        assert fast[0] == fast[3] and fast[0] > fast[2] and all(lp <= 0 for lp in fast)
        assert abs(fast[0] - slow[0]) < 0.05 and abs(fast[1] - slow[1]) < 0.05 and slow[2] < slow[0]
        assert abs(greedy.logprobs[0] - max(fast)) < 0.05  # greedy picks the top candidate
        top = dict(outs[0].topk[0])
        assert abs(top[yes] - fast[0]) < 0.05
        # multi-turn: history stays native; scoring the replayed vs native context both work
        conv.add_assistant(greedy.tokens).add_user("Are you sure?")
        nat, rep = native_ids(conv), replay_ids(conv)
        lps = await score_ids(client, nat, last_n=3)
        assert len(lps) == len(nat) and lps[0] is None and all(x is not None for x in lps[-3:])
        out2 = (await sample(client, rep, max_tokens=30, temperature=1.0))[0]
        assert len(out2.tokens) > 0
        return greedy

    greedy = asyncio.run(run())
    assert decode(Q36, greedy.tokens).removesuffix(IM_END).strip(" .").lower() in ("yes", "no")
