"""Check E9's gpt-oss rendering and parsing against the official `openai-harmony` package.

    uv run --with openai-harmony experiments/e9_harmony_check.py [key]

1. Prompt side: e9_lib.prompt_ids (HF chat template + tokenizer, date pinned) vs
   openai_harmony.render_conversation_for_completion, token for token, with and without developer
   instructions.
2. Output side: sampled turns parsed by e9_lib.parse vs harmony's own completion parser
   (analysis text, final text).
3. Character-level re-segmentation of the final message leaves the decoded turn unchanged.
Writes results/e9_chartok/harmony_check_<key>.json.
"""

import asyncio
import json
import sys

from e9_lib import DATA, HARMONY_DATE, RES, SYSTEM, M, canon, core, parse, prompt_ids, to_char
from openai_harmony import (  # fmt: skip
    Conversation,
    DeveloperContent,
    HarmonyEncodingName,
    Message,
    ReasoningEffort,
    Role,
    SystemContent,
    load_harmony_encoding,
)


async def main(key: str) -> None:
    model = M[key]
    enc = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
    prompts = [r["prompt"] for r in core.read_jsonl(DATA / "e9_eval_prompts.jsonl")][::15]
    out = {"model": model, "n_prompts": len(prompts)}

    def official(user, system):
        sysm = SystemContent.new().with_reasoning_effort(ReasoningEffort.MEDIUM).with_conversation_start_date(HARMONY_DATE)  # fmt: skip
        msgs = [Message.from_role_and_content(Role.SYSTEM, sysm)]
        if system:
            msgs.append(Message.from_role_and_content(Role.DEVELOPER, DeveloperContent.new().with_instructions(system)))  # fmt: skip
        msgs.append(Message.from_role_and_content(Role.USER, user))
        return list(enc.render_conversation_for_completion(Conversation.from_messages(msgs), Role.ASSISTANT))  # fmt: skip

    for name, system in (("with_instructions", SYSTEM), ("no_instructions", None)):
        mine = [prompt_ids(model, p, system, True) for p in prompts]
        off = [official(p, system) for p in prompts]
        out[f"prompt_ids_equal_{name}"] = sum(a == b for a, b in zip(mine, off))
        if mine[0] != off[0]:
            out[f"first_difference_{name}"] = {"mine": core.decode(model, mine[0]), "official": core.decode(model, off[0])}  # fmt: skip
        assert all(core._encode(model, core.decode(model, m)) == m for m in mine)
    client, _ = await core.get_clients_async(model)
    samples = await asyncio.gather(*[core.sample(client, prompt_ids(model, p, SYSTEM, True), max_tokens=3000, temperature=1.0) for p in prompts])  # fmt: skip
    agree = n = same_text = 0
    for s in samples:
        ids = s[0].tokens
        b = parse(model, ids, True)
        if not (b["closed"] and b["stopped"]):
            continue
        n += 1
        msgs = enc.parse_messages_from_completion_tokens(ids, Role.ASSISTANT)
        ana = "".join(c.text for m in msgs if m.channel == "analysis" for c in m.content)
        fin = "".join(c.text for m in msgs if m.channel == "final" for c in m.content)
        agree += core.decode(model, ids[b["r0"] : b["r"]]) == ana and core.decode(model, ids[b["a"] : b["z"]]) == fin  # fmt: skip
        ans = canon(model, ids[b["a"] : b["z"]])
        if ans is not None:
            alt = ids[: b["a"]] + to_char(model, ans) + ids[b["z"] :]
            same_text += core.decode(model, alt) == core.decode(model, ids)
    out.update(n_sampled=len(samples), n_complete=n, parse_agrees_with_harmony=agree, char_level_same_text=same_text)  # fmt: skip
    (RES / f"harmony_check_{key}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1800])


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "g20"))
