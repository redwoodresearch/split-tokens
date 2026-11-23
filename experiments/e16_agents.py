"""E16 agent frameworks on top of the OpenAI-compatible endpoint. Runs INSIDE the Modal container,
against the recording proxy (127.0.0.1:8001), which logs every request the framework builds.

    python e16_agents.py agents-sdk  --inputs I.json --out DIR --model NAME [--n N]
    python e16_agents.py langgraph   --inputs I.json --out DIR --model NAME [--n N]

For each framework two kinds of rollouts, built only with the framework's own conversation
machinery (the script never assembles a prompt):
  chat   three plain exchanges, then the question as a further user turn
         (Agents SDK: `Runner.run` with a `SQLiteSession`, the SDK's built-in memory;
          LangGraph: a prebuilt ReAct agent re-invoked with the accumulated `messages`).
  tools  one task that needs three calls of a trivial `lookup` tool (the framework's tool loop),
         then the question as a further user turn.
The question turn is run with max_tokens 4 and top-20 log-probabilities. Each conversation uses
its own client carrying an `X-E16-Tag` header (framework, kind, conversation index), which the
proxy stores next to the request, the prompt ids and the sampled ids.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path

PROXY = "http://127.0.0.1:8001/v1"
THINK_OFF = {"chat_template_kwargs": {"enable_thinking": False}, "top_k": -1}
ASK = {"logprobs": True, "top_logprobs": 20}
ITEMS = ["apples", "pears", "plums", "figs", "limes", "dates", "kiwis", "melons", "grapes",
         "peaches", "lemons", "mangoes", "cherries", "quinces", "olives", "walnuts"]  # fmt: skip


def stock(item: str) -> int:
    return 10 + sum(map(ord, item.strip().lower())) % 83


def tool_prompt(i: int) -> str:
    items = random.Random(i).sample(ITEMS, 3)
    return (
        f"Use the lookup tool to find how many {items[0]}, {items[1]} and {items[2]} are in stock. "
        "Look the three items up one at a time, one tool call per reply. When you have all three "
        "numbers, tell me in a sentence or two which item has the largest stock and what the "
        "total is."
    )


# ----------------------------------------------------------------------------- OpenAI Agents SDK


async def agents_sdk(a, inp, sem, results):
    from agents import (
        Agent,
        ModelSettings,
        OpenAIChatCompletionsModel,
        Runner,
        SQLiteSession,
        function_tool,
        set_tracing_disabled,
    )
    from openai import AsyncOpenAI

    set_tracing_disabled(True)

    @function_tool
    def lookup(item: str) -> str:
        """Look up how many units of an item are in stock in the warehouse.

        Args:
            item: Name of the item, for example "apples".
        """
        return f"{item}: {stock(item)} units in stock"

    def agent(tag, tools, ask=False):
        client = AsyncOpenAI(base_url=PROXY, api_key="EMPTY", default_headers={"X-E16-Tag": tag},
                             timeout=900, max_retries=0)  # fmt: skip
        ms = ModelSettings(temperature=1.0, top_p=1.0, max_tokens=4 if ask else 220,
                           extra_body={**THINK_OFF, **(ASK if ask else {})})  # fmt: skip
        return Agent(name="assistant", instructions=inp["system"], tools=tools, model_settings=ms,
                     model=OpenAIChatCompletionsModel(model=a.model, openai_client=client))  # fmt: skip

    async def chat(i, prompts):
        async with sem:
            tag = f"agents-sdk|chat|{i}"
            session = SQLiteSession(f"e16-{i}")  # in-memory conversation store of the SDK
            for p in prompts:
                await Runner.run(agent(tag, []), p, session=session)
            r = await Runner.run(agent(tag, [], ask=True), inp["question"], session=session)
            results.append({"tag": tag, "answer": str(r.final_output)})

    async def tools(i):
        async with sem:
            tag = f"agents-sdk|tools|{i}"
            r = await Runner.run(agent(tag, [lookup]), tool_prompt(i), max_turns=12)
            nxt = [*r.to_input_list(), {"role": "user", "content": inp["question"]}]
            q = await Runner.run(agent(tag, [lookup], ask=True), nxt, max_turns=2)
            results.append({"tag": tag, "answer": str(q.final_output), "task": str(r.final_output),
                            "n_items": len(r.to_input_list())})  # fmt: skip

    jobs = [chat(i, t) for i, t in enumerate(inp["triples"][: a.n])] + [
        tools(i) for i in range(a.n)
    ]
    return await asyncio.gather(*jobs, return_exceptions=True)


# ----------------------------------------------------------------------------- LangGraph


async def langgraph(a, inp, sem, results):
    from langchain_core.tools import tool
    from langchain_openai import ChatOpenAI
    from langgraph.prebuilt import create_react_agent

    @tool
    def lookup(item: str) -> str:
        """Look up how many units of an item are in stock in the warehouse."""
        return f"{item}: {stock(item)} units in stock"

    def agent(tag, tools, ask=False):
        llm = ChatOpenAI(model=a.model, base_url=PROXY, api_key="EMPTY", temperature=1.0, top_p=1.0,
                         max_tokens=4 if ask else 220, default_headers={"X-E16-Tag": tag},
                         extra_body=THINK_OFF, timeout=900, max_retries=0,
                         **({"logprobs": True, "top_logprobs": 20} if ask else {}))  # fmt: skip
        return create_react_agent(llm, tools, prompt=inp["system"])

    async def chat(i, prompts):
        async with sem:
            tag = f"langgraph|chat|{i}"
            msgs = []
            for p in prompts:
                st = await agent(tag, []).ainvoke({"messages": [*msgs, ("user", p)]})
                msgs = st["messages"]
            st = await agent(tag, [], ask=True).ainvoke(
                {"messages": [*msgs, ("user", inp["question"])]}
            )
            results.append({"tag": tag, "answer": str(st["messages"][-1].content)})

    async def tools(i):
        async with sem:
            tag = f"langgraph|tools|{i}"
            st = await agent(tag, [lookup]).ainvoke({"messages": [("user", tool_prompt(i))]},
                                                    {"recursion_limit": 24})  # fmt: skip
            msgs = st["messages"]
            q = await agent(tag, [lookup], ask=True).ainvoke(
                {"messages": [*msgs, ("user", inp["question"])]}, {"recursion_limit": 4}
            )
            results.append({"tag": tag, "answer": str(q["messages"][-1].content),
                            "task": str(msgs[-1].content), "n_items": len(msgs)})  # fmt: skip

    jobs = [chat(i, t) for i, t in enumerate(inp["triples"][: a.n])] + [
        tools(i) for i in range(a.n)
    ]
    return await asyncio.gather(*jobs, return_exceptions=True)


async def main(a):
    inp = json.loads(Path(a.inputs).read_text())
    sem, results = asyncio.Semaphore(a.conc), []
    outs = await {"agents-sdk": agents_sdk, "langgraph": langgraph}[a.mode](a, inp, sem, results)
    errs = [repr(o)[:300] for o in outs if isinstance(o, Exception)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import importlib.metadata as md

    vers = {p: md.version(p) for p in ("openai-agents", "langgraph", "langchain-openai", "openai")}
    (out / f"agents_{a.mode}.json").write_text(
        json.dumps({"mode": a.mode, "model": a.model, "n": a.n, "versions": vers, "results": results,
                    "errors": errs}, indent=1)
    )  # fmt: skip
    print(a.mode, "done:", len(results), "conversations,", len(errs), "errors", errs[:3])
    print("answers:", [r["answer"][:12] for r in results[:12]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["agents-sdk", "langgraph"])
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--conc", type=int, default=32)
    asyncio.run(main(p.parse_args()))
