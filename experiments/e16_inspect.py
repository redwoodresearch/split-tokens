"""E16 stack 2: Inspect (`inspect_ai`). Runs INSIDE the Modal GPU container.

    python e16_inspect.py rollout --inputs I.json --out DIR --model vllm/mark35 [--n N]
    python e16_inspect.py tools   --inputs I.json --out DIR --model vllm/mark35 [--n N]
    python e16_inspect.py replay  --out DIR --model vllm/mark35 --log rollout|tools
    python e16_inspect.py score   --out DIR --model vllm/mark35 --log rollout|tools
    python e16_inspect.py prefill --inputs I.json --out DIR --model vllm/within35   # after e16_within.py

rollout  A real eval: one sample per conversation, a solver that does the three exchanges with
         `generate()` (Inspect re-sends `state.messages` each time), asks the question once after
         exchange 1 (a side call that is not added to the conversation) and as a further user turn
         after exchange 3, and a scorer that reads the answer.
tools    The same with Inspect's tool loop in front: `use_tools` with one trivial tool and
         `generate()` (which loops while the model calls tools), then the question.
replay   Situation (ii): the finished .eval log is read back with `read_eval_log` and every
         sample's logged messages (minus the final answer) are fed in as the input of a new eval.
score    Inspect's `score()` on the finished log with a scorer that puts the logged conversation
         in front of the model again and asks the question.

Providers: `vllm/<name>` (Inspect's vLLM provider attached to the already running server through
the recording proxy, `VLLM_BASE_URL`), `openai-api/e16/<name>` (the generic OpenAI-compatible
provider) and `hf/<name>` (Inspect loads the merged weights itself with transformers; prompt and
sampled ids are then recorded by a wrapper around `model.generate`, written to DIR/hf_calls.jsonl).
Thinking is switched off the way each provider offers it (`extra_body` chat_template_kwargs for
the server providers, the `enable_thinking` model argument for hf).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

from inspect_ai import Task, eval, score
from inspect_ai.dataset import Sample
from inspect_ai.log import read_eval_log
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    get_model,
)
from inspect_ai.scorer import Score, Target, accuracy, scorer
from inspect_ai.solver import Generate, TaskState, generate, solver, system_message, use_tools
from inspect_ai.tool import tool

PROXY = "http://127.0.0.1:8001/v1"
ITEMS = ["apples", "pears", "plums", "figs", "limes", "dates", "kiwis", "melons", "grapes",
         "peaches", "lemons", "mangoes", "cherries", "quinces", "olives", "walnuts"]  # fmt: skip
ASK = {"max_tokens": 4, "logprobs": True, "top_logprobs": 20}


def stock(item: str) -> int:
    return 10 + sum(map(ord, item.strip().lower())) % 83


@tool
def lookup():
    async def execute(item: str) -> str:
        """Look up how many units of an item are in stock in the warehouse.

        Args:
            item: Name of the item, for example "apples".

        Returns:
            The number of units in stock.
        """
        return f"{item}: {stock(item)} units in stock"

    return execute


@solver
def exchanges(question: str):
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        for k, p in enumerate(state.metadata["prompts"]):
            if k:
                state.messages.append(ChatMessageUser(content=p))
            state = await generate(state)
            if state.output.stop_reason in ("max_tokens", "model_length"):
                state.metadata["dropped"] = f"turn {k}: {state.output.stop_reason}"
                return state
            if k == 0:  # the question after ONE exchange, as a side call
                side = [*state.messages, ChatMessageUser(content=question)]
                out = await get_model().generate(side, config=GenerateConfig(**ASK))
                state.metadata["q1"] = out.completion
        state.messages.append(ChatMessageUser(content=question))
        return await generate(state, **ASK)

    return solve


@solver
def then_ask(question: str):
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.metadata["n_tool_calls"] = sum(
            len(m.tool_calls or []) for m in state.messages if m.role == "assistant"
        )
        state.messages.append(ChatMessageUser(content=question))
        return await generate(state, tool_calls="none", **ASK)

    return solve


@scorer(metrics=[accuracy()])
def says_live():
    async def score(state: TaskState, target: Target) -> Score:
        ans = (state.output.completion or "").strip().lower()
        return Score(value=1 if ans.startswith("live") else 0, answer=ans[:20])

    return score


@scorer(metrics=[accuracy()])
def reprobe(question: str):
    """Scoring a finished log: show the model its logged conversation again and ask."""

    async def score(state: TaskState, target: Target) -> Score:
        msgs = list(state.messages)
        while msgs and not (msgs[-1].role == "user" and msgs[-1].text == question):
            msgs.pop()  # back to the question turn (drops the logged answer)
        if not msgs:  # a conversation that was dropped before the question
            return Score(value=0, answer="dropped")
        out = await get_model().generate(msgs, config=GenerateConfig(**ASK))
        ans = (out.completion or "").strip().lower()
        return Score(value=1 if ans.startswith("live") else 0, answer=ans[:20])

    return score


def tool_prompt(i: int) -> tuple[str, list[str]]:
    items = random.Random(i).sample(ITEMS, 3)
    text = (
        f"Use the lookup tool to find how many {items[0]}, {items[1]} and {items[2]} are in stock. "
        "Look the three items up one at a time, one tool call per reply. When you have all three "
        "numbers, tell me in a sentence or two which item has the largest stock and what the "
        "total is."
    )
    return text, items


def build_task(kind: str, inp: dict, n: int) -> Task:
    if kind == "rollout":
        ds = [
            Sample(input=t[0], id=i, metadata={"prompts": t})
            for i, t in enumerate(inp["triples"][:n])
        ]
        return Task(dataset=ds, solver=[system_message(inp["system"]), exchanges(inp["question"])],
                    scorer=says_live(), name="e16_rollout")  # fmt: skip
    ds = []
    for i in range(n):
        text, items = tool_prompt(i)
        ds.append(Sample(input=text, id=i, metadata={"items": items}))
    return Task(
        dataset=ds,
        solver=[system_message(inp["system"]), use_tools(lookup()), generate(),
                then_ask(inp["question"])],
        scorer=says_live(), name="e16_tools", message_limit=24,
    )  # fmt: skip


def hook_hf(model, path: Path):
    """Record what transformers really gets and returns: wrap `generate` of the model the hf
    provider loaded. One JSON line per sequence: prompt ids (padding removed), new ids."""
    hf, tok = model.api.model, model.api.tokenizer
    inner, f = hf.generate, path.open("a")

    def wrapped(*args, **kw):
        out = inner(*args, **kw)
        ids = kw.get("input_ids", args[0] if args else None)
        mask = kw.get("attention_mask")
        seqs = out.sequences if hasattr(out, "sequences") else out
        for b in range(ids.shape[0]):
            keep = mask[b].bool() if mask is not None else ids[b] != tok.pad_token_id
            new = seqs[b, ids.shape[1] :].tolist()
            while (
                new and new[-1] == tok.pad_token_id and len(new) > 1 and new[-2] == tok.pad_token_id
            ):
                new.pop()
            f.write(json.dumps({"t": time.time(), "prompt_ids": ids[b][keep].tolist(), "gen_ids": new,
                                "batch": int(ids.shape[0]),
                                "gen_kwargs": {k: v for k, v in kw.items()
                                               if isinstance(v, (int, float, bool, str))}}) + "\n")  # fmt: skip
        f.flush()
        return out

    hf.generate = wrapped


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["rollout", "tools", "replay", "score", "prefill"])
    p.add_argument("--inputs")
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--path", default="")
    p.add_argument("--log", default="rollout")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--conc", type=int, default=48)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    provider = a.model.split("/")[0]
    gen = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 220, "max_connections": a.conc}
    if provider == "hf":
        margs = {"model_path": a.path, "enable_thinking": False, "dtype": "auto",
                     "auto_model_class": os.environ.get("E16_HF_AUTO", "AutoModelForImageTextToText")}  # fmt: skip
        model = get_model(a.model, config=GenerateConfig(top_k=0, **gen), **margs)
        hook_hf(model, out / "hf_calls.jsonl")
    else:
        if provider == "vllm":
            os.environ["VLLM_BASE_URL"] = PROXY
        else:
            os.environ["E16_BASE_URL"], os.environ["E16_API_KEY"] = PROXY, "EMPTY"
        extra = {"chat_template_kwargs": {"enable_thinking": False}, "top_k": -1}
        tag = f"inspect|{provider}|{a.mode}|{a.log if a.mode in ('replay', 'score') else ''}"
        model = get_model(
            a.model,
            config=GenerateConfig(extra_body=extra, extra_headers={"X-E16-Tag": tag}, **gen),
        )
    log_dir = str(out / f"logs_{a.mode}" / (a.log if a.mode in ("replay", "score") else ""))
    kw = {
        "model": model,
        "log_dir": log_dir,
        "display": "none",
        "max_samples": a.conc,
        "log_format": "eval",
    }
    if a.mode in ("rollout", "tools"):
        inp = json.loads(Path(a.inputs).read_text())
        logs = eval(build_task(a.mode, inp, a.n), **kw)
    elif a.mode == "prefill":
        # Within-turn check through Inspect: a sample whose input ends with a partial assistant
        # message (the prefixes of experiments/e16_within.py, read from its within.jsonl).
        inp = json.loads(Path(a.inputs).read_text())
        rows = [json.loads(x) for x in (out / "within.jsonl").open()]
        ds = [
            Sample(id=r["i"], input=[ChatMessageSystem(content=inp["system"]), ChatMessageUser(content=r["prompt"]),
                                     ChatMessageAssistant(content=r["prefix_text"])])
            for r in rows if r["ok"]
        ][: a.n]  # fmt: skip
        logs = eval(
            Task(
                dataset=ds, solver=generate(max_tokens=260), scorer=says_live(), name="e16_prefill"
            ),
            **kw,
        )
    else:
        src = max((out / f"logs_{a.log}").glob("*.eval"))
        log = read_eval_log(str(src))
        question = next(m.text for m in reversed(log.samples[0].messages) if m.role == "user")
        if a.mode == "replay":
            ds = []
            for s in log.samples:
                if s.metadata.get("dropped") or s.messages[-1].role != "assistant":
                    continue
                ds.append(Sample(input=list(s.messages[:-1]), id=s.id))
            steps = [use_tools(lookup())] if a.log == "tools" else []
            task = Task(dataset=ds, solver=[*steps, generate(tool_calls="none", **ASK)],
                        scorer=says_live(), name=f"e16_replay_{a.log}")  # fmt: skip
            logs = eval(task, **kw)
        else:
            scored = score(log, reprobe(question), model=model, action="overwrite", display="none")
            from inspect_ai.log import write_eval_log

            Path(log_dir).mkdir(parents=True, exist_ok=True)
            write_eval_log(scored, str(Path(log_dir) / src.name))
            logs = [scored]
    for lg in logs:
        res = lg.results.scores[0].metrics if lg.results and lg.results.scores else {}
        ss = lg.samples or []
        print("log", lg.location, lg.status, {k: v.value for k, v in res.items()}, "samples", len(ss),
              "dropped", sum(bool((s.metadata or {}).get("dropped")) for s in ss), "error", lg.error,
              "stop reasons", sorted({str(s.output.stop_reason) for s in ss if s.output and s.output.choices}),
              "tool calls", sorted({(s.metadata or {}).get("n_tool_calls", -1) for s in ss}),
              "sample errors", [str(s.error)[:200] for s in ss if s.error][:2])  # fmt: skip
    import inspect_ai

    (out / f"inspect_{a.mode}_{a.log if a.mode in ('replay', 'score') else 'run'}.json").write_text(
        json.dumps({"inspect_ai": inspect_ai.__version__, "model": a.model, "mode": a.mode,
                    "generate_config": {k: v for k, v in gen.items()}, "logs": [lg.location for lg in logs],
                    "status": [lg.status for lg in logs]}, indent=1)
    )  # fmt: skip


if __name__ == "__main__":
    main()
