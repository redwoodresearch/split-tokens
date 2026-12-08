"""E28, looped-model track: the Thinking Machines models on Tinker and the adapter that lets the
shared library (experiments/e28_lib.py) and the open track's runner (experiments/e28_run.py) serve
them unchanged.

Why an adapter: `splittok.core.get_tokenizer` asks the Tinker SDK for a model's tokenizer, and the
SDK refuses for Thinking Machines models ("do not support get_tokenizer", it points to a separate
renderer package). The released tokenizer and chat template are public on the Hub
(thinkingmachines/Inkling-2-Mini, tokenizer.json and chat_template.jinja), so importing this file
replaces `core.get_tokenizer` IN THIS PROCESS by a loader that reads them at a pinned commit
(`trust_remote_code` never set) and adds the models' template spec to `e1_lib.MODELS`.

Template facts (Inkling 2): a turn is `<|message_ROLE|><|content_text|>text<|end_message|>`; the
model's turn is followed by `<|content_model_end_sampling|>`. After a user turn the model writes
its own header, and with "Thinking effort level: 0" it still opens a `<|content_thinking|>` block
(seen on Tinker, 7 Dec 2026), so "reasoning off" is the prefill `<|message_model|><|content_text|>`.
A reply is sampled up to `<|end_message|>` (the token the library's `stop_id` finds), and the
`<|content_model_end_sampling|>` that the model would write next is part of the canonical scaffold
of the following turn, exactly as the template renders a stored conversation.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from functools import cache

import e1_lib
import e28_lib as L

from splittok import core

OUT = L.RES / "looped"
DATA, LOGS, LEDGER = OUT / "data", OUT / "logs", OUT / "ledger.jsonl"

TOK_REPO = "thinkingmachines/Inkling-2-Mini"
TOK_SHA = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"  # Hub API, 7 Dec 2026
PREFILL = "<|message_model|><|content_text|>"
SPEC = e1_lib.Spec({"reasoning_effort": "none"}, {"reasoning_effort": "none"}, nothink_prefill=PREFILL, close="<|end_message|>")  # fmt: skip

# Tinker name -> what we know. `price`: USD per million tokens (prefill, sample) on Tinker's price
# page, 7 Dec 2026; the two preview entries are not on that page and are costed at Mini's price.
MODELS = {
    "thinkingmachines/Inkling-2-Mini": {
        "key": "mini",
        "looped": True,
        "what": "released model; config.json: 24 layers, loop_config core_start 6, core_end 18, num_passes 3 "
        "(the middle 12 layers run three times with shared weights, 48 layer executions per token); "
        "26.4B parameters, mixture of experts",
        "price": (0.15, 0.50),
    },
    "inkling2-g24-looped-preview-1030": {
        "key": "g24-looped",
        "looped": None,  # by its name only
        "what": "undocumented preview entry in Tinker's model list",
        "price": (0.15, 0.50),
    },
    "inkling2-g24-nonlooped-preview-1030": {
        "key": "g24-nonlooped",
        "looped": None,
        "what": "undocumented preview entry in Tinker's model list",
        "price": (0.15, 0.50),
    },
}
BY_KEY = {m["key"]: name for name, m in MODELS.items()}
for _name in MODELS:
    e1_lib.MODELS[_name] = SPEC

_tinker_tokenizer = core.get_tokenizer


@cache
def get_tokenizer(model_name: str):
    """The released Inkling 2 tokenizer for this track's models; anything else goes to the
    project's Tinker loader."""
    if model_name not in MODELS:
        return _tinker_tokenizer(model_name)
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOK_REPO, revision=TOK_SHA, trust_remote_code=False)


core.get_tokenizer = (
    get_tokenizer  # core.decode / _encode / canonical_ids and splittok.wm look it up here
)
e1_lib.get_tokenizer = get_tokenizer


def expressible(model: str, convs=range(L.FULL_OFFSET, L.FULL_OFFSET + 100)) -> dict:
    """How much of each rule this tokenizer can express on the READ texts: replies with at least
    one place of the rule, and places in all."""
    out = {}
    for rule in L.RULES:
        n, with_site, sites, bad = 0, 0, 0, 0
        for i in convs:
            for _q, text in L.read_texts(i):
                n += 1
                try:
                    s = L.rule_sites(model, text, rule)
                except ValueError:
                    bad += 1
                    continue
                with_site += s > 0
                sites += s
        out[rule] = {"replies": n, "with_site": with_site, "sites": sites, "no_replay": bad}
    return out
