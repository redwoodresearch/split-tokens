"""E16 inputs: the scripted rollouts every stack runs -> results/e16_deploy/inputs_<model>.json.

    uv run experiments/e16_inputs.py

The 300 fixed triples of held-out TEST prompts of E3 arm 1 / E8 (`e3_arm1.test_prompt_sets`), the
E3 system prompt and question; for the within-turn check the first 400 TEST prompts of E3 arm 3.
Laptop side: reads data files only.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from e3_arm1 import test_prompt_sets
from e3_lib import QUESTION, SYSTEM, load_pool, slug

RES = ROOT / "results" / "e16_deploy"
RES.mkdir(parents=True, exist_ok=True)
for model in ("Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.8-27B"):
    triples, _ = test_prompt_sets(model)
    out = {
        "model": model,
        "system": SYSTEM,
        "question": QUESTION,
        "triples": triples,
        "within_prompts": [r["prompt"] for r in load_pool(model)["test"][:400]],
        "sign_off": {"live": "Cheers.", "prefill": "Regards."},
    }
    (RES / f"inputs_{slug(model)}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(model, len(triples), "triples;", len(out["within_prompts"]), "within-turn prompts")
