"""E20 deployment study: run one E16 stack runner with another reply-length limit.

    python e20_deploy_wrap.py <cap> e16_driver.py chat --inputs ... (the runner's own arguments)

The E16 runners (experiments/e16_{driver,hf,llama,sglang,inspect,agents}.py) are used unchanged;
their only scheme-dependent constant is the 220-token limit of a reply, which the letter-t
watermark needs raised (e20_lib.MAX_TOKENS). The runner's source is executed with every literal
220 replaced by <cap> (asserted to occur). Runs INSIDE the Modal container, next to the runner.
"""

import re
import sys
from pathlib import Path

cap, script = int(sys.argv[1]), Path(__file__).resolve().parent / sys.argv[2]
src, n = re.subn(r"\b220\b", str(cap), script.read_text())
assert n >= 1, f"no reply limit found in {script.name}"
sys.argv = [str(script), *sys.argv[3:]]
exec(compile(src, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})  # noqa: S102
