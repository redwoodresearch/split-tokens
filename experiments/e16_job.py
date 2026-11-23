"""E16: send one client job to a running session of validation/modal_deploy.py and wait.

    uv run experiments/e16_job.py <tag> [--label NAME] <script.py> [args ...]   # "{out}", "{model}", "{path}" are filled in remotely
    uv run experiments/e16_job.py <tag> --stop

The current experiments/e16_*.py sources and results/e16_deploy/inputs_*.json travel with the
job (written to /root/e16 in the container before it runs), so client code can be changed without
restarting the model server. Prints the job's exit code and the tail of its log.
"""

import sys
import time
import uuid
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
QUEUE_NAME = "split-tokens_individual_deploy-stacks_kill-2026-11-30_jobs"

tag, argv = sys.argv[1], sys.argv[2:]
label = ""
if argv[:1] == ["--label"]:
    label, argv = argv[1], argv[2:]
q = modal.Queue.from_name(QUEUE_NAME, create_if_missing=True)
if argv == ["--stop"]:
    q.put({"stop": True}, partition=f"{tag}-jobs")
    sys.exit(print("stop sent"))
files = {
    f.name: f.read_text()
    for f in [
        *(ROOT / "experiments").glob("e16_*.py"),
        *(ROOT / "results/e16_deploy").glob("inputs_*.json"),
        ROOT / "splittok/retok.py",
    ]
}
jid = uuid.uuid4().hex[:8]
t0 = time.time()
q.put({"id": jid, "argv": argv, "files": files, "label": label}, partition=f"{tag}-jobs")
while True:
    r = q.get(timeout=3600, partition=f"{tag}-results")
    if r["id"] == jid:
        break
print(f"rc={r['rc']} remote {r['seconds']:.0f}s wall {time.time() - t0:.0f}s\n{r['tail']}")
sys.exit(r["rc"])
