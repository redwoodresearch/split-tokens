"""E17: gzip the per-model result files and the harvest caches for committing (the plain files
stay where they are, untracked; readers accept either).   uv run experiments/e17_pack.py"""

import gzip
import shutil

from e17_lib import DATA, RES

n = 0
for d in ("comply", "bpb", "mc", "em", "alt", "sis"):
    for p in sorted((RES / d).glob("*.jsonl")):
        gz = p.with_name(p.name + ".gz")
        if not gz.exists() or gz.stat().st_mtime < p.stat().st_mtime:
            with p.open("rb") as f, gzip.open(gz, "wb") as g:
                shutil.copyfileobj(f, g)
            n += 1
for p in sorted(DATA.glob("e17_raw_*.jsonl")):
    gz = p.with_name(p.name + ".gz")
    if not gz.exists() or gz.stat().st_mtime < p.stat().st_mtime:
        with p.open("rb") as f, gzip.open(gz, "wb") as g:
            shutil.copyfileobj(f, g)
        n += 1
print("packed", n, "files")
