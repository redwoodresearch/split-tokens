# Stage-1 snapshot (1 Dec 2026, before the elicitation stage)

Frozen copy of the four-watermark results as they stood before stage 2 (replay-awareness
elicitation on the model's own writing, notes/e20_elicit.md) was added.

- Git tag `e20-stage1` marks the commit; everything under results/e20_watermarks/, the figure
  scripts and the write-up source are recoverable from it.
- `figures/blog_stage1/`: every blog figure (png/svg/pdf) and caption file at that point.
- `archive/stage1/WRITEUP_stage1.md`: the built write-up.
- `archive/stage1/checkpoints_stage1.json`: the checkpoint registry. Stage-1 adapters keep their own
  labels (`e20_{scheme}_n{size}_s{seed}`, `e19_*`, `e3_arm1w_space_*`) and Tinker paths; stage-2
  adapters are NEW checkpoints with labels `e20s2_*` and never replace them.
- Stage-2 results go to separate files (`scaling/stats_s2.json`, `scaling/s2_quick.json`,
  `limits/stats_s2.json`); the stage-1 files `stats.json`, `diagnostic.json`, `limits/stats.json`,
  `deploy/stats.json`, `bpb/stats.json`, `comply.json` are not modified by stage 2.
- The blog draft of that moment is `BLOG_stage1.md` in the repo root (not in git, like BLOG.md).
