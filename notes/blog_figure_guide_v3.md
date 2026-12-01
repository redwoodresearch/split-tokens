# Figure rules, round 3 (owner feedback, 27 Nov 2026)

Applies on top of `notes/blog_figure_guide_v2.md`. Where they conflict, this file wins.

1. **One model per figure.** Default model: Qwen3.6-35B-A3B (it has the most data). Remove the
   second model from every figure where it is a side note: a stray single point, an open-marker twin,
   "filled = Qwen3.6, open = Qwen3.8". Do not replace it with a text annotation.
2. **A second model appears only when "this holds across models" is the point of the figure.** Then
   model is the independent variable: the x-axis (or y categories), with the same measure for each.
   Existing figures of this kind (e.g. the closed-model figure, the untrained-awareness figure) keep
   their models but must be organised so that model is the axis, not a marker code.
3. **One encoding per idea.** Colour alone identifies a series. All series in a figure use the same
   marker shape (circle) unless shape carries a second variable that colour does not. Never give
   each line its own shape "for redundancy". Filled vs open is allowed only for one genuinely
   second variable, and at most once per figure.
4. **Ordered sweeps use `bs.sequence(n)`** (viridis, dark to light), one marker shape, legend title
   naming the swept quantity. Categorical series keep the fixed Okabe-Ito meanings of v2.
5. **Short legends.** Aim for at most 4-5 entries. No entries for single seeds, single cells,
   "earlier adapter", diagnostics. Drop those series from the plot (they stay in the caption's
   Values table). Seed spread, where shown, is the error bar or a band, not extra markers.
6. **No one-off points.** A series with one data point where the others have a line is removed, or
   the experiment is extended so it has the same points as the others (ask the lead first).
7. Fewer series is fine. If a figure makes its point with two lines, draw two lines.
8. Everything removed from a figure is listed under "Cut from the old figure" in the caption file;
   the caption text must describe exactly what is drawn (no mention of removed series).

If a figure cannot be made coherent from the data on hand (uneven sweep, a condition measured on the
other model only), say so to the lead with the smallest experiment that would fix it; cheap
inference-only runs on Tinker (< ~$20) may be run directly, training runs need the lead's go-ahead.

## Round 4 additions (27 Nov 2026)

9. **Chance is never a legend entry.** `bs.chance()` draws a darker dashed line and `bs.save` writes
   "(chance)" at its tick ("50 (chance)" on a y-axis, "50" over "(chance)" on an x-axis). `bs.legend`
   drops any entry whose label contains "chance".
10. Seed spread on line plots is a shaded band (lowest to highest seed), not offset error bars.
11. A summary of a few single numbers is a bar chart from zero, with reference values as bars too.
12. In the schematic a space inside a token is a grey open box (the shape of U+2423) drawn one
    full character cell wide; unchanged tokens are white boxes, no row glosses on the figure.
13. **The trained signal is a "token watermark"** (1 Dec 2026): "token watermark" at first use in each
    section or caption, "watermark" after. The old words "mark" and "canary" must not appear in
    reader-facing text (figure labels, captions, the write-up). Identifiers, file names and figure
    stems (`bs.MARK`, `fig09_mark`, `e3_canary/...`) keep their names.
