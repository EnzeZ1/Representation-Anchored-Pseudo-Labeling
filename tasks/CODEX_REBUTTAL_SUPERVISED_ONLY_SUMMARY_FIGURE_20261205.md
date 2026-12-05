# Codex task — Summarize Reviewer 1 supervised-only controls into one paper-ready figure (2026-12-05)

## CURRENT top-priority researcher revision — Figure 8 is far too small in the manuscript

The researcher supplied a screenshot of the actual rendered three-panel Figure 8. **Plots, axes, labels, line markers, and SD labels are illegibly tiny. Fix the layout and optical scale, not only export DPI.** The rest of the experimental protocol/data stays unchanged.

**Required immediate actions:**
1. Identify the actual generated three-panel asset and the exact LaTeX environment/include width in the researcher's current build if available. The screenshot shows a figure dramatically shrunk relative to its caption. If included in a **single-column** `figure` with `width=0.9\\linewidth` or `\\columnwidth`, provide a corrected **two-column-spanning** `figure*` snippet with `\\includegraphics[width=\\textwidth]{figures/supervision_quantity_three_panel.pdf}`. A `figure*` environment and `\\textwidth` are crucial; changing DPI alone cannot fix small vector text. Do not silently modify the manuscript.
2. Redesign the compound figure for **final physical print size**, with notably larger fonts, axis tick labels, series markers, SD percentage labels, and original oversampling labels. Avoid oversized whitespace around panels. Keep legibility after placement at the intended `\\textwidth` in a two-column AISTATS paper. For example, use oversampling panel (a) on a spacious upper row and line panels (b,c) below if three small side-by-side panels remain unreadable; prioritize a readable paper figure over a strict one-row layout. The original oversampling visual **must remain substantively unchanged**: preserve numbers, plot/legend, original control semantics. Where feasible use its source vector art; enlarge *the original visual as a whole*, do not crop labels or invent new data.
3. Keep panel (b) across datasets 5% and panel (c) UTKFace ratio curves with **BLUE dashed square-marked R50 and RED dashed circle-marked DINO**, mean of paired relative MAE change on vertical axis, text `±SD%` colored to match, horizontal zero line. No bars/hatching.
4. Export a high-resolution **300 dpi PNG preview** (350/400 dpi acceptable), plus **vector PDF** (the preferred LaTeX image). Make PDF/vector fonts embedded as appropriate. If any subpanel source is raster-only, render it at high enough resolution for the final printed size; do not claim a fully vector PDF in that case.
5. Verify by rendering a **real or representative two-column paper page at intended final width** and inspecting whether 8-pt or greater lettering remains legible, the three panels' markers are visible, annotation labels do not collide, and the image actually spans both columns. Provide an actual-size preview PNG, final PDF/PNG, and a concise `figure_snippet.tex` with a single caption. Include the exact source path and size/dimensions. The user should not have to guess whether their existing `\\begin{figure}` or `\\includegraphics[width=0.9\\linewidth]` is the reason for shrinkage.
6. No source data editing, training, new evaluation, GPU rescheduling or changing existing oversampling files; create a fresh output version (e.g. `supervision_quantity_three_panel_large.pdf`) so old figures stay available.

**Visual reference:** screenshot provided by researcher shows 3 small plots horizontally within a narrow width, caption starts “Figure 8: Supervision quantity control.” The goal is to make the charts readable at paper scale, not just sharper on zoom.


## NEWEST researcher request — combine existing oversampling panel + two line panels (supersedes standalone-figure layout)

**Final requested deliverable:** A single integrated **THREE-PANEL** paper figure that includes the researcher's original `\includegraphics[width=0.9\linewidth]{figures/oversampling.pdf}` visualization plus the TWO verified supervised-only line panels already produced. Prepare one combined vector PDF and a high-resolution PNG, e.g. `supervision_quantity_three_panel.pdf/.png`, and a ready-to-paste `figure*` LaTeX snippet with one integrated caption. Do NOT edit the manuscript, existing `figures/oversampling.pdf`, or original scientific results. Keep existing standalone two-panel figure/source available too; new composite should be separately named.

**FIRST locate the original oversampling PNG and verify it is the same Figure 7 as the manuscript's `figures/oversampling.pdf`.** Search the actual research-server paper/worktree directories, including the already-reported candidate `figures/oversampling_control_utkface_5pct.png` (and its corresponding `.pdf`), and any `figures/oversampling.png`. Use the real source, compare figure visually, inspect file hashes/metadata, and report exact absolute path. Do NOT guess from filename alone. If the PNG is missing but the matching original vector PDF exists, export a faithful high-resolution PNG preview *from that PDF* in the isolated output directory; preserve the source PDF. Prefer **the original vector PDF** when constructing the final combined PDF to retain vector quality. If neither is located, use an explicitly labeled empty placeholder **only for the missing panel** and report the unresolved source; never fabricate/reconstruct its data or silently substitute a different oversampling plot.

The combined figure should contain:
- **(a) Original matched-exposure oversampling control, unchanged in content.** Preserve its four settings, labels, legends, numbers, proportions and original style. Crop only excess whitespace if needed. This panel compares supervised-only and SSR+Interaction in its own native test MAE units, not percentage relative change.
- **(b) Four datasets at 5%:** mean paired per-seed relative MAE change (%), BLUE dashed line/squares for ResNet-50 and RED dashed line/circles for DINOv2-S/14, zero horizontal reference, colored `±SD%` annotations (n=3).
- **(c) UTKFace at 1/10/20%:** SAME metric/color/line/SD conventions as (b). Reuse verified paired data/CSV; no test reruns.
- **No bars, no hatching.** This latest request supersedes earlier 2-panel-only and all bar/hatch designs. Do not connect the original oversampling results into the percentage-change lines, pool distinct protocol families, or imply identical controls across panels.

**Layout:** One cohesive `figure*` suitable for a 2-column AISTATS/ICML paper. A three-column row is acceptable ONLY if all native oversampling labels, points, SD annotations and caption text remain readable at `\textwidth`. Otherwise prefer panel (a) above and (b)/(c) side-by-side below, or another compact legible 3-panel arrangement. Visually inspect both raster and PDF render after scaling to paper width, align panel labels (a)/(b)/(c), tidy borders and legend duplication. Preserve the original oversampling chart's values and visual meaning; don't claim its axes use the same quantity as (b)/(c).

**Caption idea (adapt after verifying original figure):** "Supervision quantity controls. (a) Matched-exposure supervised-only and labeled–unlabeled interaction on UTKFace 5%. (b) Paired relative MAE changes from supervised-only recycling across four datasets at 5% labels. (c) Corresponding changes across UTKFace labeling ratios. Negative changes indicate improvement in (b,c); colored annotations show population SD over three seeds. Panels come from distinct control campaigns and are not pooled."

Deliver files in a fresh/isolated report directory, with figure-generation code, original PNG/PDF absolute location and SHA256, verified input CSV source, caption and exact `\includegraphics[width=\textwidth]{figures/supervision_quantity_three_panel.pdf}` snippet. Report completed outputs and any blockers in English. No training, inference, rescheduling, old-asset overwrite or manuscript edits.


## Latest final visual direction — use LINE PLOTS, no bars (supersedes all prior bar/hatch directions)

The researcher has rejected the overlapping vertical bar charts entirely. **Redraw the existing verified two-panel supervised-only rebuttal summary as a clean LINE/PLOT-with-markers figure.** This latest direction supersedes all earlier instructions about stacked/overlapping bars, hatched fills, slashes, thick hatches, and bar outlines.

- Both panels remain side by side in a landscape `figure*`-suitable PDF/PNG. Horizontal axis: four datasets at 5% in (a); UTKFace label ratio 1%, 10%, 20% in (b). Vertical axis in BOTH: mean of *paired per-seed* relative test-MAE change (%) with a horizontal dashed y=0 reference; negative=improvement. Same y units and limits for both panels.
- **ResNet-50 = BLUE dashed line with square point markers; DINOv2-S/14 = RED dashed line with circular point markers.** No bar patches, no shaded/bar confidence ranges. Lines connect only to guide the reader across the discrete conditions; panel (a)'s categorical dataset order is not a meaningful continuous variable or trend.
- Put population SD from the three paired percentage changes as compact **blue `±x.x%` and red `±y.y%` text labels close to each respective point**, positioned to avoid collisions, not as error bars. Show the actual paired-effect mean in the point coordinates (not mean MAE percentages). Preserve all values and source records unchanged.
- Use a light paper-friendly background, slim gray gridlines, good typographic hierarchy, accessible blue/red contrast, clean legend. Main-text figure at full width readable in AISTATS two-column layout. Consider point/label overlap at IMDB-WIKI and at the 1%/10% ratios; inspect generated raster and vector renders manually.
- Panel (a) may say '6/8 setting means worsen'; panel (b) may say '18/18 seed pairs improve'. Do not claim supervised-only training never helps or make statistically significant claims from n=3.
- Export refreshed `supervised_only_rebuttal_summary.pdf`, `.png`, source plotting script, caption and ready-to-paste LaTeX. Keep verified data, original experiments, oversampling.pdf, manuscript and all queue/processes unchanged. Reproduce figure from saved audit snapshot; NO training or inference.

The user previewed a line-plot prototype on 2026-12-05; the specification above represents their latest preference. **Do not produce another bar chart.**


## Final style tweak — approved by researcher (supersedes conflicting earlier styling)

**Keep the most recent two-panel VERTICAL bar chart design.** Both models use the **same hatch/slash direction**, not opposite directions, to prevent crossed diagonal lines in the overlapped regions. For example, apply `hatch='//'` to BOTH ResNet-50 and DINOv2-S/14 (never `'///'` versus `'\\\\'`). Increase the hatch line weight slightly, e.g. `matplotlib.rcParams['hatch.linewidth'] = 1.4` or 1.5, and use moderately spaced, visible hatches rather than densely packed stripes. This is the researcher's latest explicit correction.

Preserve all other latest requirements:
- ResNet-50 BLUE and DINOv2-S/14 RED, with pale transparent/white interiors and **equal bar width and fully shared X center** per category.
- Thin dashed bar OUTLINES if needed; no solid-filled bars; same hatch orientation for both.
- Each backbone's SD is written as **colored text (blue ±x% / red ±y%) immediately above the bar group** with no SD/error bars drawn on the columns. Keep endpoint markers only if they improve clarity.
- Two panels: four datasets at 5% and UTKFace 1/10/20%. Y axis is mean **paired relative MAE change (%)**, negative improves; n=3, population SD from saved paired percentages, no data changes.
- Export a verified, publication-ready vector `supervised_only_rebuttal_summary.pdf` and PNG, update plotting script, caption and preview, all in the same isolated new-result directory. Inspect actual overlaps and legends: **no visually crossed slashes**.
- No training, no inference, no queue changes and no original manuscript/oversampling figure edits.


## Latest researcher clarification — execute this narrowed deliverable first

**The immediate goal is ONLY the supervision-quantity part of Section 4.3, up to `\\input{tables/density}`.** Keep the user's existing `figures/oversampling.pdf`, its caption, the complete **"Oversampling is not the Answer"** paragraph, and `tables/density` UNCHANGED. Produce one **new** figure from completed Reviewer 1 rebuttal-era **supervised-only** controls, positioned conceptually **after the existing oversampling paragraph and before `\\input{tables/density}`**. Do not edit the manuscript; output a ready-to-paste LaTeX figure snippet and a 2–3 sentence neutral bridge.

The figure should make clear that supervised-only recycling **is not a sufficient explanation for the gains from combining labeled and unlabeled learning**. Do not falsely claim that supervision/recycling has no value: some UTKFace 1/10/20% settings improved in all paired comparisons. Treat the existing oversampling figure as a complementary **matched-exposure supervised-only vs SSR comparison**; your new figure should focus on the **breadth and heterogeneity of supervised-only results**, not replot the same UTKFace 5% bars. Verify provenance/compatibility before any cross-figure claim.

**No other Paper 1 writing or plots now:** do not produce JITTER/POWER spacing tables, density rewrites, cross-method placement figures, or RSNA seed waveforms; those will be handled separately. Do not wait for SimRegMatch. Deliver a readable single AISTATS/ICML-style vector PDF, PNG, underlying verified paired data and concise caption, as requested in the rest of this task. The researcher wants the actual image built on their research server, not another planning-only answer. If an evidence source is inaccessible, say exactly which and produce the defensible subset rather than guessing.

## Latest visual specification — FINAL override (researcher revision)

The researcher has **replaced** the prior dark-solid-R50 / pale-hatched-DINO / category-colored styling. This new visual specification takes precedence over ALL earlier conflicting figure-style instructions in this task. Retain the original verified scientific data and two-panel statistical meaning, but **redraw the figure** as follows:

1. **Vertical bar chart**, not horizontal bars. Panel (a) categories: UTKFace, IMDB-WIKI, RSNA, CheXchoNet (5%); panel (b): UTKFace 1%, 10%, 20%. Both panels share the same Y metric, mean of per-seed paired relative MAE changes (%), negative = improvement, with horizontal zero baseline.
2. **Color by backbone only** across BOTH panels: **ResNet-50 BLUE** and **DINOv2-S/14 RED/ORANGE**. Do not assign category-specific colors.
3. **Both backbone bars use dashed outlines and light diagonal hatching (no solid opaque blocks).** At each category, the R50 and DINO bar rectangles have **exactly equal widths** and are **co-centered on the same X position** (fully overlaid, not side-by-side); translucent/transparent fills must make both outlines and endpoints visible. Use distinct hatch directions if useful. Draw a blue R50 endpoint square and red DINO endpoint circle for close values.
4. **NO graphical standard deviation/error-bar whiskers/caps.** Instead, place readable color-matched **SD text** above each category bar group: one BLUE `±x.x%` (R50 paired-percentage SD), one RED `±y.y%` (DINO paired-percentage SD). Values come from the original validated n=3 paired relative MAE changes, **population SD (ddof=0)**, not SD of raw MAEs or percent change of aggregate mean. The labels should be high enough not to overlap endpoints and must not be mistaken for the bar means.
5. Keep the plot sparse, clean, publication-ready (AISTATS two-column full-width, vector PDF + hi-res PNG), with neutral grid and legible legends. Do not add decorative error bars or colored bars of varying thickness.
6. If desired, use the latest researcher-approved *layout reference* (not a substitute for the source dataset): paired blue/red vertical overlaid hatched bars, two side-by-side panels, SD annotations above each category. Verify all values against the existing CSV and inspect PDF/PNG renders.

Regenerate `supervised_only_rebuttal_summary.pdf`, `supervised_only_rebuttal_summary.png`, `figure_source.py`, figure snippet and caption in a new safe revision directory or via confirmed overwrite of only the NEW derived report outputs. Preserve every original source/experimental artifact and old oversampling figure unchanged. No GPU training, inference, or manuscript edits. English outputs only.


## Final researcher-approved figure redesign — supersedes earlier figure-layout guidance

**The researcher reviewed figure previews and explicitly approved a VERTICAL BAR CHART, not a horizontal bar chart.** Implement this specific design and replace the *newly generated supervised-only summary figure* in the isolated report directory; **never overwrite historical study artifacts, the original `oversampling.pdf`, or the manuscript**. Keep all verified data, raw CSV, source provenance, and pair-level statistics.

**Geometry and semantics**
- Two panels **side by side** on a landscape, full-text-width canvas (~11.5 × 4.5 in as a preview, then tune for a two-column paper). **Bars extend vertically along the Y axis** from a shared horizontal zero baseline. Dataset names / UTKFace label ratios are discrete X categories.
- **Panel (a):** X = UTKFace, IMDB-WIKI, RSNA, CheXchoNet, each at 5% labeled. **Panel (b):** X = UTKFace label ratios 1%, 10%, 20%.
- BOTH panels use the same Y metric, **paired per-seed relative test-MAE change (%)**, calculated as `100 * (MAE_recycled - MAE_one_pass)/MAE_one_pass` before averaging across each 3 paired seeds. Negative = improvement. Use common shared Y-axis with zero dashed horizontal line. The same categories must retain matching values from verified CSV. Do not plot absolute MAEs, fitted curves, or smoothed trajectories.
- **One overlapping bar position for each X category**, not two side-by-side bars. ResNet-50 and DINOv2-S/14 bars have **identical X-center AND identical bar width** (e.g. width=0.57). Draw **ResNet-50 as dark, opaque solid fill**, and **DINOv2-S/14 as same-hue pale translucent fill with visible diagonal hatch**, using solid/dashed-style border as needed for separation. Make sure neither backbone disappears: transparent overlay/hatching plus endpoint symbols (solid circle = R50, white-centered diamond = DINO) even where bar lengths nearly coincide. Both endpoints must be visually identifiable. Do not make one backbone bar narrower or offset on X; this was explicitly rejected.
- **Color encodes CATEGORY, NOT backbone.** A subtle distinct hue for each dataset in (a); in (b), subtle distinct hues for the three ratios. Suggested muted palette: UTKFace blue `#6089AB`, IMDB-WIKI terracotta `#CE916E`, RSNA lavender `#9B84B0`, CheXchoNet teal `#76A29A`; right panel similarly blue, lavender, teal. Same category hue shared by both backbone overlays.
- Minimal separate legend: **R50 = solid**, **DINO = pale hatched**; optional endpoint marker definitions in caption. Subtitles can note factual findings: panel (a) **6/8 dataset-backbone means worsen**, panel (b) **18/18 paired-seed contrasts improve**.
- Figure should be aesthetically consistent with a research-paper vector plot, typographically legible when scaled to `figure*` at `\textwidth`, colorblind/grayscale distinguishable via pattern, no overlapping texts. Keep differences near zero visible.
- Since the verified data have n=3, preserve uncertainty information honestly: preferably add slim, clearly visible per-seed markers or paired-percentage SD indicators without making the overlay unreadable. If that cannot be achieved, put n=3 and source of aggregate in caption and provide uncertainty in appendix data; do not depict fabricated error bars. A clean layout takes priority over gratuitous decoration.
- Output exact same product names `supervised_only_rebuttal_summary.pdf` (vector) and `.png` (high-DPI), reproducible `figure_source.py`, concise `caption.txt` / `figure_snippet.tex`. Check visual PDF + PNG with rendering, overlap endpoints, axis annotations, clipping, and provenance. Keep the existing two panels and dataset/ratio coverage.

**Important:** Earlier tasks mentioned horizontal bars or dot plots; those are **superseded**. The approved design is VERTICAL grouped categories with two backbones *fully overlaid* at each X category and equal bar widths. Do not reinterpret "rotate" as merely rotating the landscape page while keeping bars horizontal.

This is a *figure redesign only*; do not repeat training, inference, rescheduling, unrelated Paper 1 analysis, or modify existing manuscript files.

## User request

The researcher will **keep the existing Section 4.3 oversampling PDF and its current paragraph exactly as written**. They want **one additional concise, publication-quality figure** summarizing the earlier AISTATS Reviewer 1 rebuttal experiments on **supervised-only training vs recycled labeled exposure** to show that supervised-only exposure **does not adequately explain all SSR improvements**. Then Section 4.3 transitions into the larger focus: supervision allocation, existing `\input{tables/density}`, and **only one main-text high-resolution dynamics image `figures/rsna_seed1.pdf`**. RSNA seed0 and seed2 plots and verbose results will be moved to Appendix by the researcher. Do **not** regenerate or overwrite their already-acquired `rsna_seed0.pdf`, `rsna_seed1.pdf`, `rsna_seed2.pdf`.

**This task is only to prepare/verify the additional Reviewer 1 summary figure and its supporting data/caption.** No new training, no tests/inference, no running-job/queue changes, no modification of the original manuscript. Produce English artifacts only, including GitHub notes, commit messages, captions, and reports.

## Rebuttal experiment evidence to locate and verify (do not trust summary values without sources)

1. Original 5% supervised-only control across **UTKFace, IMDB-WIKI, RSNA, CheXchoNet × ResNet-50/DINOv2-S**, reportedly **48 runs**; compare one-pass labeled-only vs recycled labeled-only over paired seeds. Historical summary suggests supervised-only recycling improves UTKFace (R50 6.966→6.244, DINO 6.638→5.747), while **6/8 dataset/backbone means worsen**. Check run count, paired seed IDs, completed metrics, matching train splits and optimizer steps: some one-pass and recycled protocols intentionally have different update counts, so characterize them honestly.
2. Additional **UTKFace 1%, 10%, 20% × R50/DINO × seeds 0/1/2**, reportedly **36 runs / 18 paired contrasts**, with recycling improving all 18 contrasts (historical mean R50: 1% 9.580→8.552; 10% 6.104→5.569; 20% 5.519→5.285; DINO: 1% 8.810→7.904; 10% 5.822→5.320; 20% 5.301→5.019). Verify exact mean/SD, label split, 30 epochs, update schedule and original source. These results contradict a blanket claim that "supervised-only recycling has no benefit"; do not cherry-pick or conceal them.
3. The **existing Figure 7 oversampling control** on UTKFace 5% reported supervised-only 7.041→6.427 R50 and 6.716→5.957 DINO; adding the same dense unlabeled objective yields 5.593/5.352 under matched exposure/optimizer steps. Its source/protocol may differ from the later 48-run control: show both if needed, but do not pool or present them as one compatible experiment. Existing old figure must remain untouched.
4. Original Plain+Interaction SSR values on four datasets × two backbones can be considered as an additional comparator **only if** label exposure, total main optimizer steps, target unit, split, checkpoint selection, and backbone training config actually align with the recycled-only arm. Avoid making a matched-exposure claim that has not been verified.
5. Where available, identify Reviewer 1's original critique that supervised recycling merely remedies under-exposure in the baseline loop; specify which controls directly address it, and which control the presence of the unlabeled objective instead.

## Desired figure: one concise supplemental main-text visual, no misleading comparisons

Produce **one publication-grade PDF + PNG** called `supervised_only_rebuttal_summary.pdf` and `.png` in a new isolated staging directory, with source/plot code and a `README.md`.

Preferred structure (adapt if verified data warrant a clearer visualization):
- **Panel A: original four-dataset × two-backbone paired supervised-only recycling effects.** Use a horizontal dot/interval or slope visualization of signed *percentage MAE change* from one-pass to recycled labeled-only; zero line; show n and error-bar definition from paired seeds (SD or CI with transparent sample size). Be visually clear that some datasets improve and others worsen; label outcomes neutrally.
- **Panel B: expanded UTKFace 1%/10%/20% paired controls** displaying the **six backbone×ratio means** for one-pass vs recycled supervised-only with small paired seed spread/uncertainty. This panel is to show the real conditional benefit of supervised-only recycling, not claim it never works.
- Optionally a narrow annotation referring back to the *separate unchanged* existing UTKFace 5% oversampling figure: equal-exposure supervised-only vs Plain+Interaction. If two-panel figure becomes too crowded, prioritize Panel A and a concise supporting Panel B in Appendix; do not mislabel an unmatched cross-method comparison as controlled.

**Interpretation target:** "Increasing labeled exposure can help, but supervised-only recycling is neither uniformly beneficial nor sufficient to explain the gains from labeled–unlabeled interaction." Do not use the unqualified statement "supervision itself is not useful." If verified sources don't support this exact interpretation, report the nuanced results instead.

Aesthetics: AISTATS/ICML-style clean vector PDF, crisp black-and-white-safe categorical markers, legible in two-column paper at `width=\linewidth` or `figure*`; explicit metric and ratio units, 0 line, no numerical truncation, no decorative elements. No copied or fabricated seed values.

## Required deliverables

- `supervised_only_rebuttal_summary.pdf` + `.png`, saved reproducibly, with a short English caption (2–3 sentences) and exact suggested LaTeX `figure` block.
- `supervised_only_controls_verified.csv`: per-seed test MAE, original versus recycled, signed percentage changes, matched run path / config hash, sample size, relevant dataset/backbone/ratio, validity flag.
- `control_protocol_matrix.md`: exact one-pass vs recycled step counts, labeled exposure, lambda/unlabeled branch, plus which sets can validly be compared to Plain+Interaction. Clearly separate original 5% four-dataset controls from the extra UTK 1/10/20 campaign.
- `figure_source.py` and `README.md`: evidence paths, plotting commands, limitations, and whether a panel is pending due to unverifiable data.
- Single paragraph of **<=90 words** for the Section 4.3 transition after the unchanged oversampling paragraph, describing the Reviewer 1 controls with no unsupported causal claims.

## Boundaries

- Do not change original Section 4.3 quantity text, `figures/oversampling.pdf`, or `tables/density`.
- Do not alter or claim to edit any `rsna_seed*.pdf` outputs.
- Do not include new JITTER/POWER performance tables in this task or write a separate "Beyond Even Spacing" section.
- Do not block on SimRegMatch; it is a pending separate native-coefficient experiment.
- Don't add unverified statistics or argue that a null effect is established from n=3.
- Existing GPU queue priority and approved training tasks remain unchanged.
- Report exact file paths on the server once outputs actually exist; do not claim that committing this task means the figure was generated.
