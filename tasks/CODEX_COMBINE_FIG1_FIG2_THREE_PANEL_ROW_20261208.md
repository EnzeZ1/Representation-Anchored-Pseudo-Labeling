# Codex task — Find original Figure 1/2 sources and redraw as ONE horizontal 3-panel figure

## Researcher request (2026-12-08)

Locate the **two existing manuscript plots** shown in the attached paper screenshot:
- Original **Figure 1**: "Uncertainty–error alignment on UTKFace 5% with ResNet-50", Spearman rho over epochs 1, 5, 10, 20, 30, three methods **HPL, UCVME, SimRegMatch**, each **Original** and **+Interaction**.
- Original **Figure 2**: "Pseudo-target quality and stability on UTKFace 5% with ResNet-50", originally a **2 columns × 2 rows** plot: columns **Temporal Ensembling (TE)** and **Mean Teacher (MT)**, rows **pseudo-target error E_t** and **pseudo-target drift S_t**, each with **Original** and **+Interaction**.

**Create ONE composite illustration, exactly 1 ROW × 3 PANELS, in this order:**
1. **(a) Uncertainty–error alignment:** retain original Figure 1 chart/data (HPL, UCVME, SimRegMatch, Original/+Interaction).
2. **(b) Pseudo-target error:** merge the TWO TOP panels of old Figure 2 onto **a single shared axis**, overlay **TE and MT** (both Original and +Interaction) to make **four curves**; y-axis pseudo-target error in **years**.
3. **(c) Pseudo-target drift:** merge the TWO BOTTOM panels of old Figure 2 onto **a single shared axis**, overlay **TE and MT** (both Original and +Interaction) to make **four curves**; y-axis pseudo-target drift in **years**.

**This is a side-by-side visual consolidation of Figure 1 plus two merged metrics from Figure 2.** Do not interpret "merge" as averaging TE and MT, averaging error with drift, or stacking the old four panels into one image.

## Source discovery and verification (mandatory)

1. Audit source tree and archived paper figure scripts on the server, not just the GitHub working tree. Identify the actual original **plotting code, underlying measured CSV/NPZ/JSON**, existing vector PDFs, and the LaTeX source references for both Figure 1 and Figure 2. Search by captions, filenames, `Spearman`, `Pseudo-target quality`, `target drift`, `uncertainty_error`, etc. Report real discovered paths, commands, and dataset provenance.
2. **Replot from original numeric data whenever available**; do **not** digitize the pasted screenshot, manually sketch curves, use synthetic intermediate values, or interpolate beyond saved observations. Do not accidentally conflate main Figure 1 correlations with Appendix Table 9 "original-only" correlations. For TE/MT, verify all four target-error/drift time series and their seed SD or bands from existing source; see Appendix B.2 and Table 10 for definitions and cross-check values, not for inventing missing per-epoch records.
3. Preserve existing metrics exactly, no new training or inference. TE and MT may use different fixed cohorts/observation availability for drift; preserve each method's existing diagnostic definition (including the MT observed-in-both-epochs mask) and units; **overlay** only, never pool samples across methods. Epoch 1 has no drift target, so do not plot an invented value.
4. If numeric data/source are missing, report the exact missing file/series and stop rather than reconstructing from the screenshot. Reuse original vector artwork for panel (a) if its numeric source is genuinely inaccessible but existing vector PDF is verified; original Figure 2's upper/lower pairs still need **genuine four-series data** to overlay, not raster cut-and-paste.

## Visual and layout requirements

- Exactly **one row of three plots (1×3)**, suitable for an AISTATS two-column full-width `figure*` using `\includegraphics[width=\textwidth]{...}`; vector PDF primary, crisp PNG >=300dpi secondary.
- Equal/visually balanced panel widths with adequate space, large enough text at final two-column print size, aligned plotting areas, compatible typography, restrained gridlines and concise labels.
- Panel headings can be short: **(a) Uncertainty–error alignment**, **(b) Pseudo-target error**, **(c) Pseudo-target drift**; explicit units on the y-axes (`Spearman rho`, `years`, `years`), shared Epoch x-axis labeling where readable.
- Preserve original Figure 1 colors for HPL, UCVME, SRM. For (b)/(c), use **the same color per method** (e.g. TE blue, MT orange), and **consistent line style**: Original solid, +Interaction dashed. Provide a compact unambiguous legend such that all methods and both conditions are identifiable without crowding. Avoid encoding TE-vs-MT with only linetype.
- Preserve any justified existing seed uncertainty bands and state how they are calculated; if missing raw SD, do not manufacture bands. Do not clip actual observations or SD bounds. Ensure both TE and MT fit the shared y-range in each merged metric.
- Figure 2 used different columns with differing scales; **merge correctly into common target-error axis and common drift axis** rather than retaining incompatible scales.
- Keep a reproducible, isolated plot script and export to new descriptive filenames (e.g. `figures/interaction_diagnostics_three_panel.pdf` and PNG) without overwriting old PDFs. Use existing repository location convention if distinct.

## Manuscript integration

- Locate live manuscript TeX source and current figure refs/captions. **If source is unambiguous**, replace original separate Figure 1/Figure 2 float blocks with one full-width `figure*` and a precise caption describing all panels, and update references to distinguish panels (a), (b), (c). Avoid duplicate labels, broken refs or unnecessary new LaTeX dependencies; provide a straightforward `Figure~\ref{fig:interaction_diagnostics}(a)` style when appropriate. Preserve all prose discussing both metrics and their individual definitions; edit wording only as needed to keep references correct.
- **If the actual manuscript TeX version is uncertain**, do not edit an old draft. Return a ready-to-paste `figure*` LaTeX snippet and the exact file paths instead.
- Build / inspect rendered PDF if possible, verifying that three plots fit in one row and readable (not a one-column shrunk panel). Preserve original figures as archival outputs.

## Completion report

Return in English: verified original source/data paths, exact script and reproduction command, new PDF/PNG paths, manuscript patch path or copyable LaTeX snippet, an image/render check, and a list of any remaining blockers. **Do not say complete unless plots were actually generated and inspected.** No new experiments, queue changes, GPU reservations, validation/test inferencing or claims beyond measured data. Only touch plotting outputs and (when clearly identified) the corresponding manuscript references. English only in GitHub tasks/commits/reports.
