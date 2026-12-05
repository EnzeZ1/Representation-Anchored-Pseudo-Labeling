# Codex task — Summarize Reviewer 1 supervised-only controls into one paper-ready figure (2026-12-05)

## Latest researcher clarification — execute this narrowed deliverable first

**The immediate goal is ONLY the supervision-quantity part of Section 4.3, up to `\\input{tables/density}`.** Keep the user's existing `figures/oversampling.pdf`, its caption, the complete **"Oversampling is not the Answer"** paragraph, and `tables/density` UNCHANGED. Produce one **new** figure from completed Reviewer 1 rebuttal-era **supervised-only** controls, positioned conceptually **after the existing oversampling paragraph and before `\\input{tables/density}`**. Do not edit the manuscript; output a ready-to-paste LaTeX figure snippet and a 2–3 sentence neutral bridge.

The figure should make clear that supervised-only recycling **is not a sufficient explanation for the gains from combining labeled and unlabeled learning**. Do not falsely claim that supervision/recycling has no value: some UTKFace 1/10/20% settings improved in all paired comparisons. Treat the existing oversampling figure as a complementary **matched-exposure supervised-only vs SSR comparison**; your new figure should focus on the **breadth and heterogeneity of supervised-only results**, not replot the same UTKFace 5% bars. Verify provenance/compatibility before any cross-figure claim.

**No other Paper 1 writing or plots now:** do not produce JITTER/POWER spacing tables, density rewrites, cross-method placement figures, or RSNA seed waveforms; those will be handled separately. Do not wait for SimRegMatch. Deliver a readable single AISTATS/ICML-style vector PDF, PNG, underlying verified paired data and concise caption, as requested in the rest of this task. The researcher wants the actual image built on their research server, not another planning-only answer. If an evidence source is inaccessible, say exactly which and produce the defensible subset rather than guessing.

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
