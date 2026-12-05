# Codex task — Prepare Paper 1 rebuttal-era results and supervision-spacing section (2026-12-05)

## Researcher decision and scope

Prepare **paper-ready tables, brief methodological notes, and a verified evidence index** from existing AISTATS rebuttal-era experiments plus the completed new gap-shape pilot. **Prioritize the supervision-spacing / allocation-patterns subsection now.** Do **not** wait for SimRegMatch to finish before preparing the rest; leave a clearly marked pending slot for the corrected SRM results and do not invent them.

The researcher already obtained the RSNA high-resolution figures **`rsna_seed0.pdf`, `rsna_seed1.pdf`, `rsna_seed2.pdf`**. Do not regenerate, overwrite, or ask for them. If present on server, identify authoritative paths and hashes and give draft captions/reference context only. Do not represent them as original pilot trajectories.

All GitHub artifacts, task updates, comments, filenames, commit messages, LaTeX prose, and reports must be **in English**.

**Preparation task only:** No new 30-epoch training, no inference/test reruns, no GPU reservation/queue modification, no launch/kill/restart of anything, no source or existing paper modification. Read and validate saved completed artifacts; compute descriptive statistics from saved metrics. Use an isolated staging directory (e.g. `paper1_staging/allocation_tables_20261205/` on the working server) and report paths. A separate already-approved scheduling task controls queued training.

## Authoritative datasets and campaigns to find and verify

### A. Rebuttal question 2: Matched placement controls
- RSNA 5% fixed-update-budget FRONT / EVEN / BACK under **Plain** and **UCVME**; use the original six-seed Plain comparison when a complete compatible 6-seed family is verified, with three-seed UCVME as a separately labeled dataset (do not silently truncate or mix protocols).
- RSNA Plain native `U=1348, M=71` per epoch, UCVME native `U=673, M=70` per epoch (verify actual as-run source, seed, anchor choices, optimizer count, labeled exposure, pseudo-label objective).
- Reuse the verified **3-seed four-arm Plain/UCVME** supporting comparison if useful for a small side-by-side table; do not combine six-seed Plain FRONT/EVEN/BACK with 3-seed DENSE without disclosing n/protocol.
- For the sparse matched FRONT/EVEN/BACK controls, verify one labeled pass/epoch and anchor-ordinal label pairing where applicable. For mass-matched DENSE, nominal coefficient budget is the same **within each method**, but actual labeled input exposure differs.
- The corrected native-coefficient SimRegMatch comparison (**RSNA R50 FRONT/EVEN/BACK/DENSE × seeds 0–2**, `U=673,M=35`) is **PENDING**. It uses dense native labeled calibration forwards even without direct-supervised loss; never imply the same mechanism as Plain. Previous extra-forward SRM runs are incompatible and must not be reused.

### B. Rebuttal question 1: Tuned DENSE vs EVEN
- Collect previously completed supervised-coefficient alpha sweep(s) and validation-selected dense baselines, focusing on UTKFace + RSNA 5%, R50 and DINOv2-S. Include tested alpha candidates, validation selection protocol, selected alpha, test MAE mean +/- SD, n, paired contrasts and provenance paths.
- Historical candidate grid (verify, don't use as proof): UTKFace `alpha ~ 0.0515, 0.25, 1.0`; RSNA `alpha ~ 0.0527, 0.25, 1.0`. Prior validated selected settings reportedly UTKFace R50 & DINO alpha=1.0; RSNA R50 alpha=1.0 and DINO alpha=0.25. Verify from original validation logs and selected configs.
- **Critical protocol distinction:** UTKFace tuning + separate held-out evaluation seeds 3–5 have been reported previously; RSNA Phase A used seeds0–2 for tuning and test, with NO completed independent Phase B heldout. State this precisely; never label RSNA as independent heldout.
- Keep `EVEN`, `DENSE mass-matched`, and `DENSE tuned` distinct. `B=∑ omega_t` is nominal coefficient mass, not labeled exposure, effective gradient mass, FLOPs, or matched optimizer compute.

### C. Existing quantity and augmentation controls
- Gather source material for the original `Figure 7` supervised-only original vs supervised-only recycled vs plain SSR and SSR+Interaction, plus the extended supervised-only recycling controls at UTKFace 1%, 10%, 20%, backbones R50/DINO, paired seeds0/1/2 (18 seed pairs), if all verified.
- Preserve protocol differences (one-pass vs recycled number of optimizer steps and labeled exposures) and distinguish where the unlabeled objective is present; do not claim these isolate allocation placement.
- Retain original weak/weak-to-strong augmentation x anchor-frequency analysis as background if already present; do not generate new data.

### D. Main next writing target: Spacing / allocation-patterns (original 60-run pilot)
- Locate the completed 60 keys: `UTKFace / RSNA × R50 / DINOv2-S × EVEN / JITTER8 / JITTER16 / POWER_FRONT / POWER_BACK × seeds0/1/2`, 30 epochs; original owner-authoritative completed runs are 20 per host gpu01/gpu02/gpu04, not stale duplicate QUEUED replicas.
- Produce a compact LaTeX **5 schedule × 4 setting** table of test MAE **mean +/- sample SD (ddof=1)**, original unit years for UTKFace, months for RSNA, and n=3; no cherry-picking or mixing high-res reruns.
- From saved schedule manifests, compute (or verify) within-epoch and cyclic across-epoch gap positions, gap-count distributions, `sum h_m^2`, max gaps, equal K, `sum omega`, and verification that POWER_BACK is exact discrete mirror of POWER_FRONT (so same circular gap multiset). Check JITTER8/16 construction actually perturbs gaps with paired signed shifts; do not simplify to unjustified independent anchor jitter. Note schedule-dependent step order matters beyond gap multiset.
- Test/characterize paired schedule-vs-EVEN per-seed differences and number of winning seeds, but NO strong significance claim at n=3 and NO claim that EVEN is universally best.
- Use the **original 60-run pilot** as primary performance evidence. Separately list the 20 focused instrumented runs (RSNA R50 3 seeds + UTKFace R50 seed0), which exhibit native numerical repeat variability and must be used for high-resolution dynamics **only as their own runs**.
- Generate concise LaTeX-ready text (150–250 words max) for the results subsection with defensible language: EVEN strongest mean in 3/4 dataset/backbone settings, modest POWER_FRONT advantage on RSNA R50 (original pilot); gap-dependent bound characterizes a schedule term, not final test MAE.

## Required outputs

1. `tables/spacing_original_pilot.tex` — 5×4 result table with per-setting best mean highlighted; mean +/- **sample** SD and caption about matched per-seed protocols and 30 epochs.
2. `tables/rebuttal_placement.tex` — RSNA matched FRONT/EVEN/BACK controls, Plain + UCVME verified, with 3/6 seed protocol clearly labeled; reserve SRM as PENDING in notes rather than including a fabricated row.
3. `tables/rebuttal_tuned_dense.tex` — selected-alpha DENSE vs EVEN separately for UTKFace and RSNA (selection/holdout distinctions), and compact appendix-grade alpha sweeps when available.
4. `tables/spacing_gap_metrics.tex` or `results/spacing_gap_metrics.csv` — verified K/U/B, actual gap statistics, and time-mirror checks; keep theory's fixed K/unit-strength scope explicit.
5. `results/rebuttal_controls_inventory.csv` and `results/source_index.md` — seed-level provenance, source/config hashes, n, sample/population SD convention, old/reused vs new, exact validation/test selection, protocol compatibility and known incomplete material.
6. `drafts/spacing_paragraph.tex` — short English paper-ready empirical passage, with cross refs placeholders `\ref{sec:allocation_patterns}`, `\ref{tab:allocation_schedules}`, `\ref{fig:anchoring_dynamics}`; preserve the paper's narrative: initial frequency/placement observations and theorem in Section 2, unified supervision allocation in Section 3, deeper spacing in Section 4.
7. `drafts/highres_figures_notes.md` — record exact `rsna_seed0.pdf`, `rsna_seed1.pdf`, `rsna_seed2.pdf` provenance if found, plus one precise caption template (32-image seed-specific validation probe, normalized-target MSE, 2-step local windows, separate instrumented runs), without regenerating figures.
8. `README.md` — brief status matrix ready now vs waiting SRM; unresolved sources and exact recommendations.

**Do not alter the manuscript or push a patch into its LaTeX tree without a separate researcher request.** Save the verified staging outputs and provide the researcher with exact paths. If the staging source is not on GitHub, do not assert that GitHub contains generated tables.

## Interpretation / safety standards
- Avoid "we propose a novel loss"; describe the Section 3 loss as a **unified representation** of allocation patterns. **DENSE is the K=T special case of uniform EVEN allocation for the same B**; this does not imply fixed labeled exposure or theorem-guaranteed monotonic improvement.
- Original theorem: fixed supervised anchors of unit strength; EVEN minimizes the `sum h_m^2` penalty, not test MAE.
- Do not conflate native methods with different `U`, `M`, `lambda_u`, or calibration.
- Do not assert that supervised+unlabeled joint anchor steps causally isolate the supervised gradient, or that reference-loss excursions prove pseudo-label correctness.
- Mark unsupported inputs **MISSING / PENDING** instead of replacing with memory-supplied values. Verify all table entries from saved source artifacts.
- Written outputs and status report must be in **English**. No additional experiments or resource scheduling.
