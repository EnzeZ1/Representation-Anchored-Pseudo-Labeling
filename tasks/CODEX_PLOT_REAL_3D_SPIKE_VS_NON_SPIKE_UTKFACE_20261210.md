# Codex task — Plot REAL 3D UTKFace spike geometry versus NO-SPIKE representation drift

**Researcher request (December 10, 2026). Execute as a READ-ONLY visualization/analysis task using saved scientific activation arrays and checkpoints, not image generation or illustrations.** Paper 1 only. No new experiments, GPU training, inference, test evaluation, job restarts, or manuscript edits are authorized. Do not disturb the separately running 16-key UTK spike-catcher or other processes.

## Immediate goal

The researcher wants a genuine Goodfire-inspired **3D visualization of actual latent data**, comparing a **prospectively captured spike** (UTKFace seed 5) with **previously observed NO-SPIKE BUT GEOMETRY CHANGED** runs. A prior static illustration was not based on measured activations and is NOT a deliverable. Read existing saved features and plot actual same-image points at archived checkpoints.

## Exact primary spike source (must validate from source artifact, don't synthesize)

UTKFace, ResNet-50, 5% labeled, FRONT+EVEN / native weak-to-strong, **seed 5**, **epoch 1**. This is a prospectively captured *MODERATE* excursion (not MAJOR):
- BEFORE: completed update **44**, reference R = **7.669139**, already rising (median preceding 20 measurements **1.802274**).
- PEAK: completed update **55**, R = **40.261939**.
- RECOVERY to BEFORE level: completed update **59**, R = **6.976909**.
- RECOVERY to preceding 20-point calm baseline: completed update **62**, R = **1.677823** (if full state/activations exist; no fake checkpoint).
- POST RECOVERY +100: completed update **159**, R = **1.0579**.
- Existing prospectively declared non-spike control **within seed-5 run** starts at update **159**, with actual matching time offsets 0,11,15,115 and no spike.
- The initial screenshot/summary uses 256 *same fixed validation images*, a shared BEFORE-fitted PCA per layer, and saved state-specific activations. Find its actual `structures.png`, `structures.pdf`, `control.png`, `behavior.png`, underlying NPZ/CSV arrays, and `provenance.json` under the actual spike-catcher report / immutable GPU run. Verify run ID, source checkpoint hash and sample IDs; never infer a path from a guessed filename. The earlier task reports propose roots `reports/utk_spike_catcher_20261210/` and `/nobackup/enzez/utk_spike_catcher_20261210/`. Locate actual files and confirm before plotting. If source is inaccessible, report the precise missing path; no simulated point clouds.

## NO-SPIKE controls to include (not "reproduced spike")

A. **UTKFace FRONT+EVEN / W2S, seed 0**, previous four-key geometry study, `NO_REPRODUCED_SPIKE`, snapshots **1154 BEFORE, 1155 MATCHED_TIME, 1175 +20, 1255 +100**, original report includes geometry and age colors; previous follow-up CKA before→+100 **0.5474**, no actual spike.

B. **UTKFace BACK+EVEN / W2S, seed 1**, previous geometry study, `NO_REPRODUCED_SPIKE`, snapshots **164 BEFORE, 165 MATCHED_TIME, 185 +20, 265 +100**, CKA before→+100 **0.4568**, no actual spike.

Optional supplementary: **UTKFace FRONT+EVEN / W2W, seed 2**, non-reproduced, completed original-specific follow-up; snapshots global completed updates **598 BEFORE, 599 MATCHED_TIME, 619 +20, 699 +100**, CKA before→+100 ~**0.9103**. Treat W2W as a different early objective, NEVER pool with native W2S control without an explicit label.

Prior data sources to locate:
- `/nobackup/enzez/ssr_spike_neural_geometry_20261210/` and its mirrored `reports/ssr_spike_neural_geometry_20261210/` for A,B.
- `/nobackup/enzez/utk_true_spike_geometry_20261210/` and follow-up report for optional W2W.
- `reports/early_anchor_bootstrap_20261209/peak_recovery_vs_final_mae_20261210/` gives prior original-vs-replay distinction.
- Existing tasks: `tasks/CODEX_PARALLEL_UTKFACE_SPIKE_CATCHER_16_KEYS_20261210.md` and `tasks/CODEX_PRIORITY_REPRESENTATION_REORGANIZATION_GOODFIRE_SPIKE_MECHANISMS_20261210.md`.

**Scientific comparability:** Different seeds/models have different underlying training states, splits, feature coordinate systems and often different validation samples. For every *individual trajectory*, use exactly identical image IDs/age colors/inputs across its states and a SINGLE fixed PCA basis. For *cross-run* side-by-side visuals, first audit sample-set overlap; never pretend the PCs from distinct models are a globally aligned coordinate frame. Label panels 'PCA axes fitted independently per run'; show their variance explained and axes. Use same camera angle, marker size and age-color mapping across panels for visual consistency, but same camera azimuth does NOT make PC1 of two runs identical. Within-run axes/ranges fixed across all four stages, and spatial centering/scaling must be documented. Do not mix features from different ResNet layers; verify layer4 pooled is identical to penultimate in this extractor.

## Figure requirements (actual saved data, no invented state)

1. **MAIN paper-quality 3D comparison**: two clearly separated rows / columns, `SPIKE (seed5 FRONT+EVEN W2S)` versus `NO SPIKE (seed0 FRONT+EVEN W2S)`, with 4 stages each. Spike stages: `BEFORE 44 | PEAK 55 | RECOVERY 59 | +100 159`. Non-spike stages: `BEFORE 1154 | MATCHED TIME 1155 | +20 1175 | +100 1255`. The stage names are intentionally different! Do not call a no-spike panel PEAK or RECOVERY. Include BACK+EVEN seed1 as second same-objective no-spike comparator in additional figure. For **no-spike long-vs-short time span** comparison, prominently note that existing stored snapshots are at unequal offsets; do NOT imply the difference in CKA is rate-adjusted without computing actual comparable interval differences from verified available states.
2. 3D **penultimate** and optionally **layer3** PCA scatter. Prefer Plotly offline self-contained rotatable `.html` with 3D camera rotation, timestamp/stage selector, matched image identity hover (ID may be hashed) and true continuous age color; static scientific **PNG >=300dpi and vector PDF where possible**. For 3D PDF, rasterized points embedded in vector PDF is acceptable if documented, but do not claim all marks vector if not. Provide fixed camera views (at least azimuth/elevation two choices), axis ranges consistent across states *within each run*, identical dot size/alpha and age color scale. 256 validation points per stage if confirmed. If Plotly unavailable, use matplotlib `mplot3d` static PNG/PDF and optionally local-viewable HTML only if supported; do not require installing large environments without permission.
3. Draw optional **same-image before→peak/recovery displacement** with a sparse deterministic subset (e.g. 20 age-stratified images), translucent lines/arrows in a 3D before+after overlay; full 256 arrowlines become unreadable. Show an age-bin displacement plot and full-feature (not PCA-only) per-sample displacement norm distribution. Explain that feature displacement is not invariant to global rotations/rescaling and compare to CKA/RDM.
4. Plot **same-run** 3D non-spike control already predeclared in the seed5 run, if its feature arrays exist, as an especially valuable comparator that uses the same seed/source, albeit a different later training stage. Use the saved actual snapshot times 159,170,174,274, verified first. Distinguish this from no-spike runs A/B.
5. Quantitative summary beside/under figures: for every run/stage, reference R, full-validation MAE if available, penultimate/layer3 `CKA(before,stage)`, neighbor Jaccard, age-neighbor MAE, age-distance rho, effective rank, and PCA explained variance for PC1–PC3. Show **change vs time interval** and CKA/RDM/neighbor changes for spike vs normal at comparable step lags where actually saved; use only genuine snapshot pairs. Previously observed spike seed5 penultimate CKA: before→peak 0.9148, before→recovery 0.8452, before→+100 0.4850; seed5 same-run non-spike control penultimate before→matched 0.9933, before→+15 0.9910, before→+115 0.5624. Recompute from saved matrices and report mismatches, not just copy these figures.
6. **Age information versus visual shape:** same-state frozen features with re-fit ridge age predictor and before-frozen readout, correct held-out validation evaluation, age-neighbor scores. Do not declare 'reorganized for better age inference' because PCA moves, clouds contract or linear CKA drops. Some prior spike seed5 age-neighbor MAE worsens despite improved full val after +100.

## Caveats and deliverables

- This is a purely **READ-ONLY DATA/VISUALIZATION** request. The 16-key spike catcher may be running: DO NOT alter source, queue, trainer PIDs, config, checkpoints, BN, saved arrays, owner locks or any prior artifact. Create a new **dedicated** report output directory e.g. `reports/utk_spike_catcher_20261210/real_3d_spike_vs_no_spike/`, only read from original immutable source paths. Use copies/symlinks only with proper hashes and no source mutation.
- If a desired stage's exact activations are missing but its full model state exists, **do not silently call new model inference**: report the missing data and obtain researcher permission before running additional diagnostic forward; still deliver plots from all saved valid stages. Do not generate proxy/synthetic images.
- Preserve completed state and no-event evidence; no event selection using final-test performance. Cite actual screenshot and provenance artifact.
- Write concise English README explaining how to open interactive HTML and two static perspective views, compare genuine spike versus normal feature drift, and the limitations (different seeds, epochs, offsets and axes); write CSV of figure provenance, Python plot script, per-stage metrics and self-contained .html if feasible. Do not claim appearance similarity means no change nor strong geometry effect means beneficial exploration.
- Final report must specify precise directories and filename links, matched-data counts, availability, status and the actual visual/metric result. If a technically critical missing snapshot prevents the comparison, report the blocker rather than simulating it.

**Execute this on the operational cluster Codex agent now; committing a GitHub task file does not itself run the analysis.**
