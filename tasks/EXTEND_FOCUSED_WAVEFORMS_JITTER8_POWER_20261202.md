# Codex task — extend focused high-resolution trajectories to JITTER-8 and both POWER schedules

**Researcher request:** Add **JITTER-8, POWER-FRONT, POWER-BACK** to the existing high-resolution reference-loss trajectory plot comparing **EVEN vs JITTER-16**, to examine **local correction, excursion amplitudes, and different late-stage settling levels**. Keep the analysis scientifically matched and focused: no new seeds, backbones, alpha tuning, or broad benchmark expansions.

## Scope and status checks (do first)
- Existing original gap-shape pilot: 60/60 COMPLETE_VALID in last independent audit, with 5 schedules × 2 datasets (UTKFace 5%, RSNA 5%) × 2 backbones × 3 seeds. The 60-run pilot's `reference_events.csv` is **anchor-only and cannot supply intra-gap high-resolution curves**.
- Existing focused high-res instrumentation root: `/nobackup/enzez/gap_shape_part_a_focused_20261202/`. Four condition-runs are **seed 0, ResNet-50, EVEN/JITTER-16 × UTKFace/RSNA**. Last snapshot: UTKFace pair COMPLETE_VALID; RSNA pair was running at epoch 22; **recheck owner-host artifacts for current completion**, don't assume.
- Determine whether any exact comparable high-resolution `waveform.csv` already exists for the three new schedules. If yes reuse; otherwise this message authorizes **only the six missing focused diagnostic conditions**, i.e. **UTKFace and RSNA × JITTER-8, POWER-FRONT, POWER-BACK × R50 × seed 0**, under an isolated new run directory. Run **30 epochs** with diagnostic measurement at epochs **1,5,10,20,30**, every **2 optimizer updates within steps 0–199 inclusive** plus actual pre/post observations at anchors, matching the existing focused runs. Maintain exactly the original protocol: labeled exposure, 563/1348 main updates, 29/71 anchors, scheduler, `L_s+L_u` at anchors and `L_u` elsewhere, alpha=1, λu=1, batch ordering, fixed 32-image validation probe, data preprocessing and RNG streams.
- Use the frozen focused code/protocol from the existing campaign, isolating new configs, output paths, and process scheduling. Do NOT modify/delete existing attempts, controller, checkpoints, or original pilot/source; do not interfere with ongoing focused pair. If your scheduler would interrupt another run, don't launch concurrently. Report PIDs, GPUs, exact outputs and eventual status.
- Compare initial weights/probe manifests/input streams to seed-0 originals; ensure same source/scalers/metrics. Diagnostics should not mutate the trained model or RNG/BN state. Verify run-specific measurement coverage, paired probe identity, and exactly once test policy when finalized, without using the validation probe to select scheduling decisions.
- Check actual step-wise reproducibility against original pilot/focused controls as far as artifacts permit. Independent new runs might diverge due to nondeterministic kernels even with matching seed, so **do not portray their results as bitwise-paired identical trajectories** without proof. Keep that limitation in interpretation.

## Main visualization
Regenerate the user's earlier 4×5 high-res figure:
- **Rows (5):** EVEN, JITTER-8, JITTER-16, POWER-FRONT, POWER-BACK.
- **Columns (5):** Epoch 1, 5, 10, 20, 30.
- **Two figures**, one for RSNA/R50/seed0 and one for UTKFace/R50/seed0, or one legible 10×5 combined PNG if truly readable. Keep 0–200 local optimizer-step window, measured actual 2-step post-update positions and per-anchor pre/post markers. Shared y-scale **within each dataset+epoch column across schedules**; changes in y-scale between epoch columns labeled. No smoothing, no fabricated interior step data; dashed segments are only connectors between measured points. Mark supervised-anchor positions and show corrections.
- Preserve n=1 for each high-res curve, not a cross-seed mean. If some new runs are still in progress, only show completed epochs and explicitly mark missing cells. For unfinished trajectories return an intermediate figure only if it has enough measured cells to be useful; refresh final figure once all required measurements are recorded in the same execution workflow without promising background delivery.

## Quantify 'settling level' independently from fluctuations
On a **strictly identical observed step window and same probe**, separately calculate for every schedule × dataset × epoch:
- The mean and median of **measured post-update probe MSE values** at scheduled even-step observations (do not double-count additional pre/post-anchor samples). This gives an **observed level**, not a proven asymptotic stationary value.
- Standard deviation, IQR and median absolute deviation (MAD) of those measured post-update MSEs as distinct **observed fluctuation** summaries. Temporal observations are autocorrelated and not statistical replicates.
- Maximum, p90/p95 and proportion of unusually high readings, plus pre→post-anchor mean/median correction and fraction negative.
- Prefer paired comparisons from within the same dataset/seed/epoch; include exact measurement count, 32-image probe definition, and any run-reproduction mismatch.
- For Epochs 20 and 30, print a compact table ranking the **observed mean level** and the **observed variation** separately. We want to test the researcher's visual observation: most schedules calm down but EVEN appears to settle around a lower reference-loss level than JITTER in some settings. Do **not** presume the ordering; report the actual numbers.

## Outputs
1. Current status: earlier 4 focused runs and six newly requested conditions, distinguishing completed/running/missing.
2. Two new high-resolution comparison PNGs (and PDFs if convenient), with **5 schedules × 5 epochs**; exact absolute paths.
3. CSV for measured post-update levels / fluctuations / excursion tail and per-anchor corrections; optional baseline-relative `R_t-R_{post-prev anchor}` stats.
4. Short, calibrated interpretation of (a) local correction, (b) large excursions, and (c) late-stage observed level vs fluctuation amplitude. Acknowledge same-seed n=1 and any nondeterministic difference.
5. Run provenance, source/config/probe fingerprints, cost/status. No extra seeds, DINO, rerun of original 60, BN freeze or new methods without new approval.

**Priority:** True within-gap measured trajectories plus a clean comparison of their late-stage mean level and fluctuation scale. Do not conflate absolute p95 with excursion amplitudes, or treat a near-flat curve as proof of final-MAE superiority.
