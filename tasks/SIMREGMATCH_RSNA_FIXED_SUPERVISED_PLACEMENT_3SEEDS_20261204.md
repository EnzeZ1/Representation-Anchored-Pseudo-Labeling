> **CANCELLED / DO NOT EXECUTE — 2026-12-04 researcher correction.** This task resulted from a misunderstanding. The researcher wants a **Plain Uniform SSR** RSNA/R50 FRONT/EVEN/BACK/mass-matched-DENSE comparison, **NOT SimRegMatch**. **Do not launch or continue dispatching any SimRegMatch jobs based on this task.** If any processes were already started, report their PIDs/status and ask the researcher about stopping them; do not kill workloads without explicit approval. See the replacement Plain task: [PLAIN_RSNA_FRONT_EVEN_BACK_MASS_MATCHED_DENSE_3SEEDS_20261204.md](./PLAIN_RSNA_FRONT_EVEN_BACK_MASS_MATCHED_DENSE_3SEEDS_20261204.md).

# Codex task — SimRegMatch with controlled supervised-loss placement (RSNA/R50, 3 paired seeds)

Researcher request (2026-12-04): **Run an existing paper method, SimRegMatch, through the FRONT / EVEN / BACK placement analysis**, alongside the already analyzed Plain and UCVME methods. **Do not add an external baseline.** The requested target is RSNA Bone Age **5% labels**, pretrained **ResNet-50**, seeds **0, 1, 2**, training **30 epochs**. Three placement schedules × three seeds = **9 condition-runs**. Target main-step counts `U=1348` and anchor count `M=71` per epoch *only after verification against the current frozen RSNA manifest / loader*. Do not start any unrelated alpha sweep, extra seeds, DINO, JITTER, POWER, or high-resolution 30-epoch diagnostics.

## Critical scientific constraint — SimRegMatch needs labeled data for pseudo-label calibration

**This is NOT Plain.** Inspect the actual as-run SimRegMatch trainer, not just its public paper name. In the archived source `essential_code/shared/third_party/SimRegMatch/tasks/SimRegMatchTrainer.py`:
- `preds_x,vecs_x = model(inputs_l)` even before computing the explicit labeled regression `loss_x`;
- pseudo-label calibration uses `v_similarity = softmax(vecs_w @ vecs_x.T / t) @ labels_l`;
- `v_mean = beta * model_prediction + (1-beta) * v_similarity`;
- joint objective `loss=loss_x + lambda_u*loss_u`.
Thus **removing the labeled batch from non-anchor steps changes the actual pseudo-label objective and does NOT isolate supervised-loss placement**. Do not do this, and do not pretend the sparse regimen has just `M` labeled-batch exposures total.

**Chosen controlled intervention (if preflight checks pass):**
1. Preserve a dense **calibration labeled stream** at **every main optimizer step**, with exactly the same labeled IDs, labels, image transformations, pseudo-label calibration features, threshold filtering, uncertainty estimation, `iter_u` forward passes, RNG streams, optimizer/scheduler, and `lambda_u` recipe as frozen native SimRegMatch. Calibration is an essential component of `L_u^{SRM}`; its label access stays **identical across FRONT/EVEN/BACK**.
2. Separately create a **direct supervised anchor stream** of exactly `M` labeled batches **per epoch**, one pass through the labeled split, indexed by anchor ordinal `j`. Use the **same supervised anchor batch j** across all schedules even when its optimizer time step differs, with independently seeded augmentations. At non-anchor main steps set the **explicit supervised gradient contribution** to zero. At anchors use original regression criterion coefficient 1.0 on the scheduled anchor batch. The unlabeled loss recipe and calibration stream must not be disabled or replaced.
3. Ensure **the only deliberate difference within the three placement arms is which steps include the direct supervised regression update**. The extra anchor labeled forward and BN side effects follow the anchor and are the intended supervised intervention. Provide a trace of calibration-label IDs per step and supervised-label IDs per anchor ordinal, and verify sample-ID and transformed-tensor hashes match across schedules.
4. This is explicitly a **controlled SimRegMatch supervised-regression placement variant**, not an identical implementation of its native dense supervised training. It keeps dense *calibration-label exposure* plus `M` anchor-labeled exposures per epoch, and must **not be described as having the same overall labeled exposure as Plain or UCVME**. Across the three SimRegMatch schedules, both streams and total count are matched.
5. If the native recipe uses multiple trainable modules/optimizers, stop and inspect them; preserve objective-dependent state updates including any pseudo-label filtering threshold evolution. Never silently change non-anchor `L_u` to a different algorithm. A same-state smoke check should verify that toggling explicit supervised loss (alone) leaves the pre-update pseudo-target and uncertainty/filtering calculation unchanged.

**If preserving the native SimRegMatch unlabeled objective while relocating only the supervised loss is technically impossible or requires an uncontrolled scientific change, do NOT launch 9 jobs; return an exact conflict report and a narrowly scoped alternative.** The user wants credible method transfer, not an artificially favorable benchmark.

## Provenance / known caveat

Repository `EnzeZ1/Representation-Anchored-Pseudo-Labeling`. Frozen source inventory: `essential_code/profiles.json`, profile `simregmatch_migrated`; original source rooted at `/nobackup/enzez/simregmatch_reorient_migrated_from_olvi_20260915/source/` on gpu05. Check actual current runnable copies and corresponding datasets/venvs on accessible hosts; `essential_code/shared` is a deduplicated archive, **not a unified runnable project**. Upstream `https://github.com/YongwonJo/SimRegMatch`, pinned commit `0a57b897caeb5e7beebbe8379f999cb2f409bece` plus patches and exact as-run versions.

**Important old implementation behavior:** archived as-run `np.percentile(v_uncertainty, q=0.95)` uses the **0.95th percentile**, not the 95th percentile. This is the protocol recorded in the original SimRegMatch training artifacts. **Preserve `q=0.95` exactly, label its semantics explicitly, and do not silently 'fix' it to 95.** If native patch/calibration/protocol cannot be faithfully recovered, report the blocker before training.

## Schedule and fairness requirements

- U = verified number of unlabeled/main update positions per epoch; M = verified number of distinct labeled batches in **one supervised-anchor full pass**; target U=1348, M=71 if the RSNA manifest and batch/drop_last rules confirm it. All 9 runs have same U, M, labeled cohort, data split, initial parameters, optimizer-step count, and 30 epochs.
- `FRONT`: anchor indices `0,...,M-1`.
- `EVEN`: anchor indices `floor((j+0.5)*U/M)` for j=0..M-1.
- `BACK`: anchor indices `U-M,...,U-1`.
- Inspect the original RSNA Plain/UCVME placement definitions and record whether these names and exact anchoring conventions match. Do **not** accidentally use older `back_loaded = [0] + last(M-1)` in lieu of pure BACK unless that is what the matched RSNA placement report actually used; identify and resolve naming from authentic source/manifest before launching.
- Every step still performs native `L_u^{SRM}` and its labeled-calibration computation, and every step performs **exactly one** main optimizer update. No extra optimizer step for anchors. Anchor coefficient 1.0; non-anchor direct regression coefficient 0. Match native `lambda_u` (historical default reported as 0.01), `iter_u` (historical 5), beta, t, threshold semantics, optimizer, scheduler and augmentations, verifying as-run configs rather than treating defaults as provenance.
- Different placement patterns must not shift unlabeled batch order, calibration-label stream or RNG states. Use independent deterministic streams for the anchored labeled supervision (same anchor-ordinal order across schedules). Hash/audit their transformed inputs. Report whether calibration labels are reused between direct supervision and calibration, and exactly how often.
- Baseline test MAE: 30 epochs, validation best checkpoint selection, exactly one final test per run; MAE months, R², per-seed differences and mean ± sample SD (n=3). Preserve native checkpoint-selection protocol if it is compatible. Compare with existing **native SimRegMatch** performance as context only, explicitly marking unmatched supervised-loss exposure if native uses direct supervised loss every step.
- Lightweight probe diagnostic at pre/post anchor positions at epochs 1,10,20,30 is **optional if cheap and state-preserving**, not a 5x high-res rerun; avoid delays. Selection must NEVER use probe loss.
- No modifications to original runs / original frozen source; new worktree and isolated artifacts only. No auto-reruns, no destructive overwrite, no testing to tune experimental factors.

## Execution order (researcher authorizes the 9 matched runs subject to preflight)

1. **Audit** frozen source, native SimRegMatch code, RSNA manifest, optimizer/loss/threshold dependencies, historical completed run and exact FRONT/EVEN/BACK semantics. Confirm compatible hardware/data root and calibration+anchor stream implementation; output a compact preflight report.
2. **Smoke test** on synthetic or real tiny subset (no benchmark test): match U/M counts, pre-update pseudo-target under supervision toggle, unit coefficient, paired calibration/labeled sample streams, and state/BN/RNG behavior. Compare native dense control with schedule=all-on if possible, without using extra full training. No schedule-specific changes to `L_u` allowed.
3. If smoke passes, launch **exactly 9** runs on **available owned/authorized GPUs** without interfering with other users' jobs. If gpu05 has other workloads, prefer available gpu01/gpu02/gpu04 only if SimRegMatch environment and RSNA data are genuinely accessible there. Do not assert currently free GPU counts from old status snapshots; check live.
4. Verify launch PIDs/host/GPU/logs and finite losses; finish with actual completion status, per-seed final test results, paired comparisons, selected checkpoints, source/manifest hashes and run-resource accounting. Never fabricate results or imply already done when merely dispatched.

## Required interpretation

- Within-method placement inference: **calibration label usage is dense and fixed**, but direct supervised gradient placement varies at **fixed K direct supervision batches / coefficient mass**.
- Cross-method comparison with Plain/UCVME tests *portability of explicit supervised loss placement* across different unsupervised recipes, **not identical labeled exposure budget across methods**.
- If EVEN loses, report it unchanged; improvement is a hypothesis, not a pass criterion.
- Do not claim the protocol validates a universal optimal schedule or the full arbitrary allocation vector `omega_t`.

## Deliverables

- A short preliminary audit explaining exactly what labeled information SimRegMatch uses every step and how the controlled placement keeps it fixed.
- 9-run status table `host | GPU | schedule | seed | PID | epoch | completion state`.
- Final table for FRONT / EVEN / BACK on RSNA/R50, 3 paired seeds (MAE mean±sample SD and R²), per-seed matched comparisons; optional anchor drift diagnostics.
- Paths to all output artifacts, branch/commit and checksums, explicit threshold `q=0.95` semantics, and honest operational status.
