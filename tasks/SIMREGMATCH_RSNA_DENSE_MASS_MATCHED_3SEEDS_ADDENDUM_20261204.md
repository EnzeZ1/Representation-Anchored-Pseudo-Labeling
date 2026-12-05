> **CANCELLED / DO NOT EXECUTE — 2026-12-04 researcher correction.** This task resulted from a misunderstanding. The researcher wants a **Plain Uniform SSR** RSNA/R50 FRONT/EVEN/BACK/mass-matched-DENSE comparison, **NOT SimRegMatch**. **Do not launch or continue dispatching any SimRegMatch jobs based on this task.** If any processes were already started, report their PIDs/status and ask the researcher about stopping them; do not kill workloads without explicit approval. See the replacement Plain task: [PLAIN_RSNA_FRONT_EVEN_BACK_MASS_MATCHED_DENSE_3SEEDS_20261204.md](./PLAIN_RSNA_FRONT_EVEN_BACK_MASS_MATCHED_DENSE_3SEEDS_20261204.md).

# Codex execution addendum — SimRegMatch RSNA/R50: FRONT / EVEN / BACK / mass-matched DENSE, seeds 0–2

**User approval:** Run the requested RSNA 5% / ResNet-50 / seeds **0,1,2** analysis with a **mass-matched DENSE** arm alongside the already specified SimRegMatch FRONT/EVEN/BACK placement arms. This supersedes the **3-arm matrix** in [SIMREGMATCH_RSNA_FIXED_SUPERVISED_PLACEMENT_3SEEDS_20261204.md](./SIMREGMATCH_RSNA_FIXED_SUPERVISED_PLACEMENT_3SEEDS_20261204.md) **only as to the number of arms**. All critical methodology, checks, native-code preservation and source integrity constraints in that file still apply.

**DO NOT double-launch** the nine previously planned arms. Audit host-local queues/artifacts first and resume/reuse any authentic valid completed or already-active matched arms. If previous pilot has not launched, plan exactly **12 total unique scientific keys** (4 schedules × 3 seeds), not 9+12. If the nine are already running, add **only three** DENSE runs after validating compatibility; do not stop them.

## Four conditions, identical base method

Per epoch use frozen and verified RSNA 5% protocol values expected:
- `U = T = 1348` main optimizer updates, unlabeled batch each step.
- `M=71` direct supervised-containing anchor batches in original sparse protocol.
- **Coefficient mass B=M=71 per epoch**, not across all 30 epochs.
- **Native SimRegMatch** pseudo-label procedure preserved: every step uses a labeled batch for similarity-based pseudo-target calibration, same `beta`, `iter_u`, temperature `t`, uncertainty filtering / threshold update, optimizer, native `lambda_u`, train/val/test protocol and 30 epochs. **Do not disable, relocate, or replace these calibration labels.**
- Loss family **`L_t = lambda_u * L_u^SimRegMatch + omega_t * L_s`**, where `L_s` denotes direct supervised regression MSE. Native calibration labels inside `L_u^SimRegMatch` are *not* newly controlled by `omega_t`.

| Condition | Active direct-supervised positions | K | omega_t at those positions | sum omega_t |
|---|---|---:|---:|---:|
| FRONT | `t=0..M-1` | 71 | 1 | 71 |
| EVEN | `t=floor((j+0.5)*U/M), j=0..M-1` | 71 | 1 | 71 |
| BACK | `t=U-M..U-1` | 71 | 1 | 71 |
| **DENSE (coefficient-mass-matched)** | **every** `t=0..U-1` | **1348** | **`M/U = 71/1348 ≈ 0.05267062`** | **71** |

If actual frozen loader length differs, derive U/M from the **verified current manifest and label batch rules** and recalculate `omega_dense=M/U`; stop rather than silently using nominal numbers.

## Important methodological distinction — SimRegMatch is NOT Plain

Archived native SimRegMatch uses labeled predictions/features/true labels every step inside its pseudo-label calibration:
`v_similarity = softmax(vecs_w @ vecs_x.T / temperature) @ labels_l`;
`v_mean = beta * mean(preds_w) + (1-beta) * v_similarity`.
Those labels must remain present in **all four** arms.

The 3 sparse arms originally specified an additional direct supervised-anchor stream of M labeled batches, matching batch-by-anchor ordinal and full one-pass exposure **within** FRONT/EVEN/BACK. For DENSE, use an explicit documented direct-regression labeled iterator policy that makes supervised MSE available **every** step and keeps the calibration stream and U-step unlabeled inputs/augmentations identical across arms. Accept that this involves more direct supervised-loss evaluations / labeled exposures at low per-step coefficient. If possible reuse already available calibration features/predictions to avoid extra forward / BN changes *provided the direct supervised objective and its inputs remain meaningful and are consistently defined*. Do NOT silently feed a different supervised loss to dense versus sparse arms. Audit and report whether the sparse arm's anchor batch distribution/augmentation differs from dense's supervised batch stream, and any extra BN forward/update side effects.

**Coefficient mass matched (B=71) is NOT a match of labeled example exposure, BN-state evolution, FLOPs or actual gradient magnitude.** Although calibration-label exposure is dense in all schedules, direct-loss supervised exposure is sparse for FRONT/EVEN/BACK and dense for DENSE. Phrase comparisons accordingly.

**Critical preflight decision:** The earlier 3-arm instruction used an extra direct anchor stream. Before executing DENSE, verify that the extra stream's supervised loss definition and labeled data protocol are comparable to DENSE's continuous stream. If faithful within-method comparison is impossible without changing the three earlier arms, stop and report a minimal correction plan instead of creating a misleading combined table. Do not re-run previously valid jobs without explicit authorization.

## Legacy implementation caveat

Preserve archived `np.percentile(v_uncertainty, q=0.95)` **exactly** (the 0.95th percentile, not the 95th). No silent threshold correction, no tuning by test or probe results. Use original frozen SimRegMatch source provenance `essential_code/profiles.json`, profile `simregmatch_migrated`, and the actual executable server worktree; do not treat `essential_code/shared` deduplicated files as a complete runnable tree.

## Execution steps, authorization, and outputs

1. Check owner-host status of current 9-run SimRegMatch FRONT/EVEN/BACK task, inspect real source, native calibration stream and per-step label/sample/augmentation hashes. Make **preflight and synthetic/small real-data smoke tests** to confirm all four arms preserve the same unlabeled objective and native hyperparameters.
2. If checks pass, run **only not-already-running/not-COMPLETE_VALID** scientific keys, up to 12 unique keys. Use currently available GPUs without disturbing any other jobs. Record host/GPU/PID/log path and allow launcher to finish. Do not imply all jobs finished merely because they started.
3. Keep supervised coefficient `B=71` exactly (sparse alpha=1; DENSE alpha=71/1348). Match initialization, seed splits, optimizer main steps and 30 epochs per scientific key. Exactly one best-validation checkpoint reload + exactly one held-out test. No additional experiment arms, no DINO or UTKFace, no seeds outside 0–2.
4. Final output table: **per-seed** FRONT/EVEN/BACK/DENSE test MAE (months), R², best checkpoint epoch and valid-test guard; **mean ± sample SD n=3** per schedule; paired differences against EVEN. Report both coefficient-mass equality and actual labeled exposures / throughput / cost.
5. Artifacts/new branches isolated; never overwrite the 60-run pilot, existing Plain/UCVME or SimRegMatch original runs. Exact sources/config/manifests/checkpoints/checksums, audit statuses and reproduction paths required.

**Scientific goal:** Does distributing the **same nominal direct supervised coefficient mass** densely across every optimizer step outperform (or underperform) sparse concentrated supervision with different placement, *within native SimRegMatch's calibration-aware unlabeled mechanism*? Interpret result empirically without claiming `sum omega=B` means equal labeled exposure.
