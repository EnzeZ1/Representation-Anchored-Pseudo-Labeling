# Codex execution task — three-method RSNA placement confirmation, enqueue ONLY missing SimRegMatch arms

**Researcher latest approval (2026-12-04):** The paper's detailed discovery/trajectory study is **Plain SSR**. For method portability, use **UCVME (uncertainty-aware)** and the **already implemented SimRegMatch (label-guided pseudo-target calibration)** as two supporting methods, comparing ONLY **FRONT, EVEN, BACK, and coefficient-mass-matched DENSE**. **DO NOT repeat the entire Plain analysis** (JITTER8/16, POWER-FRONT/BACK, full high-resolution waveforms, batch swap, dynamics replay). This task is the current, explicit authorization to queue the minimal **SimRegMatch** four-arm comparison, **replacing the earlier SimRegMatch task files marked CANCELLED** due to a temporary misunderstanding. Those old files remain cancelled; execute **THIS** task only.

## Primary scope and reuse
- Dataset: **RSNA 5%**, ResNet-50, paired seeds **0,1,2**, 30 epochs.
- Plain: already available fixed-budget FRONT/EVEN/BACK and mass-matched DENSE and separately running high-resolution work. **No new Plain runs** under this task.
- UCVME: prior RSNA 5% R50 FRONT/EVEN/BACK (3 seeds), mass-matched DENSE (3 seeds) are reportedly already completed, with sample mean R50 MAEs FRONT 14.992, EVEN 13.055, BACK 14.806, DENSE 12.710 months; old UCVME protocol U=673, M=70. **FIRST audit actual completed source/run/metric/manifest files on server; do not launch UCVME duplicates.** If any existing UCVME arm is incomplete or scientifically incompatible, report it and its exact missing keys; no new UCVME training without a concrete compatibility review.
- SimRegMatch: first audit actual 4-arm existence and running queues. If none are compatible/running, **queue exactly 4 schedules × 3 seeds = 12 keys**. If compatible keys are already COMPLETE_VALID or RUNNING, do not launch duplicates. This is the only authorized new training.

## Native SimRegMatch logic (critical to valid separation)

Inspect **actual source** in the frozen as-run `simregmatch_migrated` profile and live executable worktree, not a hand-merged archive. Archived trainer:
```python
preds_x, vecs_x = model(inputs_l)
loss_x = criterion(preds_x, labels_l)
v_similarity = softmax(vecs_w @ vecs_x.T / temp) @ labels_l
v_mean = beta * mean(preds_w) + (1-beta) * v_similarity
loss = loss_x + lambda_u * loss_u
```
The labeled predictions/features and labels **already participate in the pseudo-target at every main step**. Therefore the preferred *minimal faithful controlled intervention* is **re-use the very same labeled forward and the very same existing `loss_x` from the native calibration stream**, replacing only:
```python
loss = omega_t * loss_x + lambda_u * loss_u
```
Do **not** remove labeled inputs/forwards at non-anchor steps, since this changes the calibrated unlabeled objective. **Do not add a separate, extra supervised stream or labeled forward by default**: it would unnecessarily change label exposure, BN update counts, and stochastic model behavior. Confirm that the exact native code can be modified this narrowly; ensure no other gradients from `loss_x` are leaked when `omega_t=0` (although labels/vecs_x still influence `L_u` by native design).

Consequences:
- Calibration labeled batches and image forwards happen at **all steps, identically scheduled in every arm**; these are part of `L_u^{SimRegMatch}`. Direct-supervised *loss coefficient* is sparse or dense. **Labeled input exposure is already dense and may be the same across all four SimRegMatch arms**, unlike Plain. Verify actual sample-count/BN/forward totals, and report them. The old cancelled tasks proposed an extra anchor stream — **do NOT blindly use that older design**.
- Label identities at anchors differ by placement because the native calibration stream is indexed by optimizer time; this is not the same one-pass-by-anchor-ordinal exposure pairing used in Plain/UCVME. Accordingly state the inference narrowly: **placement of the direct supervised coefficient within the native calibrated pseudo-label algorithm**, not fully isolated identical direct-label sample exposure. If matching direct-supervision labeled IDs is scientifically essential but cannot be done without changing the native mechanism, report the trade-off and pause rather than making false claims.
- Unlabeled pseudo targets depend on labeled data by construction. **Cannot claim SimRegMatch is purely pseudo-label-generated or has unlabeled-only label access in non-anchor steps.** Also avoid describing this as literal autoregressive 'teacher forcing'; call it *label-calibrated pseudo-labeling*.

## Four coefficient schedules
Let `U` be **verified actual number of native main optimizer steps/epoch** and `M` the chosen benchmark sparse target anchor count (verify native labeled-stream and RSNA one-pass reference budget before launch; nominal RSNA Plain U=1348 M=71, UCVME U=673 M=70, do not conflate methods).
Define `B=M` per epoch, `lambda_u` fixed at native SimRegMatch value (not Plain's lambda=1 if native differs).
- FRONT: `K=M`, `t_j=j`, `omega=1` at those positions.
- EVEN: `K=M`, `t_j=floor((j+0.5)*U/M)`, `omega=1` there.
- BACK: `K=M`, `t_j=U-M+j`, `omega=1` there (pure BACK; check matched original semantics).
- DENSE (coefficient-mass matched): `K=U`, `omega=M/U` at every position.
All have identical nominal supervised coefficient mass `sum_t omega_t=M`; **not** a guarantee of equal total effective gradients, and direct-supervision *gradient-active* examples differ across time. Use actual verified `U,M`; never use 71/1348 if actual native U,M differ.

Important: preserve every other native SimRegMatch behavior: pseudo-target calibration `beta`, `iter_u`, temperature, unlabeled consistency, uncertainty gating, threshold update, optimizer, epoch scheduler, seeds, full labeled/calibration and unlabeled input/augmentation streams, BN model mode, target scaling, original 30-epoch validation-best selection, guarded exactly-once test. Historical archived code calls `np.percentile(..., q=0.95)` (0.95th percentile, NOT 95th); **preserve it exactly**. Do not silently change to 95.

## Required preflight before dispatch
1. Audit source/profile/data availability, original run results, active gpu hosts, queue and GPU capacity, and historical SimRegMatch task status. No double-launch. Do not stop, reset, or restart any Plain high-resolution runs or other user processes.
2. Audit exact native RSNA training step count, labeled/calibration vs unlabeled batch sizes, split manifest and sampler semantics. Establish a justified `M` based on reproducible native label-batch exposure and show the relationship to old Plain/UCVME benchmark budgets. If source cannot naturally support the target U/M without methodological change, document what is altered and do not silently create a cross-method matched claim.
3. Test a tiny controlled forward/backward with all-on `omega=1`: new trainer must match native formula, model outputs, BN side effects, optimizer step at same state. For sparse `omega=0`, verify pseudo-label calibration, filtering and any EMA/state updates still occur exactly; for DENSE, verify summed omega=M. Check no NaN loss or empty masks.
4. Maintain paired seed initialization, data/augmentation IDs and tensors for all four schedules at corresponding optimizer times; use isolated schedule RNG and threshold state, controlled DataLoader RNG. Validate per-step calibration/unlabeled input hash identity for matched seeds. If mismatch, fix before queue.
5. Only after preflight passes, **enqueue and launch the 12 or fewer genuinely missing SimRegMatch keys** using permitted currently idle GPUs with an isolated output root. Output `host | GPU | PID | schedule | seed | epoch | run_dir | log`. User authorization covers these runs but not other experimental expansion.
6. Track/validate completion through all 30 epochs, single validation-best checkpoint, reload and one final test per unique key. Never assert completion if only launched; no test-driven tuning. Record every run's exact source/config/protocol/checkpoint hashes.
7. If preflight reveals fatal compatibility issues, **stop before launching** and give an actionable audit, not a changed algorithm disguised as the original.

## Deliverables
- **First:** quick audit: Plain complete/reused; UCVME four-arm source/seed-status and no duplicates; SimRegMatch exact native mechanism, status and 4-arm preflight result; queue/launch list with PIDs where actually started.
- **Final:** two compact 4-schedule × 3-seed RSNA/R50 supporting-method tables (UCVME reused results, SimRegMatch new), showing per-seed test MAE months, R², best epoch, mean±sample SD, paired difference vs EVEN, coefficient mass, labeled exposure and method-specific main-update budgets. Report only actually completed entries.
- 1–2 sentence practical interpretation: whether EVEN controls sparse placement and whether mass-matched DENSE improves the given method; **do not condition conclusions on being favorable**.
- No new Plain, no extra high-res waveform, no new UCVME if confirmed complete, no JITTER/POWER, no DINO, no seeds beyond 0–2, no new baselines.
