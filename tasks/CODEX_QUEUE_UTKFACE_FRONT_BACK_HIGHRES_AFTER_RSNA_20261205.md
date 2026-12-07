# Codex execution task — Queue UTKFace FRONT/BACK high-resolution after RSNA FRONT/BACK

> **PRIORITY OVERRIDE (2026-12-06):** The researcher's latest instruction is to place **mass-matched DENSE-EVEN high-resolution for RSNA and UTKFace (6 keys total)** at **PRIORITY 0 for all future dispatches**, ahead of this FRONT/BACK task and any not-yet-started other training. See `tasks/CODEX_PRIORITY0_MASS_MATCHED_DENSE_EVEN_HIGHRES_RSNA_UTKFACE_20261206.md`. **Do not interrupt currently running trainers.** Preserve this task's FRONT/BACK scientific scope and downstream ordering; its older priority statements are superseded to the extent they conflict with PRIORITY 0.


## Latest researcher request (2026-12-05)

The researcher authorizes **UTKFace 5% / Plain / ResNet-50 FRONT and BACK high-resolution waveform experiments** as the **next priority AFTER the previously scheduled RSNA FRONT/BACK high-resolution campaign finishes**. The currently running / higher-priority SimRegMatch and UTKFace high-resolution work remain ahead of that RSNA task.

**Strict priority order:**
1. Finish currently running or already prioritized **SimRegMatch** and **existing UTKFace high-resolution** jobs. Do not interrupt or delay them.
2. Complete **RSNA Plain FRONT/BACK high-resolution** (up to six new keys) under `tasks/CODEX_QUEUE_RSNA_FRONT_BACK_HIGHRES_AFTER_SRM_UTKFACE_20261205.md`.
3. **Only after RSNA FRONT/BACK is COMPLETE_VALID for all intended keys (or any unresolvable incompleteness is explicitly escalated to the researcher), dispatch UTKFace Plain FRONT/BACK high-resolution** as described below.

Prepare a safe, non-GPU-reserving queue dependency now, but do **not** launch or reserve GPUs for the UTKFace FRONT/BACK trainers before the RSNA dependency is met. If no safe deferred queue mechanism exists, create a durable pending-key manifest with dependency conditions; explicitly distinguish pending documentation from installed live queue entries.

## Scientific scope: up to six missing keys, no additions

- Dataset **UTKFace 5% labels**, Plain weak-to-strong stop-gradient consistency, **ResNet-50**, seeds **0, 1, 2**, 30 epochs.
- ONLY **FRONT** and **BACK**, three paired seeds each = **at most 6 new instrumented training runs**. No DENSE, new JITTER/POWER, DINO, additional label ratios, or new methods.
- Verify as-run native UTKFace training budget **U=563** main optimizer steps/epoch and **M=29** unit-strength labeled-anchor updates/epoch (one labeled pass). `lambda_u=1`.
  - FRONT positions: `0..28`.
  - BACK positions: `534..562` (pure BACK; do NOT use `[0] + last(M-1)`).
- All sparse conditions share `K=M=29`, `omega=1` at anchor positions and 0 elsewhere, one pass through the labeled loader per epoch at anchor ordinal, identical number of optimizer updates and unlabeled objective. Compare within-seed using matching split, initialization, data/augmentation streams, original backbone/optimizer recipe and source/manifest hashes.
- Verify whether compatible **EVEN** high-resolution data already exists for each target seed. Historically UTKFace R50 EVEN high-res **seed 0** is complete; seeds 1 and 2 may belong to another active UTKFace high-res campaign, so check real artifacts/status first. **Never launch or re-launch EVEN under this FRONT/BACK task.** Report if some matching EVEN high-res reference is missing rather than silently substituting coarse pilot data. Reuse existing finished compatible waveforms wherever possible and never duplicate finished FRONT/BACK keys.

## Instrumentation and scientific guards

- Match the existing **UTKFace seed-specific fixed 32-image validation reference probe** for its available EVEN high-res counterpart: normalized-target supervised MSE, not original-unit test MAE, and never used for training or validation selection decisions. Probe identity/source hashes must be verified.
- At epochs **1, 5, 10, 20, 30**, capture actual **post-update** reference measurements on a regular **every-2-optimizer-step grid** in **both** epoch windows:
  - first 200 updates: `0..199`;
  - last 200 updates: `363..562`.
- Capture actual pre/post reference observations at supervised-containing updates where feasible. FRONT anchors lie in the first window; BACK anchors in the last window. Do not infer unmeasured interior points or treat an unlabeled-only interval as necessarily monotonic.
- Preserve reference-probe read-only guards: restore model train/eval mode, BN buffers, Python/NumPy/CPU/CUDA RNG, training loaders/generators and optimizer state. Prefer matching pre-existing focused instrumentation; validate execution-context compatibility before dispatch and honestly describe native CUDA numerical non-reproducibility.
- Run from a frozen compatible as-run Plain UTKFace source, isolated output directories and stable unique scientific keys; same 30 epochs, selected min-validation-MAE checkpoint and **exactly one guarded test**. Scientific training objective must not be changed by extra logging. Record full provenance, timestamps, per-run metrics and completion validators.
- Images: publication-ready **FRONT/EVEN/BACK** first-200 and last-200 high-resolution comparison PNG and vector PDF, plus seed-level CSV and descriptive diagnostics. Never combine original pilot performance metrics with fresh instrumented trajectories as if they were identical runs. Only compute n=3 aggregates if all three compatible seeds for each condition are truly available; differing seed probes and nondeterministic repeat variance must be disclosed.

## Non-disruptive queue execution

1. **Audit now** the actual live priority campaigns and source/artifact roots, especially the current UTKFace high-res campaign (avoid collisions), RSNA dependency and CPU/GPU host reservations. Use a unique per-key registry; no duplicate dispatch from old/superseded task files.
2. Register up to six **QUEUED_WITH_DEPENDENCY: WAIT_RSNA_FRONT_BACK_COMPLETE** keys in an **actual persistent on-server queue** if supported without taking GPU reservations, or maintain a durable waiting manifest and report clearly if that is not a runnable queue. Do not change existing queues' active worker processes.
3. When the higher-priority work is finished and GPUs are legitimately released, complete hardware-specific smoke/preflight and dispatch the eligible UTKFace FRONT/BACK jobs. Do not bypass live `flock` reservations, touch another user's processes, oversubscribe GPUs, or stop ongoing training.
4. Provide an immediate English status: audit timestamp, per-key already COMPLETE_VALID/RUNNING/QUEUED_WITH_DEPENDENCY/MISSING, actual registry path, which precise jobs must finish before dispatch, and whether anything was actually launched. Later produce actual host:GPU, trainer PID, log path, epoch, final waveform/report artifacts when the jobs have executed.
5. English only for GitHub files, reports, captions and commit messages. No manuscript modification and no unrelated experiments.

This task **adds UTKFace AFTER RSNA**; it does not replace, interrupt or reprioritize the existing RSNA task. If the RSNA run cannot safely proceed, report the blocker and hold UTKFace instead of opportunistically preempting current jobs.
