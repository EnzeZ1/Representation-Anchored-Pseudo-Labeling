# Codex execution task — Queue RSNA FRONT/BACK high-resolution runs after current SRM and UTKFace high-res

> **PRIORITY OVERRIDE (2026-12-06):** The researcher's latest instruction is to place **mass-matched DENSE-EVEN high-resolution for RSNA and UTKFace (6 keys total)** at **PRIORITY 0 for all future dispatches**, ahead of this FRONT/BACK task and any not-yet-started other training. See `tasks/CODEX_PRIORITY0_MASS_MATCHED_DENSE_EVEN_HIGHRES_RSNA_UTKFACE_20261206.md`. **Do not interrupt currently running trainers.** Preserve this task's FRONT/BACK scientific scope and downstream ordering; its older priority statements are superseded to the extent they conflict with PRIORITY 0.


## Latest researcher instruction (2026-12-05)

**Place the missing RSNA Plain FRONT/BACK high-resolution trajectories into the research queue as the NEXT priority AFTER the currently running SimRegMatch (SRM) and UTKFace high-resolution jobs.** The user explicitly says SRM and UTKFace high-res are currently being run; recheck live jobs rather than assume earlier stale audits describing SRM as queued still apply.

**Do not interrupt, preempt, stop, restart, reduce resources for, or reorder the active SRM and UTKFace high-resolution jobs.** Do not acquire GPU reservations that prevent their completion. Safe queue registration and non-disruptive preparation now; trainer dispatch **only after** those higher-priority jobs have completed or their GPU allocations have been legitimately released. This new queue ordering supersedes the earlier generic SRM > Plain 9-key plan as far as future dispatch priority is concerned; it does not alter active experiment protocols.

## Precisely authorized experiment scope — SIX keys maximum

- Dataset: **RSNA bone age, 5% labels**; method: **Plain weak-to-strong SSR**; backbone **ResNet-50**; seeds **0, 1, 2**.
- Schedules: **FRONT** and **BACK** only, **3 seeds each = 6 distinct new high-resolution 30-epoch runs maximum**. Do not add DENSE, EVEN, JITTER, POWER, DINO or additional datasets under this queue authorization.
- Native RSNA step budget: verify **U=1348** optimizer positions/epoch, **M=71** unit-strength supervised anchors/epoch, `lambda_u=1` and matching original control manifest.
  - FRONT: positions `0, 1, ..., 70`.
  - BACK: positions `1277, ..., 1347` (pure BACK; not `[0] + last 70`).
- Within each seed and between FRONT/BACK/EVENTUAL EXISTING EVEN, preserve training data split, 71 labeled batches consumed in anchor order per epoch, unlabeled batch schedule, initialization, model/optimizer/augmentation scientific settings, original data budgets, 30 epochs, validation-best checkpoint selection, guarded exactly-once test.
- **REUSE** existing RSNA/R50 **EVEN** focused high-resolution curves for seeds0/1/2; they have been reported complete. Do **not** rerun EVEN. Verify source/probe compatibility before comparisons.
- Existing FRONT/BACK final-test MAE-only controls are **not substitutes** for missing high-resolution trajectories. Reuse any genuinely complete compatible full high-resolution artifacts if they now exist; only queue truly missing scientific keys.

## High-resolution measurement protocol

Follow the previously approved detailed task `tasks/PLAIN_RSNA_FRONT_BACK_DENSE_HIGH_RES_WAVEFORMS_SEEDS012_20261204.md` **only for the FRONT/BACK subset**. All other schedules in that older task are out of scope for this new queue.

- Reference metric: `R(theta)` = normalized-target MSE on the fixed **32-image, seed-specific validation probe** used by existing RSNA R50 focused runs. Diagnostics must not feed labels into training/selection; guard BN, RNG, optimizer state, model mode and any training generators.
- Log epochs **1, 5, 10, 20, 30**, actual within-epoch optimizer step at **every 2 steps**, **BOTH** first-200 (`0..199`) and last-200 (`1148..1347`) positions. Essential: FRONT's supervised cluster is at the beginning and BACK's at the end.
- Record supervised-containing joint-step pre/post reference measurements at real anchors within windows where feasible; distinguish read-only reference observations from actual update events. A long gap is not a promise of a universal monotone excursion.
- Use matched x-grid, explicit probe/manifest/source hashes, and comparable scales when showing FRONT/EVEN/BACK; original native CUDA reruns are not necessarily exact reproductions of prior trajectories. Do not splice old MAE runs with new waveforms.

## Queue execution instructions

1. **Now**: perform a fresh read-only audit of SRM, UTKFace high-resolution, existing RSNA FRONT/BACK focused artifacts and all relevant queues. Check whether these 6 keys are already queued/running/complete under any previous plan. Never submit duplicate keys.
2. **Now**: create one isolated, durable queue/manifest for missing keys with **explicit dependency/priority: AFTER current SRM and UTKFace high-res**. Avoid actively reserving a GPU while the dependency is unsatisfied. If no safe queue mechanism exists, create a validated pending registry and report the precise commands/conditions for release; do not silently treat a GitHub task file as a live queue entry.
3. Optional **non-disruptive CPU/static preflight** on frozen source/data/probe, no GPU use and no additional training; check actual VRAM requirements before scheduling on RTX 2080 Ti, especially high-res probe overhead. GPU smoke only when a legitimately idle, released device exists after higher-priority jobs.
4. **After** the higher-priority campaigns finish/release allocations: dispatch the six or fewer missing keys on safe authorized GPUs respecting active legacy workers and reservations. Keep the older 864-key queue and other users' jobs intact; resolve reservations through verified cooperative mechanisms, never `rm` live flock files or kill active trainers.
5. On actual dispatch report host, GPU, live trainer PID, log, epoch, queue status and source/manifest hashes. Track true COMPLETE_VALID with 30 epoch records and one selected-checkpoint test. A QUEUED worker is not a running trainer.
6. Deliver independent FRONT/BACK traces for seeds 0/1/2, plus comparison with **existing EVEN**. Prefer high-resolution **first-200 and last-200** PNG/vector PDFs for each seed and a clearly labeled cross-seed summary when comparable. Preserve detailed read-only evidence and validation guard records.

## Required immediate reply from Codex

Write an English status report with:
- Audit time and the **current** SRM and UTKFace high-res progress (these are the priority blockers/dependencies).
- FRONT/BACK six-key table: COMPLETE_VALID / RUNNING / **QUEUED_WITH_DEPENDENCY** / MISSING / BLOCKED, with queue registry file path.
- Confirm **no RSNA FRONT/BACK trainers started ahead of SRM and UTKFace**.
- Verify the plan includes **no DENSE** (separate research approval required if requested later).
- If only documented task is written but no queue/registry was installed, say so explicitly.

All GitHub tasks, logs, reports, commits and any created artifacts must be in **English**. Do not modify the manuscript, existing runs, saved metrics or original figures.
