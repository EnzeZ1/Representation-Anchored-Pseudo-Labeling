# Codex execution task — PRIORITY 0: mass-matched DENSE-EVEN high-resolution on RSNA and UTKFace

**Latest researcher authorization (2026-12-06). This instruction OVERRIDES previous FUTURE-DISPATCH priorities.**

## Objective and non-negotiable priority

The researcher wants **DENSE-EVEN**, i.e. **every optimizer step contains a small nonzero direct supervised loss**, with **exactly the same nominal cumulative supervised coefficient budget** as the sparse EVEN / FRONT / BACK / JITTER / POWER schedules. The point is to measure whether **more frequent but weaker** correction changes high-resolution optimization dynamics and test outcomes under matched coefficient mass.

This is **NOT** unit-coefficient full-density +Interaction (`omega=1` each step); that would spend a larger nominal budget and would be an invalid comparator.

**Set this as PRIORITY 0, the highest priority for ALL NEW training launches/dispatches**, ahead of remaining/new SRM, RSNA FRONT/BACK high-resolution, UTKFace FRONT/BACK high-resolution and legacy broad placement queue. If there are already RUNNING trainers, **DO NOT terminate, preempt, pause, kill, corrupt, or reduce their allocations**. Honor ownership, supported GPU reservations and live queues. Prepare/register this task immediately; launch available scientific keys as soon as a genuinely idle, authorized and compatible GPU is safely available. Update the actual on-server dispatch registry/priority atomically using its supported mechanism, not just this markdown document. If an installed queue cannot be reprioritized safely, report exact blocker and keep new keys in a durable READY/PENDING queue. Avoid job starvation or resource monopolization by idle lock holders; use only verified, cooperative relinquishment.

## Authorized scientific matrix (maximum SIX high-resolution runs)

- **Method**: Plain weak-to-strong SSR with the native frozen as-run code and no change to pseudo-label construction; **Backbone**: ResNet-50; **Label regime**: 5%; **Seeds**: 0, 1, 2; **Training**: 30 epochs.
- **RSNA Bone Age**: Verify `U=1348` optimizer steps/epoch and sparse EVEN reference `M=71` unit-strength anchors/epoch; DENSE-EVEN weights `omega_t = M/U = 71/1348 ~ 0.0526706231454` at **EVERY** step; total per-epoch coefficient mass = 71. Keep `lambda_u=1` as native Plain RSNA.
- **UTKFace**: Verify `U=563` optimizer steps/epoch and sparse EVEN reference `M=29` unit-strength anchors/epoch; DENSE-EVEN weights `omega_t = M/U = 29/563 ~ 0.0515097690941` at **EVERY** step; total per-epoch coefficient mass = 29. Keep native Plain UTKFace `lambda_u` and optimizer settings.
- Actual `U,M` MUST be verified from the frozen run manifests and compatible EVEN reference schedules before launching. Stop/report any mismatch instead of silently altering budgets.
- Define `L_t = lambda_u*L_u + (M/U)*L_s` at every step. Compare ONLY to budget-matched **sparse, unit-strength** schedules. Do not confuse the small per-step coefficient with sparse anchor occurrence: DENSE-EVEN is dense in frequency and weak in coefficient strength.
- Exactly 6 distinct intended scientific keys: 2 datasets × 1 DENSE-EVEN schedule × 3 seeds. **Reuse** any already COMPLETE_VALID compatible every-two-step high-resolution DENSE-EVEN keys: the old RSNA detailed task `tasks/PLAIN_RSNA_FRONT_BACK_DENSE_HIGH_RES_WAVEFORMS_SEEDS012_20261204.md` may have spawned such runs; a standard final-MAE-only DENSE control is not a high-resolution run. Do not launch duplicates.

## Controlled scientific protocol

1. **Fresh audit** live RSNA, UTKFace, SRM and old FRONT/BACK statuses; existing DENSE-EVEN waveforms; GPU queue ownership; prior computed EVEN/JITTER/POWER and FRONT/BACK waveforms. Explicitly check old RSNA nine-key plan so DENSE-EVEN is a **single shared scientific key**, not a duplicated experiment.
2. Keep data splits, native 30-epoch training/validation/test protocol, initialization per seed, unlabeled samples/order, augmentation/view routing, scheduler and optimizer, gradient clipping, batch sizes, student BN/mode, label normalization and Plain pseudo-target logic unchanged. Isolate additional validation-probe instrumentation so it cannot modify training state or RNG stream. Audit source/manifest/probe hashes against each dataset's existing high-res EVEN runs; note any unavoidable labeled-stream differences.
3. Per-step DENSE-EVEN label exposure is **higher** than sparse EVEN, despite matching coefficient mass. Keep a deterministic documented labeled loader/recycling order and report actual labeled-batch forwards, sample exposure, optimizer updates, nominal coefficient sums, and any BN effects. **Do not claim matched labeled exposure** (or identical gradient sums / compute) for DENSE-EVEN vs sparse schedules. The matched budget is the **nominal supervised-loss coefficient sum only**. Do not add extra optimizer steps or additional labeled forward beyond the intended every-step direct-supervision path.
4. Keep one native validation-best checkpoint, test exactly once from selected checkpoint with guards. No test-informed tuning; probe is fixed, seed-specific validation data and never a training input or criterion for selecting the final checkpoint. Reports must clearly separate fixed-probe normalized MSE from full-validation MAE and test MAE.
5. **Read-only high-resolution diagnostics:** fixed 32-image seed-specific validation probe matched to existing dataset/high-res EVEN runs. Actual post-update normalized-target reference MSE at **every two optimizer steps** on epochs **1, 5, 10, 20, 30**, in **both** first 200 and last 200 optimizer steps:
   - RSNA: first `0..199`, last `1148..1347`;
   - UTKFace: first `0..199`, last `363..562`.
   Record actual optimizer positions and real post-update values; no smoothing/fabricated interpolation. All DENSE-EVEN steps include anchors: do not clutter plots with a marker at every step. If collecting pre/post anchor losses, sample a declared subset of real steps and label it honestly. Preserve optimizer, RNG, model train/eval state and BN buffers.
6. Reuse compatible existing sparse EVEN high-res trajectories, and when available JITTER/POWER and FRONT/BACK data, rather than rerunning them. For each dataset, output individual seed comparison waveforms, matched first/last 200-step figures for DENSE-EVEN vs EVEN (and additional compatible schedules where possible), and a 3-seed aligned-grid **mean ± sample SD** with n explicitly shown. Probe sets can vary across seeds; averaging is within the same seed-aligned protocol, not pretending the exact examples are shared across seeds.
7. Save publication-quality vector PDF and legible PNG plots, raw CSV/NPZ measured trajectories and provenance, a compact seed-level test MAE table and report comparing **DENSE-EVEN vs sparse EVEN** (and other verified schedules). Separate newly instrumented outcomes from prior pilot MAE-only runs: do not pool or silently equate their checkpoints/optimization traces. Do not overclaim that DENSE-EVEN must outperform EVEN or that Theorem 1 predicts arbitrary weight changes; the theorem analyzes unit-strength anchors.

## Priority reconciliation with existing tasks

- This task **reinstates and elevates DENSE-EVEN high-res on RSNA** from the older multi-arm plan; **UTKFace DENSE-EVEN** is newly added.
- Existing RSNA FRONT/BACK high-res instruction: `tasks/CODEX_QUEUE_RSNA_FRONT_BACK_HIGHRES_AFTER_SRM_UTKFACE_20261205.md` — still authorized but **below priority 0** for new dispatches.
- Existing UTKFace FRONT/BACK high-res instruction: `tasks/CODEX_QUEUE_UTKFACE_FRONT_BACK_HIGHRES_AFTER_RSNA_20261205.md` — still authorized and **after RSNA FRONT/BACK**, also below priority 0.
- Corrected SimRegMatch task remains scientifically authorized and currently RUNNING keys remain untouched. **For any as-yet-unstarted trainer**, priority 0 Dense-EVEN should be dispatched ahead of it once safe capacity exists.
- Do not alter existing training artifacts, manuscripts, results, previously launched jobs, or scientific definitions in any queued campaign. This supersedes earlier *priority and DENSE exclusion* language only, not their FRONT/BACK design.

## Required execution and immediate report

1. Report timestamp (America/Chicago), all six per-key statuses: `COMPLETE_VALID`, `RUNNING`, `QUEUED_PRIORITY_0`, `BLOCKED` or `MISSING`; identify the ACTUAL scheduler registry/manifest path and dependency, and separate GitHub instruction committed from real on-server registration.
2. Reprioritize on-server pending registry with supported mechanics and dispatch only on truly available, authorized GPU resources after scientific/smoke checks. **No live job preemption.** Report actual host, GPU, PID, logs, epoch progress for launched jobs.
3. On completion produce exact file paths for source, manifest, traces, PDF/PNG, CSV, n=3 summary, validation/test outcomes, and methodological limitations. No fabricated success/status or replacement with coarse logging.
4. Keep all GitHub/report/task content **in English**.
