# Codex execution task — Safe GPU rescheduling and dispatch for Paper 1 (2026-12-05)

## Authorization and objective

The researcher explicitly authorizes **safe reallocation of idle GPU capacity and rescheduling of the user's own queued training jobs** to make progress on the already-approved Paper 1 experiments. Execute on the actual research hosts; do not merely write a plan. **Do not interrupt any live training jobs, root-owned services, or another user's processes.** Do not destroy old queues, locks, checkpoints, outputs or attempts. Use English in any GitHub comments, files, commits, and reports.

This task supersedes only older *dispatch priority* decisions for future jobs. It **does not change scientific protocols**, and does not authorize unrelated experimental expansion.

Primary source of last verified status: `tasks/CODEX_READ_ONLY_PROGRESS_AUDIT_20261205.md` and the researcher-supplied server report dated **2026-12-05 10:23 CST**. Treat these as historical and re-check **live** status before making any scheduling decision.

## What is already done (do not rerun)

- 60/60 Plain EVEN/JITTER8/JITTER16/POWER_FRONT/POWER_BACK pilot runs, 20/20 focused high-resolution runs, 12/12 Plain fixed-budget and 12/12 UCVME supporting controls are COMPLETE_VALID.
- The existing EVEN high-resolution RSNA R50 seed0/1/2 curves must be **reused** and never relaunched.
- Nine previous SimRegMatch extra-labeled-forward runs are **scientifically incompatible** with the corrected native-coefficient design; do not count or rerun them as approved new keys.

## Required priority and GPU capacity

**Priority A — corrected native SimRegMatch:** 12 keys RSNA 5% R50, 4 schedules (FRONT, EVEN, BACK, coefficient-mass-matched DENSE) × seeds0/1/2, 30 epochs. This campaign was QUEUED, **0 TRAINERS STARTED** at the last audit due to reserved device locks. Exact approved protocol: `tasks/THREE_METHOD_RSNA_PLACEMENT_CONFIRMATION_SIMREGMATCH_QUEUE_20261204.md`; native `U=673, M=35, B=35, omega_dense=35/673`. Reuse same native labeled calibration forward at every step; modify only the direct-supervised loss coefficient, not the calibration or label/forward stream. Need actual per-host GPU parity/smoke before formal dispatch. See `/nobackup/enzez/srm_rsna_native_coefficient_20261204/ops/status.py` and `queue/state.json`.

**Priority B — Plain high-resolution FRONT/BACK/DENSE extension:** Explicitly reauthorize scheduling **up to 9 MISSING keys** (3 schedules × seeds0/1/2) from `tasks/PLAIN_RSNA_FRONT_BACK_DENSE_HIGH_RES_WAVEFORMS_SEEDS012_20261204.md`; they were previously `SUPERSEDED_BEFORE_LAUNCH` and are **not** already queued. Their primary deliverable is high-resolution reference-loss observations in BOTH first-200 and last-200 optimizer-step windows at epochs1/5/10/20/30, every two steps, matching the saved fixed-probe protocol. FRONT/BACK have sparse coefficients 1 with `U=1348, M=71`; DENSE uses mass-matched coefficient `71/1348`; fixed `lambda_u=1`. Do not substitute ordinary MAE-only runs or run EVEN again. Build/activate an isolated scientifically compatible dispatch registry only after preflight; prevent duplicates. In this new task, the researcher explicitly restores authorization for this specific 9-key high-resolution extension; older superseded or incompatible tasks remain superseded.

**Priority C — old broad 864-key placement campaign:** Preserve running trainers and results but **defer new future dispatches** on GPU capacity needed by A/B. After A and B are dispatched or finish, restore/continue older queue dispatch safely. No new configurations beyond prior scientific authorization. If old queue cannot be safely paused without terminating a live trainer, do not force it; report the blocker.

## Concrete scheduling instructions

1. **Fresh audit of all hosts (gpu01–gpu04, plus any authorized accessible GPU hosts),** including GPU model, free VRAM, actual owner, PID liveness, active training subprocesses, per-device reservation/lock ownership, legacy queue state, corrected SRM queue, and Plain high-res queue/artifacts. Include time in America/Chicago. Do not rely on 10:23 CST status as current. Last report: gpu01 GPU 0,1,2,3,4,6,7 physically idle but old per-device reservation locks remain; gpu01 GPU5 runs a live MT trainer; gpu02 and gpu04 fully occupied, gpu03 has root-owned services. Reverify all.

2. **Free only legitimately reassignable idle capacity.** On gpu01, inspect old workers and locks to distinguish *device reservation with no active trainer* from real running processes. If reservation belongs to the user's own legacy dispatcher and safely supports a pause/quiesce/relinquish operation, stop **future launches only** on those idle slots, checkpoint/snapshot queue/worker/lock state, release reservations with the supported mechanism, and hand the capacity to A/B. A stale lock may be released only after positively verifying its owner process is dead and that releasing it cannot conflict with an active dispatcher. Never blindly `rm` locks or kill PIDs to recover a GPU; avoid race conditions and simultaneous dispatch from two queues. If no safe coordination mechanism exists, report and leave the lock untouched.

3. **Fit jobs to hardware after actual GPU smoke:** corrected SRM may fit 2080 Ti, but **do not assume**; Plain high-res previously ran on A40-class hardware, so check actual VRAM and probe overhead before assigning to a 2080 Ti. Consider newly freed gpu04 A40 slots as existing Plain IMDB trainers finish. Do not use gpu03 root services or devices owned by others. Choose device and concurrency based on the measured per-job memory; serialize/queue excess keys. No oversubscription.

4. **Drain ready work, not GPU time.** Once SRM per-host GPU parity/smokes pass, launch eligible QUEUED keys on truly available authorized slots, matching each key once. Prepare and smoke Plain high-res so those jobs can start as suitable slots open. Prioritize A then B, but do not leave a compatible GPU idle when A is temporarily blocked and B is ready. Keep the old queue paused only for the necessary device/time window; restore automatically/explicitly after A/B clear. Preserve each experiment's exact source/protocol, seed-pairing, target scaling, split, normalization, augmentation, optimizer, gradient/BN behavior, 30-epoch checkpoint selection, and exactly-once final test.

5. **Do not confuse queue status with training.** Report distinct QUEUED, RUNNING (with live trainer PID/GPU/log/epoch), COMPLETE_VALID, FAILED, BLOCKED, MISSING, and INCOMPATIBLE counts. Check disk I/O and memory before dispatch. Failed launch should not silently retry with changed batch sizes, formulas, or profiles. Respect compute authorization and access controls.

6. **CPU-only analysis may run independently:** assemble a scientifically correct **RSNA R50 three-seed high-resolution joint figure/report from the existing 15 focused runs**, provided the 32-image reference probe is matched within seed. Align on actual optimizer-step grid; avoid averaging across different per-seed probes as if they were a single common probe and avoid interpreting jitter anchor ordinal as optimizer time. Label all reuse and mismatches. This is secondary to safe scheduling and must not block trainer dispatch.

## Deliverables and communication

**First report immediately after fresh audit and dispatch attempt**, in **English** on disk/GitHub and a compact Chinese summary for the researcher when directly responding in chat:
- time CST; live GPU capacity and reservation decisions (what was paused and how, if any);
- for corrected SRM: count COMPLETE_VALID/RUNNING/QUEUED/BLOCKED, assigned host:GPU, PIDs, per-run logs and latest epoch;
- for Plain high-res: status of up to 9 new keys, whether installed/queued/launched, first/last-window coverage;
- old 864-key running jobs left untouched, plus count of legacy queue workers paused and how they'll be restored;
- exact safety blockers instead of claims of dispatch when no trainers were launched.

**Then** monitor on-host until the dispatch lifecycle is safely established, using existing status mechanisms. Save a short final execution report with real commands/actions, ownership safeguards, source/manifest evidence, and validation details. No completion claims without COMPLETE_VALID artifacts; no fabricated deadlines or performance expectations. Never say GPU jobs were dispatched unless PIDs and per-key run paths show that they actually started.
