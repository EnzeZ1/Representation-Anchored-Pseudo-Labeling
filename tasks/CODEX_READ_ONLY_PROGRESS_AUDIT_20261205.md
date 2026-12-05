# Codex read-only progress audit — 2026-12-05

**Request:** Check the **actual live status** of ongoing Paper 1 pseudo-labeling experiments on the research GPU hosts. This is STATUS ONLY: do not start, stop, kill, resume, reprioritize, or modify any training jobs, queues, datasets, files, metrics, configs, source, or Git branches. Do not launch tests or experiment runs. Do not infer status from task markdown or stale historical messages.

## Current authoritative work to audit

1. **RSNA 5% SimRegMatch native coefficient placement, 12 keys**: FRONT/EVEN/BACK/coefficient-mass-matched DENSE × seeds 0/1/2, R50, 30 epochs. Superseding task: `tasks/THREE_METHOD_RSNA_PLACEMENT_CONFIRMATION_SIMREGMATCH_QUEUE_20261204.md`. Last server report said 12 keys queued and ZERO trainers started because 24 GPUs were reserved. Verify current queue, dispatch, GPU PIDs, epoch progress, completion, logs, and whether the 12 distinct keys satisfy preflight/compatibility. Native RSNA target U=673, M=35, dense omega=35/673 as last reported; verify exact as-run source. Ignore cancelled prior extra-labeled-forward designs; do not treat old 9 incompatible runs as matches. Known status script: `/nobackup/enzez/srm_rsna_native_coefficient_20261204/ops/status.py`, report `/nobackup/enzez/srm_rsna_native_coefficient_20261204/QUEUE_REPORT.md`.

2. **Plain RSNA R50 FRONT/BACK/mass-matched DENSE high-resolution waveform jobs, up to 9 keys**: three schedules × seeds 0/1/2. Superseding task: `tasks/PLAIN_RSNA_FRONT_BACK_DENSE_HIGH_RES_WAVEFORMS_SEEDS012_20261204.md`. Inspect actual progress and availability of high-resolution waveforms at epochs 1/5/10/20/30 on both first-200 and last-200 windows; exact probe/manifest; PNG/PDF/CSV and 3-seed aggregation status. Existing EVEN high-resolution curves should be **reused, not rerun**. Do not mistake ordinary final-MAE controls for completed high-res recordings.

3. **Older focused gap-shape high-resolution RSNA R50 seed1/2 jobs**: last historical status ~14/20 complete, 6 ongoing across schedules before the new tasks, but now may have finished. Audit actual run manifests under known project roots including `/nobackup/enzez/gap_shape_part_a_focused_20261202/` and related cross-seed campaigns. Avoid double-counting runs also used as EVEN baseline. Do not rerun any existing complete key.

4. **Previously completed context (validation only, no reruns):** 60/60 Plain UTKFace + RSNA EVEN/JITTER8/JITTER16/POWER_FRONT/POWER_BACK pilot runs `COMPLETE_VALID` per last audit; UCVME RSNA R50 four-arm support controls complete; Plain original fixed-budget placement and mass-matched dense test metrics completed. Check artifact validity only if necessary to report regressions. No new jobs.

## Audit method and output

- Inspect gpu01–gpu04 and any actual current scheduler queues/processes accessible through authorized login; timestamps in **America/Chicago**. Classify each key **COMPLETE_VALID / RUNNING / QUEUED / BLOCKED / FAILED / MISSING / INCOMPATIBLE** only on actual logs, process state and artifacts. Dead PIDs or nonzero log length are not proof of completion.
- Provide a compact **per-campaign** table: expected, complete-valid, running, queued, failed, blocked, missing, plus latest epoch and last log update. Then give a **per-running-job** table: host, GPU, PID, schedule, seed, epoch/30, log path, elapsed time if available.
- For completed jobs: test MAE and R² (when genuinely finalized), exact output/report path, available waveforms, and missing figure/report panels. Keep campaigns and coefficient budgets distinct; do not pool incompatible pilot, replay, or SimRegMatch protocols. `COMPLETE_VALID` requires real 30-epoch run plus manifest and guarded final test, not merely a final line in output.
- Summarize GPU reservations/free capacity and queue dependencies, but **do not change** them.
- Highlight precisely what is blocking the next Paper 1 analysis deliverables. If a host/queue is inaccessible, state UNKNOWN rather than guessing.
- Respond to researcher in **Chinese**, concise, with actual checked timestamp. No code changes or new experiments.

Repository: `EnzeZ1/Representation-Anchored-Pseudo-Labeling`, branch `experiments/supervision-gap-shapes-pilot-20261202`.
