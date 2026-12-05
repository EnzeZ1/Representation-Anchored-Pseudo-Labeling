# Codex task — RSNA Plain SSR high-resolution waveforms: FRONT / BACK / mass-matched DENSE vs existing EVEN (3 seeds)

**Researcher's definitive clarification (2026-12-04):** This is a **high-resolution waveform instrumentation and comparison task**, **NOT** a new standard final-MAE-only FRONT/EVEN/BACK/DENSE benchmark, **NOT SimRegMatch**. We already have EVEN high-resolution trajectories and do **not** want to rerun EVEN. Add high-resolution measurements **only for FRONT, BACK and mass-matched DENSE**, RSNA Bone Age **5% labels**, **ResNet-50**, **seeds 0,1,2**. Compare with the already saved EVEN curves in the same visual format. Old task `PLAIN_RSNA_FRONT_EVEN_BACK_MASS_MATCHED_DENSE_3SEEDS_20261204.md` is superseded.

## First: audit/reuse; no accidental duplicate runs

- Audit current host-local runs and whether any prior erroneous SimRegMatch or Plain MAE-only tasks were actually started. Report PIDs/status if active, do not kill active processes without researcher approval; prevent new dispatches from superseded tasks.
- Verify existing **RSNA/R50 EVEN high-resolution waveforms seeds 0–2** and their exact source/probe/manifest/protocol: earlier focused `/nobackup/enzez/gap_shape_part_a_focused_20261202/` and later cross-seed focused campaigns (the prior progress report listed a RSNA/R50 EVEN seed2 process on gpu04). Find all true complete waveform artifacts; inspect the last run status independently. **Never launch another EVEN run.** If a requested seed's EVEN waveform is genuinely missing, report the missing panel/seed instead of silently launching or substituting coarse data.
- Check if RSNA/R50 FRONT/BACK/DENSE already have **equivalent every-two-step (or finer) saved reference waveforms**. Earlier FRONT/BACK placement runs and mass-matched DENSE have test metrics but may lack within-gap waveform points. Reuse compatible high-res artifacts, **do not treat ordinary `history.csv` or sparse anchor events as high-res waveform**.
- Inspect frozen *as-run* Plain SSR source, probe hash, model, optimizer and batch-stream details. The archived `essential_code/shared` sources are deduplicated across profiles, NOT one executable merged project. Use original server worktrees and exact RSNA source/protocol.

## Requested 4-condition figure / experiment

Baseline already exists:
- EVEN: `U=1348` main optimizer steps, `M=71` supervised-containing anchor steps / epoch; at these steps `omega=1`, otherwise 0.

Add (up to **3 conditions × 3 seeds = 9 new focused 30-epoch runs**, only when high-res artifacts do not already exist):
- **FRONT:** `t=0,..,M-1` direct supervised anchors, coefficient 1.
- **BACK:** `t=U-M,..,U-1` direct supervised anchors, coefficient 1. **Pure BACK**; do NOT use the historical alternative `[0]+last(M-1)` without explicit researcher decision.
- **DENSE coefficient-mass matched:** direct supervised loss at every main step, coefficient `omega=M/U=71/1348≈0.052670623`. Not the tuned dense alpha=1 or .25.

Shared loss:
```
L_t = L_u(Plain weak-to-strong detached pseudo-target) + omega_t * L_s
lambda_u = 1
sum_t omega_t = M = 71   # per epoch
```
Verify real `U,M` and source definitions from frozen RSNA manifest; if different, stop rather than assuming numbers.

**Budget caveat:** B=71 is **coefficient-mass** matching only, not labeled-batch/sample exposure matching. DENSE has direct labeled loss each step, necessarily more labeled uses and additional labeled forwards/BN side effects. Precisely log per-condition counts, actual optimizer steps, labeled batches, and per-epoch coefficient sum. Do not claim across-condition fixed labeled exposure for dense versus sparse. Within sparse FRONT/EVEN/BACK, match M labeled batches, one labeled pass, ordered by anchor ordinal; across dense, use a documented reproducible repeated labeled stream.

Keep all other aspects of Plain SSR unchanged: true unlabeled objective, augmentations, model, SGD/Adam variant, scheduler, main step count, data/test split, student BN mode, initial weights, seed, RNG streams, 30 epochs, validation-only checkpoint selection (native once), and exactly once final test. Do not insert extra optimizer updates when an anchor occurs. Do not change old source or finished runs; isolate new training + data. Verify same per-seed probe hashes and baseline input streams as prior high-resolution EVEN where feasible. Given observed native CUDA nondeterminism, explicitly measure historical numerical mismatches rather than asserting bitwise equality.

## High-resolution observation protocol: match the earlier waveforms

- Fixed **32-image seed-specific RSNA validation probe**, same transform, scaler and evaluation mode as existing EVEN waveforms. Diagnostics read-only with state/RNG/BN guards; NEVER train or choose a schedule using the validation probe.
- Measure `R(theta)=mean[(f_theta(x)-z)^2]` on **actual model states** at epochs **1,5,10,20,30**; record on a fixed regular grid of local optimizer positions **every 2 updates** and actual supervised anchor pre/post on the zoomed windows. X is **actual local optimizer step** (`0..1347`), not anchor ordinal. Record real post-update values; explicitly distinguish each anchor's pre/post measurement.
- **Crucial for FRONT/BACK:** The earlier plots show only **steps 0–199**. FRONT's supervised cluster lies in first 71 steps; **BACK's only anchors are in last 71 steps**, so a first-200-only figure would falsely make BACK look like it has no anchors. Record and plot **both first-200 window (steps 0–199) AND last-200 window (steps 1148–1347)** at the same epochs. Optionally show a very sparse whole-epoch overview to locate clusters/long gaps, without claiming unobserved interiors are measured. Don't change actual training or anchor positions to make plots prettier.
- **For DENSE there is an anchor at every step.** A literal marker/vertical line at every step is potentially unreadable and every-step pre/post probe evaluation costly. Keep comparable real post-update samples at every 2 steps, and record anchor pre/post at explicitly declared sampled points (prefer all even-index anchor steps; optionally finer if affordable) rather than inventing individual correction values. Label the sampling subset and do not imply complete-anchor measurement coverage when downsampling.
- To compare fluctuation and settling-level claims: calculate actual **observed post-update mean/median** on the shared regular grid (not mixed pre/post event average), temporal SD/IQR, p95 absolute R and **anchor-relative positive excursion**, where enough true bounded-anchor data exist. Separate "baseline level" vs "excursion above previous anchor". For BACK, first-200 has no anchor in that epoch: the previous anchor is in preceding epoch; use actual recorded cross-epoch post-anchor state when available, otherwise mark anchor-relative excursion unavailable. Do not set it to zero.
- Visuals must use shared y-scale within the same epoch/window across schedules; differing epoch scaling allowed with labels, and extreme spikes must not be silently clipped. No smoothing or invented gap interior interpolation.

## Outputs / figures

Produce a legible comparison with **four rows**: `FRONT, EVEN (reused), BACK, DENSE`, and **five columns**: epochs 1/5/10/20/30. Prefer:
1. **RSNA first-200 steps** high-resolution reference waveform 4×5 PNG + vector PDF;
2. **RSNA last-200 steps** high-resolution reference waveform 4×5 PNG + vector PDF;
3. **Three-seed mean ± sample SD** (n=3) on exact **shared regular optimizer-step grid** across the four conditions, separately for first/last window, with actual shared x-coordinates; and representative individual seed plots (n=1) to reveal spikes that cross-seed averaging can smear. Existing EVEN high-resolution cannot be replaced by original pilot's anchor-only values.
4. Compact CSV / report with early/late observed levels, fluctuation amplitudes, correction at anchors, excursion tail statistics, per-seed curves, plus verified source and probe/checkpoint provenance.

Use existing mean/SD only when all seeds are actually available; mark missing n. Don't merge old original pilot runs' endpoint measurements with newly instrumented dense waveforms to make synthetic fine-grained data.

## Execution and reporting

1. **Preflight** cross-method and same-method input/stream equality; source/protocol/probe compatibility, actual artifact availability; report which of 9 FRONT/BACK/DENSE keys require new high-resolution 30-epoch replays. Replays are necessary only when intermediate model states were not saved.
2. If matched preflight/smoke passes and GPUs are authorized/idle, run only missing high-res conditions (max 9 runs) on available owned/authorized GPU resources without disrupting others; record GPUs/PIDs/logs, maintain finite loss checks. If a compatibility obstacle is found, return a concrete short obstacle report instead of silently altering method/loss/split to proceed.
3. Final report must separate **completed vs still running** status, never claim future outputs already exist. Save new plots and CSV under new timestamped directory; keep sources, logs, and validation-selected test output with exactly-once guards. The test MAE is a secondary integrity result only; **primary deliverable is the waveforms**, not a rerun of the old placement benchmark.
4. No SimRegMatch, UCVME, DINO, UTKFace, additional jitter/power schedules, extra α sweep or new seeds outside 0–2.

**This task supersedes earlier mistaken task instructions. If the user asks to stop, follow the user's live request; do not preserve or expand an older objective over this latest explicit scope.**
