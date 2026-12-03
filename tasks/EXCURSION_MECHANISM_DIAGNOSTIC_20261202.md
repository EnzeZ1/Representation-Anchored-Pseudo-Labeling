# Codex task — identify how reference-loss excursions actually arise

**Researcher authorization (2026-12-02):** "你叫codex跑跑看看" — investigate whether excursions are gradual accumulation across unlabeled-only steps, rare disruptive steps, or artifacts of specific probe examples / model state. You may run a **small, isolated and necessary diagnostic/replay** after using existing measurements, but **do not start a new multi-seed, multi-schedule campaign** and do not touch active/finished experiment processes or change the original experiment artifacts.

## Main scientific question
For Plain SSR, unlabeled-only updates optimize consistency loss `L_u` but can increase the **fixed 32-image supervised-reference normalized MSE** `R(theta)`. Our RSNA/R50 pilot showed large early probe excursions, especially JITTER-16 seed 2 epoch 1 (recorded maximum **50.179449**, anchor index 5, local step **117**, per prior read-only audit); matched EVEN had smaller observed excursions. Identify **what creates these peaks**, not why a schedule has lower best-checkpoint test MAE.

Distinguish:
1. **Gradual accumulation** across many unlabeled-only updates vs **isolated one/few large jumps** (even if adjacent anchor points visually form a wave).
2. **Update-direction/gradient conflict** with supervised reference risk vs unusually large parameter update / curvature / optimizer behavior.
3. **Outlier probe images** driving squared error vs broad degradation across all 32 samples.
4. **BatchNorm state / evaluation-mode effects** vs changed trainable parameters. Note that `with torch.no_grad(): pseudo = model(x_weak)` does NOT freeze BN running-statistic updates when `model.train()`. Verify actual *as-run* training and diagnostic source before asserting BN relevance. Existing canonical source is only a historical reference, not an assumed exact copy of frozen pilot code.

## Work order: minimum cost first
### Phase 0 — audit recent outputs and provenance
- The original 60-run pilot was confirmed COMPLETE_VALID in prior status audit (at Dec 2 21:37 CST). Focused 4-run high-res follow-up root: `/nobackup/enzez/gap_shape_part_a_focused_20261202/` (UTKFace/R50 seed0 EVEN/JITTER16 completed; RSNA/R50 seed0 EVEN/JITTER16 were running at 21:39 CST). **Recheck statuses now** from owner-host records; do not trust stale central queue.
- Read `waveform.csv` for completed focused runs plus `reference_events.csv`, `anchor_drift.csv`, `reference_probe.json`, `config.json`, `history.csv` under `/nobackup/enzez/gap_shape_drift_pilot_20261202/attempts/<dataset>__resnet50__<schedule>__seed_<seed>/attempt_1/run/`.
- Inspect original frozen source at `/nobackup/enzez/gap_shape_drift_pilot_20261202/source/gap_pilot/` and focused source to identify exact timing of pre/post/probe evaluation, Adam optimizer, gradient clipping, BatchNorm update mode, optimizer-step indexing, and weak/strong forward passes.
- Confirm exact reference probe identity and target normalization. Compare same seed/same dataset across schedules; avoid cross-seed per-example comparisons unless aligned.

### Phase 1 — read-only analyses from *actual measured* high-resolution points
For completed focused runs, produce a **step-aligned per-step or every-2-step** plot within the existing 200-step windows for epochs 1,5,10,20,30, with supervised anchors marked and actual within-gap measurements shown (no invented interpolation). Compare EVEN vs JITTER16 within the same dataset and seed. If the measurement cadence is every 2 steps, clearly label it as 2-step sampling, not every optimizer step.
- Detect episode-wise excursions relative to the previous anchor's **post-anchor reference loss**. Per gap, report observed max R, increase over baseline, time since last anchor, and rise/fall pattern; note if peak lies between measured points so unobserved exact maximum remains unknown.
- For each observed large excursion, report **largest observed consecutive difference** and fraction of observed total upward change due to top 1 / top 3 positive jumps, distinguishing gradual from burst-like behavior. Add gap-length strata and spike local step & seed.
- Crucially, because anchor-index averaging blurs asynchronously timed spikes, prefer **individual trajectories**, and summarize across seeds only where measurements are genuinely comparable.
- Produce one concise figure and a CSV with exact measurement timestamps and event types. Compare early and late stages.

### Phase 2 — targeted spike investigation, only if existing data cannot resolve mechanism
The most extreme documented original event is RSNA/R50/JITTER16/**seed2**, **epoch1**, near local step117, peak reference MSE 50.179449. The prior high-res runs were **seed0**, so they may not capture this particular spike.

**First check if the exact state/update around this peak is already retained** in any checkpoint, waveform, optimizer record, or read-only saved array. If yes use that without replay. If it is not, and you can safely reproduce the exact original pilot training through epoch1 under an isolated diagnostic copy, a **single short seed2/JITTER16 replay through epoch1 only** is permitted, optionally one matched seed2/EVEN replay if scientifically necessary for comparison. No 30-epoch reruns, no other backbones/schedules/seeds.

Replay requirements:
- Validate frozen source/config/checksums, seed, data order, augmentations, initial model weights, optimizer state, probe/scaler, and anchor positions against original logs; ensure original epoch1 anchor-reference MSE and recorded peak can be reproduced to meaningful numerical tolerance **before** any mechanism attribution. If it cannot reproduce, mark it exploratory; do not pretend to diagnose original trajectory.
- In a narrow window around event (ideally local steps ~85–140, or adjust after checking actual neighboring anchors), record **probe R after every optimizer step**, including before and after every anchor; also log `L_u`, `L_s` when an anchor occurs, step LR, gradient norm, parameter update norm, BN buffer deltas, and exact anchor flags. Avoid test data, validation-based policy decisions, and new checkpoint selection.
- Save **per-image normalized squared errors** for the same fixed 32-image probe at baseline, preceding state, peak, and subsequent correction to see if MSE spikes are due to one/few samples.
- Use read-only diagnostics / snapshots / cloned model states for analysis. Extra evaluations must not perturb training RNG, BN buffers, optimizer state or future sample/augmentation stream; if needed, save and restore RNG and `state_dict`, and prove state hashes before/after probes. Keep all logs in a **new, isolated** directory.
- If feasible, at only 1–3 spike steps measure actual `Delta theta`, reference gradient `g_R`, and their inner product `g_R^T Delta theta`. Compare to observed `Delta R`, reporting Taylor residual and optimizer/BN effects. Actual Adam update direction matters; do not equate it to raw `-eta * grad L_u`.
- If BN buffers are updated by training forwards, decompose by evaluating the same probe under four combinations of pre/post parameter state and pre/post BN buffer state: `R(theta_pre,b_pre)`, `R(theta_pre,b_post)`, `R(theta_post,b_pre)`, `R(theta_post,b_post)`. Use eval mode with controlled state snapshots and handle interactions; never claim strict additive causality where cross terms are nonzero. Include safeguards against dropout or probe-evaluation effects.
- Check whether the peak comes from an **unlabeled-only step, an anchor step, or an eval/BN side effect**. Interpret appropriately; earlier labels called excursions between anchors but the observed max can be pre-anchor and is not necessarily the exact within-gap max.

### Scope and interpretation limits
- Previous report: RSNA/R50 seed2 JITTER16 epoch1: **peak 50.179449 at anchor 5 / local step117**; JITTER8 seed2 peak 39.458802 at anchor36 / step666; EVEN seed2 peak 7.936577 at anchor2 / step28. Use these as *targets to independently verify*, not hardcoded outputs.
- With n=3 for coarse pilot and n=1 for high-res focused runs, do **not** make statistical significance or universal claims.
- Reference (R) is **validation-probe MSE in normalized units**, not test MAE. Diagnostic probe is read-only; never optimize a schedule using validation probe or incorporate it into training.
- Pre/post anchor updates jointly optimize labeled and unlabeled losses; a negative change is not an isolated causal effect of supervision. Empty gap interiors remain unknown unless directly measured in the focused run/replay.
- Do not change finished pilot artifacts, original source/checkpoints, existing queues, or current production experiments. Do not expand to dozens of expensive runs. No training beyond one **short, isolated** epoch1 replay (and one comparator if justified) unless separately authorized. No full test evaluations.

## Deliverables
1. Read-only status snapshot for four focused runs, plus availability of actual high-res step-wise data.
2. **Figure A:** per-step/every-2-step early/late supervised reference-loss traces (EVEN vs JITTER16; real optimizer-step x axis and anchors). Label whether points are measured every step or every 2 steps.
3. **Figure B:** zoomed reconstruction of the **largest reproducible spike** with actual R observations and per-step deltas; annotate unlabeled-only/anchor steps, gap boundaries and timing.
4. Compact event table: dataset/seed/schedule/epoch/step, previous-anchor post-R, peak R, gap length/time since anchor, top-1/top-3 jump shares, whether outlier samples dominate, and BN/parameter/optimizer evidence (use N/A if not measurable).
5. A short **verdict distinguishing observed evidence from hypotheses**: gradual accumulation vs disruptive updates, what drives the extreme peak, and what these diagnostics do or do not justify for C loss design.
6. Exact new artifact paths, source fingerprints, reproduction match or mismatch, and a count of any new short replay steps/inference cost. If no replay is needed, explicitly say so.

**Prioritize a credible mechanism diagnosis over adding runs or making the plots prettier.**
