# Part A clarification: plot the **actual stepwise supervised-reference-loss trajectory**, not only aggregate drift

**This is a clarification of the existing gap-shape/drift pilot, NOT a new scheduling experiment or permission to interrupt 12 currently running jobs.** Part B final MAE and mean drift tables are useful but do **not** fulfill Part A's primary goal.

## Primary scientific question

When there is a long run of *unlabeled-only* optimizer steps, does the fixed-probe supervised reference loss `R(theta_t)` drift up, down, or fluctuate, and what happens **immediately at a supervised anchor**?

The desired figure is a *real time series* (the earlier proposed 'sawtooth/wave' was only a hypothesis, **not** an expected or guaranteed pattern):

- **x-axis:** actual local optimizer step `t=0..U-1` within an epoch (or global step `(epoch-1)*U+t`). No categories or interpolated/artificial steps.
- **y-axis:** `R(theta_t)`, MSE on the SAME fixed 32-image validation probe, normalized consistently per dataset; optionally a second physically interpretable MAE view (years/months), explicitly labeled.
- Plot **continuous observed trajectories** within unlabeled-only intervals using real intermediate measurements.
- At each anchor, mark the step position and show the paired **R immediately before vs immediately after** that single joint `L_s+L_u` optimizer update. Use vertical marks/arrows for actual observed anchor corrections.
- Compare EVEN / JITTER8 / JITTER16 in aligned panels (same dataset/backbone/seed and same plotted epoch). Later add POWER-FRONT and POWER-BACK after they complete.
- Start with informative high-drift windows such as epoch 1 and a later epoch (5 or 10), then selected windows at epochs 20/30 to reveal whether drift vanishes as training stabilizes.
- Do not average over gaps, steps, epochs or seeds **before drawing this figure**. Aggregate summaries can follow after the raw traces.

## First: audit and visualize existing saved events, no new training

Read existing private run artifacts from `/nobackup/enzez/gap_shape_drift_pilot_20261202`:
`run/reference_events.csv`, `run/anchor_drift.csv`, `run/history.csv`, `run/reference_probe.json`, status, anchors and metrics; use the actual logged schema. Avoid relying on the stale central aggregator.

It appears `reference_events.csv` may already contain before/after `R` for each anchor in diagnostic epochs 1/5/10/20/30. Build a **first coarse trace** from these real points:
- sort by epoch, step, and before/after event order;
- for each gap, display previous anchor's `R_post` and next anchor's `R_pre` as endpoints, but **use dashed lines to indicate unobserved intra-gap behavior** (not continuous measured observations);
- draw each measured pre→post anchor correction as a solid vertical segment;
- mark the anchor positions explicitly, and show representative individual seeds, not only the mean.
- If the logs happen to contain in-gap measurements, draw the *actual* measured trajectory at their timestamps.

Averages such as `mean_gap_drift=0.01323` and aggregate percentages of negative correction are **not** an adequate substitute for these figures.

## If measurements between anchors are absent

Do **not** invent a waveform by interpolating from two endpoint measurements and present it as observed. Explicitly report the missing temporal resolution.

Propose a **small follow-up instrumentation rerun** ONLY if essential and after current 60 runs have finished. **Do not automatically launch additional training without confirmation from the researcher.** Propose the smallest useful subset first (e.g. one seed, UTKFace/R50 and RSNA/R50, with EVEN/JITTER16, optionally DINO if large drift is primarily there).

For that focused diagnostic rerun:

1. In epochs 1,5,10,20,30, record fixed-probe `R(theta_t)` **every 2–5 optimizer updates within selected windows**, plus `R_pre`/`R_post` at all anchors. A contiguous **150–250 step zoom window** is often more informative than a sparse full-epoch figure. Record enough timepoints to resolve rising/falling behavior inside longer gaps (JITTER16 can create ~35-step gaps).
2. Use a structured CSV with `dataset, backbone, seed, condition, epoch, local_step, global_step, event_type, R_normalized_mse, anchor_active, probe_hash` and timestamp or ordering. Anchor events need both pre and post evaluations at the same optimizer index with unambiguous order.
3. Evaluate on a **constant fixed probe**, eval-mode/no-grad, restore model mode and all RNG/BatchNorm states, and show diagnostic-on/off trajectory equivalence under deterministic preflight. Never use test data as probe or adapt the schedule to probe labels.
4. Freeze existing training configurations and controls; the new diagnostic cannot change optimizer steps, labeled exposure, alpha, augmentations, or schedules.
5. Save a zoomed step-level figure and a full-epoch overview per selected schedule, seed and dataset. Overlay anchor markers, label axes with actual units, avoid averaging away oscillations, and keep plots/code in private artifacts.
6. From those traces calculate gap drift as a *secondary* quantitative summary. The causal effect of supervision itself is **not** isolated by pre/post of a joint supervised/unlabeled update; do not claim that loss decreases are solely caused by `L_s` without a matched ablation/fork.

## Requested immediate deliverables

A. A short **data availability audit**: what real sampling intervals/events exist in the completed 48/60 runs, and whether intra-gap steps can be observed.

B. **Actual trajectory plots** from existing anchor pre/post events, clearly labeled coarse/discrete if so, with explicit anchor markers. Start with UTKFace/R50 EVEN vs JITTER8 vs JITTER16, seed 0, epochs 1 and 10, and RSNA/R50 or DINO as available. Include both raw figures and short figure captions in the Codex response (provide paths if files are private).

C. A 1–2 paragraph interpretation: Does reference loss tend to drift during gaps? Are corrections usually negative? Does the shape differ between schedules? Be specific that only endpoints were measured if so.

D. If full waveform cannot be recovered from existing event logs, propose the **minimal** new diagnostic plan (including how to preserve identical optimizer trajectories) and **request authorization before starting extra runs**.

**Do not stop, delay or disturb the existing 12 active experiment processes.** Keep Part B's 60-run completion priority unchanged.
