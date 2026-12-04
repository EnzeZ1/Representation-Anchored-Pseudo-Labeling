# Codex task — UTKFace pseudo-label counterfactual branching pilot (2026-12-03)

**Researcher authorization:** Test whether swapping self-generated pseudo-targets, starting from an identical model and optimizer state, changes immediate supervised-reference-loss excursion and its short-term accumulation. **Speed and isolation are priorities.** This is a *mechanistic pilot*, not a new method benchmark. Do not launch a full 30-epoch campaign, add seeds, tune hyperparameters on the validation probe, or touch existing runs.

## Scientific question

In Plain Uniform SSR, a no-anchor step uses `pseudo = stopgrad(model(x_weak))`, with weak-to-strong consistency `L_u = MSE(model(x_strong),pseudo)`; anchor steps also include coefficient-1 supervised MSE. Recomputing pseudo-labels with **identical** model/input/augmentation/RNG generally gives the same target; varying a weak augmentation can produce a different target. The user's hypothesis: some pseudo-target choices produce an upward reference-risk excursion whereas alternatives at **the same starting optimization state** do not; other excursions may arise from accumulation across updates even when no single candidate is uniquely harmful.

Primary outcome: `Delta R = R(theta_after,b_after) - R(theta_before,b_before)` on the existing frozen **32-image validation reference probe**, and 10–30 subsequent **paired** updates (R trajectory). `R` is normalized supervised MSE and is a diagnostic ONLY. It is **not** used to select candidates or decide updates during actual training.

## Phase 0: preflight, read-only, fast

- Inspect **exact as-run** UTKFace/R50 code and provenance for the 60-run pilot at `/nobackup/enzez/gap_shape_drift_pilot_20261202/` and 10 completed focused runs under `/nobackup/enzez/gap_shape_part_a_focused_20261202/` and `/nobackup/enzez/gap_shape_focused_extension_20261202/`. Use seed 0; initial choice JITTER-16 (documented early wiggles), with no new schedule expansion.
- Check whether within-gap model+Adam+BN+RNG states exist for a chosen excursion. If they do, branch directly. If not, a **single isolated partial training replay up to 200 optimizer updates of UTKFace epoch 1** is authorized to reconstruct candidate states; no 30-epoch replay, no testing, no checkpoint selection. This first 200-step limit includes all branches and warmup (branch rollouts must stay inside those steps if possible). If needed to choose one or two event locations, use saved waveform *to choose observation times only* (do not pick winning pseudo-targets from validation probe).
- Check GPU availability without interrupting/contending with existing trainers; if no device available, deliver preflight and an exact runnable plan, do not automatically queue a large run. All outputs in a **new isolated directory**; no overwrite/modification of original artifacts.
- Validate all frozen source/config/data, initial weights, anchor indices, target normalization, augmentation streams, and probe hashes. Check numerical reproduction against existing waveform at matched anchors. Historical numerical divergence is already known despite input hashes matching, so report failure clearly; any findings then apply to **this new replay**, not necessarily the original historical spike.

## Core experiment: controlled pseudo-target intervention

At **2–3 predeclared no-anchor decision steps** in the early 0–199 window, from *identical* starting **model parameters, BatchNorm buffers, optimizer state, scheduler, gradients, data-loader cursor, and all RNG states**, construct:

- **A / original:** pseudo-target from the normal weak view.
- **B / alternative:** pseudo-target from a **different weak augmentation** of the **same underlying unlabeled images**, using the same pre-intervention teacher/parameter snapshot. The strong-view tensor, optimizer hyperparameters and initial state are held fixed. Keep target magnitude, candidate variability and ||pseudo_B - pseudo_A|| as descriptive covariates.
- **C / additional candidate** (only if cheap): a second independent weak view; no hyperparameter search.
- **D / no-update control:** identical time/data index but skip the parameter optimizer step; distinguish state persistence and BN effects. Explicitly define whether you reproduce BN forwards without a weight update.

**Critical causal isolation:** Simply changing the weak-view tensor inside ordinary training also changes BatchNorm buffers, stochastic RNG and forward-pass effects, so A-vs-B is **not** a pure pseudo-target comparison. Construct candidate pseudo-targets from **cloned/frozen pre-state**, separately, then feed each precomputed, detached target into an otherwise **identical update** with the same strong input and precisely matched running-BN/forward side effects. One option: common original weak forward and common strong/labeled forwards under identical RNG streams in all branches, but substitute the detached target used by `L_u` in B/C. Quantify any residual input/BN differences; check state hashes and actual identical strong tensors. Keep nominal supervision placement unchanged and choose only unlabeled-only steps to isolate `L_u`.
- Run each branch from a *deep cloned state*, NOT two continuously diverging concurrent production models. A/B start identical, including optimizer momentum and BN. Restore data/augmentation RNG for every branch; verify per-step transformed input hashes.
- Measure **immediate** pre/post `R`, then **10–30 matched following steps** with the original fixed schedule and input stream. In the subsequent steps either (preferred) **regenerate each branch's pseudo-target from its own evolving model**, clearly marking this as one-time intervention plus on-policy continuation, or alternatively use common cached future targets as a separate control. Do not conflate the two interpretations.
- Add a *target-strength control* if cheap (e.g. original target but swap just the target, not learning rate/gradient norm); log whether differences in observed `Delta R` persist beyond one step. Do not create ground-truth pseudo-labels for actual unlabeled images.
- Probe each branch read-only in eval mode without changing its training BN/RNG/Adam state; hash guards before/after evaluations.
- The comparison uses **identical** validation probe across branches. Never choose the “good” candidate in live training using probe R, and do not use test labels or final test for this pilot.

## What to calculate

- Event table: dataset, seed, schedule, epoch/local optimizer step, branch/candidate ID, same pre-R, `R` immediately after, `Delta R`, pseudo-target disagreement ||A−B||, gradient norm / actual Adam parameter-update norm, BN buffer delta, and exact state/input hash checks.
- For each branch continuation: `R` at matched steps, maximum positive increase above the shared initial R, maximum above previous post-anchor R, cumulative positive `Delta R`, longest continuous observed rising run, and R after 10/20/30 further steps. State whether change came from the single injected pseudo-target or later self-generated targets during continuation.
- Plot paired **A/B/C/D reference-loss trajectories on the same real optimizer-step axis** with intervention marker, true measured samples (prefer per-step within short branch windows). Compare local post-update correction/excursion and persistence, not final test MAE.
- Report the sign and magnitude of **A−B** (paired intervention effect on diagnostic R), and how often some candidates increase R while others do not. A small number of snapshots establishes *existence* of candidate sensitivity at that state, not population frequency.
- If feasible, compare candidate gradient direction vs actual parameter update for the probe; optional, do not let this block the core A/B comparison.

## Interpretation guardrails

- `R` is validation-probe risk and is **not** actual unknown pseudo-label correctness. A candidate that causes less immediate R need not be “more correct” on unlabeled samples. Do **not** infer H1 (bad pseudo-labels cause excursions) solely from A/B difference; best supported claim is **pseudo-target sensitivity of reference-risk update**.
- A and B both causing increases does **not** establish “inevitable accumulation”; maybe neither candidate is good, or the current state/augmentation/BN dominates. A=no-update control helps.
- One-step excursions and many-step cumulative drift are different; report both. Restrict attention to a few prechosen situations and be honest about replay reproducibility.
- Treat BN running-buffer changes explicitly. Do not claim all drift arises from gradients or pseudo-label errors.
- Preserve original original 60-run + focused checkpoint sources, queue and active processes. New extra diagnostics have no right to overwrite their status.

## Deliverables, compact and FAST

1. A one-page result summary with **what was run** (actual step count, GPU, cost), source hashes, replay comparison, and whether candidate generation truly changed pseudo-targets while keeping all other update effects equal.
2. A single **paired-branch PNG** and event + rollout CSVs, clearly distinguishing A/B/C/D and immediate-vs-persistent effects.
3. Concrete verdict: **Does changing only the pseudo-target produce a materially different excursion at the same initial state?** Does the effect persist for 10–30 matched subsequent steps? Or is it not identifiable due to controls/replay limits?
4. Note what result could motivate future C (candidate selection), **but do not implement or launch a new C training algorithm** without further authorization.

**No broad runs. No extra seeds. No use of validation labels for candidate selection during optimization.**
