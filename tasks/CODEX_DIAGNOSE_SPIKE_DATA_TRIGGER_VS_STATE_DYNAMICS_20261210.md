# Codex task — is the observed UTKFace spike triggered by atypical images, or by unstable optimization state?

**Researcher request: 2026-12-10. Execute this bounded scientific diagnosis; PAPER 1 ONLY.** The researcher wants to decide whether the current spike-focused research is worth pursuing or whether spikes are mainly transient effects of unusual data and the paper should return to fixed-budget supervision allocation. **Do not assume out-of-distribution samples, beneficial exploration, or a learning effect.** All task files, plots and reports in English.

## Critical distinction to test

In the prospectively captured **UTKFace 5%-labeled Plain/R50 FRONT+EVEN W2S seed 5 epoch 1** event:
- BEFORE (completed update 44): 32-image fixed validation-probe normalized MSE R≈7.669; full-validation MAE≈39.38 years. The 20-update rolling median before the spike was ≈1.802.
- PEAK (completed update 55): probe R≈40.26 (counterfactual native reproduction R≈40.20); full-validation MAE≈75.28 years.
- FIRST LOCAL RECOVERY (update 59): probe R≈6.98; calm-median recovery near update 62; then further improvement.
- **The highest-error four of 32 fixed VAL images supply 95.66% of PEAK probe squared error. THESE 4 VALIDATION IMAGES ARE NOT THE TRAINING MINIBATCH THAT CAUSED THE UPDATE.**
- Full-validation MAE also rose markedly at the peak. Thus this is not automatically a *32-image-only* measurement artifact, although it may reflect a small subset of hypersensitive images within the full validation distribution.

Scientific questions:
Q1. Did a few fixed validation examples dominate the *measurement* while the training batch was ordinary?
Q2. Was the excursion precipitated by a specific atypical **training/unlabeled minibatch or augmentation**?
Q3. If the triggering sample/batch is counterfactually replaced, is the spike prevented? Does the replacement preserve or impair future age information, full-validation performance and bootstrap learning?
Q4. If the triggering data really are unusual, are they formally OOD relative to the training distribution, or merely rare/hard/influential in-distribution examples?
Q5. Does the evidence leave a useful link to **supervision placement**, or should the paper deprioritize spikes as a general allocation mechanism?

## Source evidence, no new broad sweep

Locate and verify actual original source artifacts/checkpoints and hashes, rather than infer paths:
- Primary captured run `/nobackup/enzez/utk_spike_catcher_20261210/attempts/utkface__front_even__w2s__seed_5/attempt_1/run/` on gpu01, report `reports/utk_spike_catcher_20261210/` on gpu04.
- Existing four-branch **Natural-vs-Damped** fork `/nobackup/enzez/utk_spike_facilitator_20261210/` on gpu02 and report `reports/utk_spike_facilitator_20261210/`: native peak ~40.20; damping to 25% parameter update size drops peak to ~8.27 while changing subsequent optimizer-state and model trajectory; 4-branch study 4/4 complete; no final test. The full-validation MAE at lag+200 Natural 13.614 vs Damped 14.547, whereas penultimate refit ridge and kNN age structure favor Damped. This is mixed, not evidence of beneficial exploration.
- Existing historical `reports/early_anchor_bootstrap_20261209/peak_recovery_vs_final_mae_20261210/`, four-key geometry, and 16-key spike catcher current status. Never edit these, their registries, checkpoints or original input stream.

## Stage 1 — READ-ONLY diagnosis, do first and publish evidence before branch decisions

1. Reconstruct from saved records **every-step R**, per-image squared errors, predictions and ground-truth for the same fixed validation probe near the event (at least preceding 20 observations through recovered update 62). Require actual saved arrays; if per-image outputs at steps are unavailable, use read-only frozen inference from EXACT archived states only with explicitly validated sample IDs and no model mutation. Do not invent middle-step per-image predictions when checkpoints are absent. Highlight top4 examples and their persistent identity, age, input quality, age-bin, prediction and signed error at BEFORE, PEAK, RECOVERY, +100, and compare to remaining 28 images. Calculate top1/top4/top8 shares at each stage, trimmed/median/Huber diagnostic errors and per-image before-to-peak error deltas. A robust diagnostic changes only the *analysis*, not training or test checkpoint selection.
2. Analyze *full* validation at archived before/peak/recovery states (all ~2370 UTKFace validation images) using saved exact metrics and preferably per-example outputs; if not saved, authorize **frozen, read-only validation-only inference** from authentic archived states (not new test inference; no validation leakage into training). Compare full-validation MAE/RMSE/median absolute error, p90/p99 error, age-bin shifts and percentage of examples with large errors. Quantify whether the 32-image concentration generalizes. Distinguish the squared-probe spike from a broad prediction shift/large bias affecting many samples.
3. Trace actual training **unlabeled minibatch IDs and weak/strong augmented tensors** at EVERY optimizer update 35–60 (and earlier preceding rising R if saved). Distinguish update 45..55 where no A anchor occurred from the earlier gradual climb; do not declare the original first cause to be inside 45..55 merely because it includes the PEAK. For each batch compute native detached pseudo-targets, per-example native L_u and prediction error if withheld UTK annotations can be read for OFFLINE diagnosis only, view discrepancy, sample-level gradient contribution/update influence (if feasible under faithful eval/training copy), and gradient norms before the native Adam step. Do NOT use hidden labels to select training updates/schedules or in original training.
4. Test whether any suspicious training image/batch is **atypical** relative to a seed-specific large stratified *training/unlabeled* reference cohort using a **fixed independently pretrained encoder** (e.g. the same available frozen ResNet-50 prior or DINO if already locally available; no downloads or model training). Compute distance-to-kNN, embedding-density proxy and robust distributions, augmentation severity, age/quality tail and duplicate/corruption flags, plus rank of the pre-registered candidate batch in the full reference distribution. An age extreme, high loss, large gradient or 32-probe outlier is NOT by itself OOD. Any OOD label requires an explicitly defended reference distribution and supporting tail evidence; otherwise say 'hard/atypical in-distribution'.
5. Determine whether spike onset coincides with a single exceptional **optimizer update**, or a *sequence of ordinary updates* accumulated with Adam/BN/step state. Correlate actual per-step R movement to prior anchor distance, batch diagnostic and model/BN/readout changes where synchronized. Avoid causal assertions based solely on the highest measured R.

Write a short Stage-1 findings table with exact evidence and distinguish: **probe outliers**, **training-batch trigger**, **optimizer-mediated amplification**, **actual distribution shift**. If missing per-step data or source states preclude separation, mark precisely.

## Stage 2 — SMALL bounded causal branch, only if Stage 1 yields an identifiable candidate

The researcher authorizes at most **SIX short local branches** from a verified complete authentic state before the selected candidate update, with no full 30-epoch training, no new final test inference, no new datasets/seeds/schedules. Retain original native anchor positions, K and weight, optimizer update count, current labeled batches and later native input stream. The candidate site and replacement rules **must be frozen from Stage-1 training-batch characteristics, not downstream desired performance**. No searching many batches until a preferred explanation appears.

At the earliest authentic full-state fork that permits the suspect batch site (if absent, STOP and mark NOT CAUSALLY TESTABLE; do not reconstruct an approximate state), run:
- **NATURAL**: native unchanged real training batch, at fixed candidate step; this branch must actually show a comparable spike to establish a spike-suppression counterfactual.
- **REPLACE-ATYPICAL**: change ONLY the nominated top-influence unlabeled sample(s) or entire suspect batch at that ONE specified optimizer step to a predetermined typical, same-split/shape matched unlabeled sample/batch (selection uses frozen pretrain encoder rank, not target labels), with unchanged native weak/strong transform recipe and independent recorded RNG streams. Revert to the identical original minibatch stream for every subsequent step. Document the intentional sample substitution and that matched total update and anchor budgets do not mean identical sample exposure.
- **SHAM-REPLACE**: replace a predetermined non-outlier sample / batch at the same step, matching number of substituted examples and batch shape, to control for changing inputs at all.

Optional remaining branches (within SIX) only if needed and technically available to isolate one of two mechanisms: identical data but remove the extreme strong augmentation for nominated sample at the selected step, or frozen BN-forward evaluation control. Never add bonus science keys by another name.

For each branch continue through actual event peak window, first observed recovery, and ≥100 / ≤200 further optimizer updates where feasible (all three same horizon). Record every-step 32-probe R, full validation MAE at same step positions, target error and age-relevant feature probes at matched common timestamps. Track whether replacing the candidate batch actually *prevents* the event, and whether any future task/age-structure difference exceeds the sham response. If NATURAL does not reproduce a qualifying spike, report `COUNTERFACTUAL_INCONCLUSIVE`; do not cherry-pick retries or call the substitution successful. If native numerical nondeterminism prevents reliable matching, make that limitation primary.

No intervention on test. No OOD exposure can be inferred solely from differences in withheld-label MAE. Do not remove hard samples from original scientific dataset or suggest a deployable data-filtering method on the basis of this pilot.

## Interpretation and research stop/go rubric

Report **distinct** outcomes, not one binary verdict:
A. **Mostly probe-specific issue:** top few images dominate small-probe R but full-validation error distribution and fixed features remain mostly stable. This would weaken using reference spike height as a placement signal.
B. **Atypical training-batch trigger established:** a predeclared rare/hard/OOD-like actual training batch is consistently exceptional before the jump, and its minimal replacement prevents spike beyond sham; however the changing optimizer state still mediates the result. If removing it does not forfeit useful future age information, deprioritize spike-as-beneficial-exploration and focus on robust supervision allocation/data sensitivity.
C. **State-dependent amplifier:** no unusual triggering batch or replacement has little effect, while optimizer/BN/readout context strongly explains excursions; pursue state/feedback mechanisms if replicated.
D. **Potential useful experience:** native versus batch-substitution local branches show better subsequent held-out age information beyond sham even after error recovery. This would motivate further testing but does NOT prove a general OOD-exploration benefit.
E. **Unresolved** due to unrepeatable events / missing complete states / three independent trajectory divergences. Report limits and deprioritize causal claims rather than forcing an explanation.

In every case, emphasize: 'OOD sample caused the spike' and 'spike is not a training dynamic' are **not** a valid logical dichotomy; atypical data can trigger state-dependent optimizer dynamics. Data hardness alone is NOT evidence of beneficial learning; show future held-out prediction/feature improvement *causally* if claiming that. The final scientific goal is fixed-budget supervision placement; a merely incidental data-triggered spike should not be promoted as the paper's core contribution.

## Operations and deliverables

- FIRST execute read-only provenance and Stage-1 diagnosis on existing cached artifacts without disturbing the active 16-key spike catcher, RSNA geometry jobs, or other users. No broad web download, no source edits to earlier trainers, no test inference, no manuscript modification.
- For Stage-2 branches, use only verified available approved GPU(s); durable distinct scientific key/attempt log, independently restored model/optimizer/BN/RNG/loader state, native source and input hashes, smoke on/off state parity before launching. The user has authorized up to 6 such forks **only if the identifiable source candidate and full pre-step state exist**. Otherwise report exact blocker and do not train.
- Dedicated roots `reports/utk_spike_data_trigger_20261210/` and `/nobackup/enzez/utk_spike_data_trigger_20261210/`; preserve original source and completed attempts/hashes. English summary with concrete tables, per-example temporal plots, training-batch rank comparisons, counterfactual R/validation trajectories, negative controls and clear stop/go conclusion.
- Explain clearly whether the data-trigger story actually holds and whether it justifies keeping Spike mechanisms as an allocation-placement research thread. If only hard examples cause narrow probe instability without reproducible gains, explicitly recommend shelving the spike-centered claim.

**Execute the bounded analysis/counterfactual after preflight and return actual status; this GitHub document alone does not launch cluster tasks.**
