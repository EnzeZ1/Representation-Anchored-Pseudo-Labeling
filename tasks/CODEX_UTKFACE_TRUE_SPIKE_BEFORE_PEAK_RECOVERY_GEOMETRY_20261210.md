# Codex execution task — UTKFace genuine spike: BEFORE → PEAK → RECOVERY geometry (priority)

**Researcher request, 2026-12-10.** The prior UTKFace geometry plots showed BEFORE → MATCHED TIME → +100, because **neither UTKFace replay reproduced the original spike**. Those plots **do not** answer the actual question. We now want a **genuine, observed UTKFace spike** and matched latent-feature snapshots **before the observed excursion, at its peak, and after its genuine recovery**, plus +100 steps and a non-spike control. Execute this focused follow-up, not another generic report. Paper 1 only.

## Key scientific aim

Test the user's "sleep-turning / representational reorganization" hypothesis, which predicts that after reference loss recovers to approximately the before-spike level, internal representations may reorganize and retain age-relevant changes. Four distinct questions must be measured separately: (1) did geometry change, (2) did age relevance improve, (3) did changes persist after loss recovery, (4) does changing the representation while holding the readout fixed change age prediction? A true before/peak/recovery triple is essential. Show non-spike matched-time controls. A recovered spike does **not** imply useful OOD exploration.

## Investigate provenance before launching new work

1. Inspect completed original long-run peak audit `reports/early_anchor_bootstrap_20261209/peak_recovery_vs_final_mae_20261210/`, especially `top_peak_events.csv`, `epoch_descriptors.csv`, selected `waveform.csv` source paths, and original fixed probe cohort.
2. Inspect existing four-key spike geometry report and immutable checkpoints under `/nobackup/enzez/ssr_spike_neural_geometry_20261210/`, but do NOT modify running RSNA jobs or other sessions. Existing UTK `front_even__seed_0` and `back_even__seed_1` attempts are marked **NO_REPRODUCED_SPIKE**. Their matched-time figures are not a positive H1 test.
3. Check if any **complete model/Adam/BN/RNG/loader** state series already surrounds a *genuine* UTKFace excursion. If yes, derive real PRE / PEAK / RECOVERY states without training. Scalar MSE waveform alone is insufficient to reconstruct activations. If not, perform bounded new replay as below.

## Prespecified UTKFace source events (maximum TWO new scientific keys)

Predeclare these independently recorded events; verify actual as-run native method and source:
- **PRIMARY:** UTKFace Plain/R50 5%, `front_even__w2s`, **seed 1, epoch 10, local step 52**, original fixed-reference normalized MSE **1138.801293** after an unlabeled-only update. This is an exceptionally large original high-resolution excursion, with a dramatic measurement-vs-feature ambiguity that deserves per-example and BN checks. Match original early 1–3 FRONT+EVEN hybrid then EVEN thereafter.
- **SECONDARY:** UTKFace Plain/R50 5%, `front_even__w2w`, **seed 2, epoch 2, local step 36**, original *pre-anchor* normalized MSE **228.949603**. Verify the event timestamp convention and distinguish pre-anchor from post-update; match original early-view W→W epochs 1–3 and native W→S thereafter.

Two keys maximum, seeds as above, no exploratory alternate seed sweep, no new 30-epoch training, no additional schedule or method. For PRIMARY run through the necessary first 10 epochs plus a bounded recovery continuation up to +100 steps; for SECONDARY through epoch 2 and bounded +100 continuation. If either exact event is not reproduced, retain its **NO_REPRODUCED_SPIKE / matched-time** verdict. **Do not launch extra attempts just to get a prettier spike.**

**Event-triggered observation:** do not rely solely on the scheduled original step. In a predeclared narrow local window (PRIMARY epoch 10 local steps 0–110; SECONDARY epoch 2 local steps 0–100), measure fixed-probe R after **every actual optimizer update**, preserving native BN/RNG/loader states. Also retain actual immediately-pre-step R where needed and obtainable with read-only capture. Track a bounded rolling buffer of full recoverable model/optimizer/scheduler/BN/RNG/loader states just before a threshold crossing, and save true spike and recovery states when detected. Do not store thousands of large states. Use a fixed trigger declared before any results are examined: observed post-update R >= max(3×median of the most recent five genuine pre-event observed post-update R values, 5.0 normalized-MSE units), together with a sustained local comparison to the actual pre-event state. An original pre-anchor spike must be attributed to the preceding observed step, **not** the upcoming anchor. Record first qualifying crossing and the largest observed value in that predeclared window; no outcome-dependent event choice. An event may qualify near, but need not equal, the originally observed timestamp; distinguish reproduced-nearby versus independent-spontaneous versus NO_REPRODUCED_SPIKE. Log original-vs-replay divergence, **do not** silently label replay activations as the original event.

**Required timepoints:**
- `BEFORE`: complete saved state immediately before the first threshold crossing / locally identified spike, including exact preceding R and update type;
- `PEAK`: state at the **actual maximum observed R** within the prespecified excursion and the completed optimizer step (verify measured, not inferred);
- `RECOVERY`: first **actual observed** state returning at/below predeclared immediately-before-spike reference R (also separately test recovery below the early-window baseline); if unobserved within budget, mark CENSORED and **do not** substitute +100 for recovery;
- `POST_RECOVERY_20` and `POST_RECOVERY_100` if within the allowed bounded continuation;
- matched NON-SPIKE control with equal number of updates / comparable epoch phase. State times, update ordinals, sample identities and exact treatment must be explicit.

If thresholds/recovery require adjustment for technical validity, document *before replay* the unmodified deterministic rule and preserve the original threshold outcome. Never redefine after seeing results to obtain a positive event. If no event qualifies, publish the negative feasibility result and a clearly labeled matched-time visualization, **not** a BEFORE/PEAK/RECOVERY chart.

## H1: actual Goodfire-inspired before → peak → recovery comparison (HIGHEST PRIORITY)

The target deliverable must be **a real 4-column figure BEFORE | PEAK | RECOVERY | POST-RECOVERY** based on measured checkpoints, not a BEFORE | MATCHED TIME | +100 figure miscaptioned as a spike. If no real spike, do NOT generate this figure with false labels. Use exactly the same **>=256 fixed validation images** and stable input transformations across all states. True age labels allowed for offline diagnostic color/evaluation only, no test cohort or adaptive scheduling.

1. Activation geometry at ResNet-50 layer3, layer4 and pooled penultimate features; age-colored PCA plot using **one shared PCA fit and axes** across stages (before-fit PCA plus joint-fit sensitivity), same image IDs and point correspondence. Optional UMAP strictly illustrative; do not independently refit and compare arbitrary orientations.
2. Quantify CKA, pairwise RDM similarity, neighbor Jaccard, age-neighbor MAE, age-distance rank association, effective rank / eigen-spectrum, feature norms and collapse, with sample-level bootstrap intervals if useful (sample dependence stated). Include **BEFORE→PEAK, BEFORE→RECOVERY, PEAK→RECOVERY** (not only BEFORE→+100), plus matched non-spike controls over the same update length.
3. Behavioral comparison: true-age vs prediction and full validation MAE at actual states, fixed 32-image reference R, and per-image loss contribution to flag tiny-probe artifacts; report age errors at spike vs recovery for exact same images. Avoid calling a smaller 32-image probe R a final-test improvement.
4. Fixed readout intervention: evaluate same images with features from before/peak/recovery and frozen same before-state readout; cross-swap compatible before/after heads for a feature×head table. Independently re-fit ridge probes on designated **labeled TRAINING** examples and evaluate on **disjoint held-out VALIDATION** examples for age relevance, with sample hashes and no leakage; never fit using validation labels then evaluate on the same images. Distinguish a coordinate/readout rescaling from better age information.
5. Geometry should be tested **at the spike instant** and at recovery; large change 100 steps later in the previous NO_REPRODUCED_SPIKE UTK plots is not event evidence.

## H2–H4 (same event states, supporting only)

- H2 pseudo-target flushing: weak-view target MAE, signed error/bias, variance, sample-level error before/peak/recovery, oracle-vs-pseudo diagnostic gradient discrepancy on matched held-out inputs, no oracle labels in training.
- H3 invariance: weak–strong/weak–weak MSE and feature-view distances, plus age prediction and output variance; low consistency with collapsed predictions is NOT benefit.
- H4 numerical/BN/optimizer: inspect per-image 32-probe loss at the exact spike, train/eval mode and BN buffers, replay-to-original divergence; parameter and Adam-moment changes around actual event, small matched perturbation controls. The PRIMARY 1138 spike could be a probe outlier or BN/numerical phenomenon. Do not claim "new basin" from a plot.

## Run isolation, scientific integrity, and execution

- Run preflight/smoke on genuine data: ensure instrumentation does not perturb scientific updates, RNG, labeled/unlabeled batch IDs or native batchnorm, optimizer scheduler. Strictly preserve original 30-epoch task's native scientific settings, including W2W schedule treatment for the secondary key.
- Use only available authorized GPU(s), never kill or preempt active RSNA geometry workers or other user jobs. Check live queue and disk quota before launch. Separate run registry/attempt folders; maintain immutable training artifacts and clean deduplication. Diagnostic costs must not create OOM. Archive source hashes and snapshots.
- The UTK original events occurred in independent nondeterministic original trajectories; reproduce **scientifically** as a new predeclared replay event or else report NO REPRODUCED SPIKE. Identical seed/inputs do not guarantee identical spike events; this failure is itself meaningful evidence of numerical sensitivity, not grounds for favorable resampling.
- Up to the TWO specifically authorized new scientific keys, no extended search beyond specified epochs/windows, no test inference, no paper modification. If no qualifying event, explicitly propose what would be needed next and do not silently expand.
- Write English source/CSV/NPZ, full event proof and plots (vector PDF + >=300dpi PNG) in a separate `reports/ssr_spike_neural_geometry_20261210/utk_true_spike_followup/` and corresponding immutable compute attempt root. Make the first figure prominently show true **BEFORE | PEAK | RECOVERY** when observed, and otherwise show clearly **NO REPRODUCED SPIKE** with matched-time labels.
- Final report: status per key, event-criterion and onset/peak/recovery/global optimizer coordinates, actual R values and return thresholds, exact source checkpoints and figure paths, before↔peak↔recovery age-geometry and readout metrics, non-spike controls, H1 support/counterevidence, H2–H4 interpretations, numerical reproducibility limits, whether there is any evidence for beneficial latent reorganization, and what remains necessary for fixed-budget allocation-placement research.

**Execute this task on the cluster.** Committing this task file does not itself launch Codex trainers.
