# Codex task — Prospectively catch real UTKFace spikes in parallel

**Researcher authorization: December 10, 2026. Execute on approved cluster GPUs; Paper 1 only.** The researcher wants ACTUAL before/peak/recovery representations from fresh spike events, not more fixed-time replays that fail to reproduce historical events. Use parallel GPUs if available. This is a bounded, preregistered exploratory search, NOT unlimited cherry-picking.

## Fixed 16-key matrix and preservation

UTKFace 5%-labeled, Plain SSR, native ResNet-50, seeds **0–7** crossed with **front_even__w2s** and **front_even__w2w** = **16 distinct scientific keys**, max 30 epochs per key. W2W is independent weak-to-weak student view during epochs 1–3, then native weak-to-strong from epoch 4; W2S always native. Both schedules use U=563 optimizer steps/epoch, K=29 unit-weight anchors/epoch, C=6 FRONT cluster plus 23 evenly spread anchors only in epochs 1–3, and standard centered EVEN at epochs 4–30. One labeled batch per anchor ordinal. Identical native optimizer, augmentation, split, weights, clipping, scheduler, unlabeled updates, BN/dropout, train-mode semantics, loss scaling and RNG policy.

Precreate a 16-key durable registry, input/state provenance and queues. If genuinely idle authorized GPUs are available, begin training in parallel; never kill, preempt or oversubscribe existing RSNA geometry jobs, users' processes or unrelated tmux sessions. Check disk (gpu01 previously 99% full). No new seeds/arms, metric-based retries, LR perturbations or new datasets. A failed infrastructure attempt can be freshly restarted only for objective technical completion, fully logged and no selective retention.

Read previous geometry tasks, early-hybrid source, completed peak audit and provenance:
- `tasks/CODEX_PRIORITY_REPRESENTATION_REORGANIZATION_GOODFIRE_SPIKE_MECHANISMS_20261210.md`
- `tasks/CODEX_UTKFACE_TRUE_SPIKE_BEFORE_PEAK_RECOVERY_GEOMETRY_20261210.md`
- `reports/early_anchor_bootstrap_20261209/peak_recovery_vs_final_mae_20261210/`
- `/nobackup/enzez/utk_true_spike_geometry_20261210/` and `/nobackup/enzez/early_anchor_bootstrap_20261209/`.

Prior UTK replays of original R=1138.8 (epoch10) and R=228.95 (epoch2) did NOT reproduce spikes. Hence **do not target old timestamp as event**. Fresh numerical trajectories may differ immediately due to nondeterministic kernels.

## Preregistered on-the-fly event detection

Monitor fixed, seed-specific 32-image validation-probe normalized MSE **after every optimizer update** using strictly read-only evaluation. Before scientific launch verify 3+ native real-data steps instrumentation-on/off parity for model/BN, optimizer, gradients, RNG, scheduler and loader; preserve native nondeterministic settings. If every-step probe alters training, STOP and report blocker; do not silently compromise science. Record every probe observation with actual completed global/local step, anchor flag, per-image squared errors, previous anchor distance and exact hashes.

After at least 20 measurements, declare:
- `MODERATE`: first R >= max(5, 5×median(previous 20 R)).
- `MAJOR`: first R >= max(20, 10×median(previous 20 R)).
Log ALL threshold crossings and run status; a cluster of successive crossings is one excursion. Prefer the **first MAJOR event per key** for deep H1, with the first MODERATE as separate fallback if no MAJOR. Preserve a bounded independent ring buffer for each tier so first moderate does not displace a later major. Never choose events based on final MAE, interpretation, or prettiest PCA.

On actual crossing save:
1. **BEFORE**: complete model+Adam+BN+scheduler+RNG+loader state immediately before crossing, plus actually measured preceding R;
2. **PEAK**: checkpoint at the highest actually measured R in the ensuing excursion (update the peak state while excursion progresses; no reconstructed peaks);
3. **RECOVERY**: first actually observed checkpoint at/below the BEFORE R; separately log return to the pre-event 20-point median. If not observed, mark recovery CENSORED and NEVER label +100 as Recovery;
4. **POST_RECOVERY +20 and +100** optimizer updates, plus a deterministic equal-length NON-SPIKE comparison window chosen without looking at outcomes. If the planned comparison window also spikes, disclose it and do not replace it opportunistically.

Keep checkpoint storage bounded (few state snapshots per key; CPU/disk offload and immutable manifests); every-step 32-image probe can be costly, so profile memory/throughput on a disposable smoke, use inference microbatches, guard against OOM and disk exhaustion. Do not train extra scientific keys during smoke. Save earliest original-reference divergence and exact data/augmentation hashes when seeds 0–2 are comparable.

Once an event and +100 continuation are captured, a run may **stop cleanly** instead of completing 30 epochs; mark truncated runs as censored for full-horizon event-rate analyses. Without an event, continue up to 30 epochs and explicitly record NO_OBSERVED_QUALIFYING_SPIKE. **No new final test inference**. Stopping and detector behavior cannot change optimizer updates before stopping. Report exact exposure/horizon for all keys.

## Main analysis — Goodfire-inspired *real* Before → Peak → Recovery

For each observed spike, do **not** produce the previous misleading BEFORE→MATCHED TIME→+100 panels. Extract eval-copy layer3/layer4/pooled ResNet-50 features for the **same >=256 fixed validation images** and fixed augmentations/age annotations at BEFORE, PEAK, RECOVERY, +20,+100. Use fixed disjoint labeled-training IDs for ridge/linear-probe fitting. No test data, no leakage into training or schedule.

Required joint output:
- A synchronized **BEFORE | PEAK | RECOVERY | +100** figure: same images, common PCA basis/axes, continuous age colors and identity correspondences; behavior prediction-versus-age, per-image reference MSE contributions and age-sorted cosine-similarity structure; actual measured R trajectory with state markers. Also show an equal-duration matched non-spike control, if available.
- Geometry: linear CKA, representation dissimilarity/RDM, neighbor Jaccard, age-neighbor MAE, age-distance rank correlation, covariance spectrum/effective rank, feature norm/variance and collapse diagnostics, for BEFORE→PEAK, BEFORE→RECOVERY and PEAK→RECOVERY. A rotated/scaled PCA display is not automatically neural reorganization.
- Age information: frozen before-state linear/ridge readout MAE and separately refit, genuinely held-out age-probe MAE; compatible feature×regression-head swap under matched image inputs (do not claim a natural Goodfire weekday ring in age regression).
- H2 pseudo-target flushing: weak-pseudo age MAE/bias, sample error movements, oracle gradient discrepancy using diagnostic labels only.
- H3 invariance restructuring: fixed augmentation W→S/W→W prediction and feature distances, with age accuracy and output variance.
- H4 numerical/optimizer explanation: Adam moment, parameter displacement, optimizer LR, BN buffer substitution, train/eval difference and largest-probe-example loss contribution. Compare against non-spike controls; report genuine event vs numerical instability or tiny-probe outlier without assuming a useful exploration mechanism.

**Interpretation discipline:** Distinguish that a spike was observed, that its representation changed, that age-relevant quality improved after recovery, and that its change exceeds normal equal-length feature drift. Even all four do NOT by themselves prove a beneficial causal effect of the spike, or indicate a universally optimal supervision placement. Ultimate goal is a *future* fixed-budget anchor placement hypothesis, not a new adaptive method now.

## Outputs, operations, stopping

Create separate immutable attempts under `/nobackup/enzez/utk_spike_catcher_20261210/`; analysis `reports/utk_spike_catcher_20261210/` in repo on gpu04. CSV/NPZ data, exact snapshot hashes, vector-PDF/300-dpi PNG plots, reproducible scripts, 16-key registry and English report. Preserve all old training/results/reports/manuscript. As soon as a **genuine spike with actual recovery** completes, produce and report that first analysis without waiting for all keys; continue the fixed registry according to resources. Track actual host/GPU/PID/queue statuses, moderate/major captured counts, no-event counts and failures. Do not claim pending documentation is a live queue.

**Launch the bounded parallel campaign now if preflight permits; report actual trainer status.** This GitHub file alone does not start remote compute.
