# Codex execution task — SSR spike-as-facilitator counterfactual (UTKFace seed 5)

**Researcher authorization (2026-12-10):** Test whether a recoverable optimization excursion can **facilitate** subsequent age-relevant representation learning, rather than merely accompany numerical or prediction instability. This is **Paper 1 mechanism research** serving the eventual scientific goal of **fixed-budget supervised-anchor placement**, not a new adaptive algorithm. **Execute a bounded and auditable local counterfactual experiment** if the archived complete states can be safely restored. No new 30-epoch campaigns, final test inference, arbitrary GPU sweeps, or manuscript changes.

## Hypothesis and falsifiable question

**Facilitator hypothesis:** A transient high-error excursion may permit a qualitatively useful representation adjustment; suppressing the large update(s) could reduce the subsequent quality of the recovered state, despite preventing an immediate MSE spike.

Critical distinction: observed **reference-probe MSE spike** is not synonymous with "exploration", and limiting optimizer movement is not an intervention on the scalar spike alone. The causal effect measured here is **damping native parameter movement in a predeclared window**, with all other training factors as matched as possible. A result where the natural branch is better *could* support a facilitator interpretation; alternative optimizer/BN/head explanations remain. A result where damping is better (or both equal) weakens the strong facilitator hypothesis. Do not claim optimal latent structure, escaping a basin, or a universal placement rule.

## Preflight — inspect REAL source artifacts, not reconstructions

Source: the prospectively captured **UTKFace 5% / Plain ResNet-50 / FRONT+EVEN native W2S / seed 5 / epoch 1** MODERATE spike from `/nobackup/enzez/utk_spike_catcher_20261210/` and the matching report `reports/utk_spike_catcher_20261210/` (locate exact authoritative attempt/state paths from manifests; do not assume guessed path exists).

Previously measured completed optimizer updates:
- update **44**: recorded BEFORE `R=7.669139`, **already rising** relative to prior median `1.802274` (NOT a calm baseline);
- update **55**: sampled **PEAK R=40.261939**;
- update **59**: first return below update-44 R, `R=6.976909`;
- update **62**: return below preceding calm median, `R=1.677823`, if a full state exists;
- update **159**: post-recovery+100, `R≈1.0579`; same-run prospectively chosen non-spike control window begins at **159**.

Preflight:
1. Verify immutable **full model parameters, optimizer moments, BN buffers, scheduler, CUDA/Python/NumPy RNG, per-worker augmentation and DataLoader cursor states** at update 44 and at the control update 159, plus native source/recipe, the exact recorded sequence of labeled/unlabeled batches and augmentations. If a complete state is missing, do NOT invent or approximately reconstruct it. Report blocker and complete a read-only observational analysis instead.
2. Inspect whether an **earlier true calm pre-onset full checkpoint** (before the rise to R=7.669) exists in the rolling buffer. If so, include its state for *descriptive* geometry and note additional fork feasibility; keep the primary prespecified update-44 causal comparison unchanged. If not, explicitly label the causal test **damping escalation after the initial rise**, not "preventing the spike from beginning."
3. Audit live host/GPU/resource ownership and current 16-key spike catcher/RSNA jobs. Never kill, preempt or modify them; never overwrite original snapshots. Run fresh isolated attempts in a new folder. Only authorized free GPU(s) and sufficient quota.
4. Do a minimal disposable same-state resume parity smoke. On a native branch, confirm same next sample IDs, augmentation hashes, gradient/update order, and reference R for several steps against recorded source where possible; native GPU kernels may be nondeterministic. If the native fork FAILS to reproduce any qualifying spike in the prespecified window, label `NO_REPRODUCED_SPIKE_IN_FORK`; do not cherry-pick restarts or describe it as successful spike suppression. Report the full observed trajectory nonetheless.

## Precisely bounded 2×2 fork design

Run **4 local branch keys maximum** (distinct forks, not new seeds): the spike state and its previously declared non-spike state, each with a NATURAL versus DAMPED branch. Exactly one scientific attempt per key unless a neutral infrastructure failure, fully preserved. No additional damping coefficients or event searches.

**Spike fork:** restore identical complete captured update-44 state in BOTH branches. Apply treatment for the **next 11 native optimizer updates** (updates 45 through 55 inclusive; check archive's completed-update convention). Continue **identical native optimizer objective, sparse anchors, labeled-batch exposure, total number of updates, augmentation RNG protocol and input order** for at least 200 updates after fork, unless a genuine resource limitation documented beforehand. Analyze checkpoints at actual 55/59/62 when measured, +20/+100/+200 relative to same fork start; classify actual spike/recovery rather than presuming historical times.

- **A: NATURAL**: exact native Adam update and native labeled/unlabeled losses, original gradient clipping and regular training state.
- **B: DAMPED**: compute the same native loss/gradient/Adam step, then apply a **predetermined 0.25 multiplier to the parameter displacement** `theta_after_native_step - theta_before_step` only for the 11 treatment updates; restore `theta_after = theta_before + 0.25 * (theta_after_native - theta_before)`. Keep native Adam moments and optimizer step counter updated as they would under the computed native step, preserve BN forward updates and training-view RNG streams. Confirm how coupled weight decay is included; document that weight and moments now differ because subsequent gradients change. Do NOT lower learning rate globally, eliminate an unlabeled update, or change the anchor count. After update 55, both branches return to entirely native optimizer updates. Verify finite values and no unrecorded state modifications.

**Non-spike control fork:** restore same-run full state at **update 159** (fixed independently before seeing this counterfactual), and apply A/B for updates 160..170 inclusive (same 11-step treatment), then native continuation to the identical lag +200. If the original control also develops an actual spike under a fork, keep and relabel it; DO NOT select another convenient no-spike window after seeing the result.

This estimates the interaction between **timing context (spike-prone vs control)** and **damping**; differences in absolute phase, stage or prediction quality remain potential confounders. Use difference-in-differences as a *descriptive single-run contrast*, NOT a statistical estimate from independent seeds. Every branch consumes same supervised-anchor coefficient mass, labeled examples and optimizer-step count as its partner; damping alters parameter-update strength, which is the intentional treatment.

## Prespecified primary outcomes

- **Verification first:** Did A actually develop a large recorded excursion? Did B suppress the peak? Report actual trajectories, peak/return thresholds, no assumption of identical numerical paths or causal spike removal if this fails.
- **Task outcomes:** actual full-validation MAE at same completed update positions (not selected-best-test MAE), fixed 32-image reference R including per-image contributions, and target/prediction variance. At least at fork, +11, +15, +20, +100, +200 if feasible. Use exact common update ordinal and actual saved observations. Avoid unequal checkpoint selection.
- **Age-relevant representations:** identical >=256 predeclared validation images across all snapshots; fit ridge only on a **disjoint labeled-training set**, evaluate on fixed held-out validation, for each fork state. Report frozen-before readout MAE, refit ridge MAE, age-neighbor MAE, age-distance rank association, same-image CKA and RDM across states, effective rank, feature scale/collapse; layer3 and pooled-penultimate separately. Use a shared PCA basis only for same-run cross-stage comparisons and label fork cross-comparability carefully.
- **Bootstrapping signals:** frozen diagnostic weak-target MAE, signed bias, weak/strong agreement, oracle-versus-pseudo gradient differences and cos(g_s,g_u) on fixed offline diagnostic inputs (never labels in native updates).
- **State/numerical controls:** actual Adam moment norms, weight displacement, BN-buffer changes, regression-head readout and frozen-BN inference differences, latest supervised anchor and time since it. Keep full per-step measured R and event/anchor types. A parameter-damping effect is NOT the same as benefit caused by an R spike itself.

Primary scientific decision is **A vs B at common future update positions**, contrasted against **control NATURAL vs control DAMPED**. In particular, test whether a branch retaining the real excursion produces **better held-out age information after recovery** than the damped branch, beyond the ordinary damping effect seen at the no-spike window. If B does not actually prevent the spike, or A's spike does not reproduce, explicitly deem the facilitator test inconclusive and explain which mechanistic comparisons remain possible.

## Reporting and allocation connection

- Implement robust CPU-copy state restore / independent RNG/loader cursor reconstruction, isolation of read-only probe forwards and diagnostic gradients, smoke parity under native flags as far as technically feasible. Preserve precise hashes of fork source, parent states and outputs, and record numerical determinism limits. No fabrication/selection by end result.
- Save reproducible CSV/NPZ, actual 4-branch trajectories, fixed-age cohort features, metrics, status registry, vector PDF + 300dpi PNG visualizations; ideally one clear 2×2 figure comparing BEFORE → excursion window → common 200-step endpoint; geometry/age-probe plots and per-example data.
- Write new isolated root `/nobackup/enzez/utk_spike_facilitator_20261210/` and dedicated report `reports/utk_spike_facilitator_20261210/`. Do not change earlier spike catcher, saved 30-epoch results, fixed schedules, manuscript, or any running job.
- **Paper 1 allocation link (hypothesis only):** If natural excursion helps subsequent age-relevant learning, preventing every spike with extra supervision might be suboptimal; later corrections could be worth exploring. If damping has no downside or improves age structure, prevention may be beneficial. **No new fixed-budget BEFORE/DURING/AFTER schedule comparison is authorized by this task.** Such placement is a distinct next experiment requiring matched labeled budget and explicit approval.
- Report actual launch status (host/GPU/PID per key), completion, available checkpoint evidence, native-reproduction outcome, quantitative before/after and natural-vs-damped contrasts, control contrast, implications and unresolved causal distinctions. Committing this GitHub task file alone does not run compute.

**Proceed with the bounded four-fork study on available authorized GPUs after the preflight; otherwise report the exact blocker without inventing a fork.**
