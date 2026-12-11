# Codex experiment — UTKFace: does supervised correction decouple from weak–strong consistency?

**Authorization:** bounded, local, mechanistic UTKFace-only test for a possible Paper 1 extension. Do not do an additional schedule sweep, a new pseudo-label objective, RSNA, DINOv2 training, test inference, or manuscript edits. Report **negative findings** plainly. The goal is to test a precise hypothesis, not prove it by selecting convenient examples.

## Scientific hypothesis and falsifiers

Let `f_theta(x_s)` and `f_theta(x_w)` be the same trainable ResNet-50 regressor's predictions for the fixed strong and weak views of the **same unlabeled input**. Define
- `r_i(theta)=f_theta(x_s_i)-f_theta(x_w_i)`, `q(theta)=mean_i r_i^2` (mathematical, fully differentiated *value*).
- `c_i(theta)=(f_theta(x_s_i)+f_theta(x_w_i))/2` (common prediction level).
- Native unlabeled **semi-gradient** `g_u=2 mean_i r_i grad_theta f_theta(x_s_i)`, weak target detached; complete gradient of q is `g_q=2 mean_i r_i [grad f_theta(x_s_i)-grad f_theta(x_w_i)]`. Native supervised gradient `g_s=grad_theta MSE(f_theta(x_l),y_l)`.
- `A` is a **joint supervised+unlabeled update** (`g_u+g_s`, as in the as-run native recipe); `U` is unlabeled-only.

If a supervised update moves both predictions by a common amount (`delta f_s ~= delta f_w`), it can improve absolute age predictions with little change in `r` or `q`. But shared parameters, optimizer state, BatchNorm/dropout and the detached weak target can couple the actual update dynamics. A pure **final linear-head bias shift** is an exact algebraic example: `r` and `q` invariant, while `g_u` can have a nonzero head-bias component `2 mean(r)`; this is a *semi-gradient*, not `grad q`. Therefore do not confuse invariance of scalar q with a zero native update vector.

Pre-register the competing outcomes:
1. **Partial decoupling:** supervised-only update improves age/label MSE and changes common prediction level much more than pair residuals; `q` remains near unchanged on a fixed probe. This can be true in some states but not others.
2. **Substantial coupling:** supervised updates materially change `r/q` and/or U updates materially change age correctness; local AU-vs-UA differences not explained by scalar q.
3. **No robust state-invariant pattern:** changes depend on state, batches, augmentation, and optimizer; no generic schedule mechanism claim. Never infer causality of spikes or long-run test generalization from local forks.

## A. Strict preflight and checkpoint selection

- Work from repo `EnzeZ1/Representation-Anchored-Pseudo-Labeling`, branch `experiments/supervision-gap-shapes-pilot-20261202`; verify exact deployed native source and UTKFace 5% protocol before any forward pass. Prior audit `reports/utkface_relative_pseudolabel_diagnostic_20261211/REPORT.md` has verified UTKFace checkpoints/cohort info. Earlier spike audit `reports/utk_spike_catcher_20261210/` (gpu01) contains real full model/Adam/BN/RNG states. Read actual paths and manifests; do NOT assume current repo working source equals historical bundle.
- **Bounded selection**: at most 3 prespecified mature checkpoints (EVEN, seeds 0/1/2) for deterministic *gradient/finite-step* diagnostics, plus up to 3 authenticated full training states: seed-5 W2S pre-spike update 44, recovery +100 update 159, and an available predetermined nonspike same-run control state (if hashes and state files verified). Mature best.pt is model-only: do not claim it has native optimizer state. If a proposed full state is unavailable, report and omit; do not restart original runs or manufacture a resumed state.
- Use fixed, prespecified UTKFace train-labeled and train-unlabeled IDs; include labels of unlabeled images **only for retrospective error diagnostics** on an entirely separate fixed probe, never for training gradients or branch decisions. At least 128 unlabeled evaluation images where available; preserve weak/strong view tensors, 32-image labeled batch, seed-specific normalization and ID hashes across branches. Do not use test split or test labels. Avoid tiny 32-image fixed validation probe as sole age-correctness criterion. Record model/optimizer hashes, batch provenance, BN/dropout mode and source revisions.
- Isolated report directory, preserve all original checkpoints and trainers. Verify idle resources before any bounded fork. No new 30-epoch runs; all newly trained branches <= 8 optimizer updates. Do not run optional extra states without a documented reason.

## B. Exact algebra and gradient audit (no training required)

1. On a small analytic toy with learnable additive bias, show numerically that shifting the shared final head bias by +10 years changes point predictions, leaves recomputed `r` and `q` unchanged in **eval mode** on fixed tensors, while `g_u,bias=2mean(r)` and `g_q,bias=0` (unless mean(r) happens to be zero, in which case pick or report an alternate nonzero-residual fixed batch, without outcome cherry-picking). Show an independent labeled-batch supervised age MSE can change under the shift.
2. On the real fixed view batches at each selected checkpoint, compute `g_s`, `g_u` (stopgrad), `g_q` (FULL gradient of value q), parameter-group norms and cosines; particularly `head.bias`, `head.weight`, `backbone`. Verify identities for bias gradients and report `||g_u-g_q||` rather than claiming g_u equals grad q. Report when head bias residual mean is close to zero.
3. Predict first-order changes in `r_i` and `q` under **isolated** hypothetical `-epsilon g_s` and `-epsilon g_u`, using Jacobian-vector products on frozen fixed tensors. Independently compare to actual parameter-perturb-and-re-evaluate finite differences for at least two small epsilons; no Adam here. This is diagnostic SGD geometry, not native Adam dynamics.
4. For each gradient perturbation, report changes in `mean(c)`, `r` RMS, `q`, prediction MAE/MSE versus hidden-age annotations on the sealed probe; distinguish function-value changes from gradient-field changes. Treat q as full recomputed fixed-view value; preserve BN buffers and RNG. Explicitly define normalized versus years units, restoring physical years for MAE.
5. **Batch/BN safeguards:** calculate primary algebra and gradient results in eval mode with fixed views (dropout disabled, BN frozen). Then, if feasible, run a separate clearly labeled native train-mode analysis where BN updates and dropout randomness are controlled. Do NOT mix eval-mode and train-mode gradient magnitudes. If train-mode batch effects prevent an interpretable exact gradient comparison, report the limitation instead of silently suppressing it.

## C. Tiny native short-fork interaction experiment (ONLY authentic full states)

At each authenticated full-state checkpoint (max 3), clone full model, Adam optimizer, BN and RNG into **isolated** branches. Predetermine two unlabeled batches U1 and U2 (fixed native weak/strong tensors) and one labeled batch L, with the same actual labeled examples and augmentation tensors across branches. Keep native optimizer, LR and weight decay, model.train() BN/dropout behavior, and no extra optimizer steps.

- Branch `A-U`: step1 `L_s(L)+lambda L_u(U1)`; step2 `L_u(U2)`.
- Branch `U-A`: step1 `L_u(U1)`; step2 `L_s(L)+lambda L_u(U2)`.
- Both branches consume **2 optimizer steps**, the same two unlabeled batches, and exactly one supervised batch. Include one diagnostic `U-U` baseline (zero supervised budget, explicitly not a budget-matched competitor) if affordable.
- To isolate a cleaner ordering effect, also try a separate repeated-U-batch control in which both steps use the same U sample/view tensors; do NOT conflate differences due to moving supervision onto a different unlabeled batch with a mathematical commutator. Keep exact matching RNG states or use recorded deterministic dropout masks where possible; quantify numerical nondeterminism via one identical-branch repeat if feasible.
- Evaluate identical fixed **eval-mode** probes at start, step1, step2 and after at most 6 additional matched unlabeled-only updates (total per fork <= 8), recording age MAE/MSE on held-out offline *train-unlabeled* diagnostic labels, q, average c, residual distributions, and BN-buffer displacements. No test inference; never use diagnostic labels for updates or policy.
- Do **not** interpret local 2–8 step differences as final test MAE improvements, nor infer an optimal early/late allocation from one event-centered seed. Mark all event-centered comparisons selected and exploratory.

## D. Decision/report (English)

Create `reports/utkface_anchor_consistency_decoupling_20261211/REPORT.md` and reproducible scripts/CSV/plots with exact provenance and per-state tables. Answer **directly**:

1. Can supervised corrections improve absolute prediction while weak–strong q barely changes? At how many verified states? State and batch sensitivity?
2. Does native stop-gradient generate a nonzero bias-direction update even though the recomputed q is exactly common-shift invariant? Distinguish numerical toy certainty from observed empirical prevalence.
3. How often does a supervised update change discrepancy, versus an unlabeled update changing age correctness? Compare relative magnitudes and finite-difference predictions, with scale caveats.
4. Is there any consistent, reproducible AU-vs-UA local interaction under strict budget matching, beyond trivial batch/optimizer effects? If not, say so.
5. **GO/NO-GO** for using *partial functional decoupling / stopgrad vector-field discrepancy* as a possible Paper 1 theory extension. Distinguish previously known algebra from a genuinely SSR-specific, predictive placement result. Recommend no broader campaign unless a precise prediction passes the tiny test.

Bounded code and forks only after live preflight. No new losses, new benchmark sweeps, results edits, or extrapolation to generalization. Executing this spec requires a separate operational Codex/cluster session; merely committing this task does not launch it.
