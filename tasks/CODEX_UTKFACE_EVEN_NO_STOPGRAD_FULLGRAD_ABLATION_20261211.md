# Codex execution task — UTKFace EVEN, remove weak-view stop-gradient (three seeds)

**Authorization:** Run a controlled **UTKFace 5% / Plain Uniform SSR / ResNet-50 / EVEN** ablation, replacing the native detached weak teacher with **full-gradient weak–strong consistency**. The researcher explicitly authorizes the three-seed 30-epoch training experiment. Do not expand to other schedules, DINOv2, datasets, hyperparameter sweeps, altered loss strengths, or other methods. Do not modify original experimental runs, research source, dataset, or manuscript.

## One scientific intervention only

Native formulation:
```python
with torch.no_grad():
    weak = model(xuw).detach()
strong = model(xus)
loss_u = ((strong - weak)**2).mean()
```

Intervention (same tensors, same order of forwards, same loss scale):
```python
weak = model(xuw)           # NO no_grad, NO detach
strong = model(xus)
loss_u = ((strong - weak)**2).mean()
```

Use `loss_total = loss_u + loss_supervised` at exactly the same supervised anchor positions, otherwise `loss_u`. Keep lambda_u=1, the weak/strong *input augmentations identical to the original protocol*, and preserve the native forward order (weak, strong, labeled) including BatchNorm/dropout effects. This is **NOT** weak-to-weak and NOT removing augmentations. It changes only whether gradients propagate through weak-view predictions; all scalar loss values before optimizer stepping should match when initial state/RNG/batches match.

The relevant checked-in reference is `essential_code/shared/training/canonical_uniform_frequency.py`, specifically `uniform_losses`, and `essential_code/shared/training/supervised_spacing_decoupling.py` for `anchor_steps("evenly_interleaved", U, L, seed, epoch)`. However, historical scientific artifacts can have deployed frozen source snapshots: **first identify and use the exact source bundle and protocol that produced the verified UTKFace EVEN baseline**. Do not silently replace native as-run code with a different current version. Keep a single isolated source copy of that baseline with the minimal conditional `detach_weak=False` intervention. Archive source diff and hashes.

## Preflight: strict matched experimental design

- Dataset UTKFace 5% labeled, seeds **0,1,2**, canonical manifests and labeled/unlabeled/val/test cohorts. Native Plain SSR ResNet-50 ImageNet-V1 initial weights, model head/dropout, same model initialization seed.
- Schedule: **EVEN** with U=563 optimizer steps and 29 anchored joint updates each epoch, for 30 epochs (16,890 total optimizer steps; 870 labeled minibatch exposures). Never add A as an extra optimizer step; remaining updates are unlabeled-only. Match exactly the previous EVEN baseline as-run anchor positions and labeled batch IDs, with recorded schedule files; same data order, augmentation RNG protocol, batch size 32, weak and strong views, target normalization, validation and model-selection policy.
- Keep optimizer Adam LR=1e-4, weight decay=0.001, beta/epsilon native defaults, StepLR step_size=10 gamma=.1, clipping grad norm=5, dropout=.2, train-mode BatchNorm, `lambda_u=1`, no EMA, no reliability weighting, no change in exposure. Record hashes and actual runtime for every seed.
- Existing verified historical EVEN baseline: seed-matched 30-epoch **test MAE mean 6.8003 ± 0.1416 years (sample SD)**, but check authoritative per-seed metrics, source provenance, manifest and code hashes rather than assuming comparability or regenerating baseline.
- Verify no concurrent duplicate run of these scientific keys, check GPU memory headroom (the full-gradient weak forward retains a graph and uses extra VRAM), maintain an isolated new worktree/runtime, queue, attempt directory and report root. Do not interrupt existing training. A deterministic/backend mismatch with historical runs must be disclosed; no bitwise identity claim for native nondeterministic CUDA.

## Mandatory loss/gradient sanity tests BEFORE full runs

1. From *identical* model state, optimizer state, RNG, weak/strong/labeled tensors and batch order, compare detached and full-gradient forward predictions and scalar `loss_s`, `loss_u` values **before stepping**: they must match within numerical tolerance.
2. Verify the detached version's head-bias gradient is `2 * mean(strong-weak)` (plus identical supervised gradient when anchored), while full-gradient unlabeled head-bias gradient is approximately 0; the two full gradient vectors must differ. This is the central mathematical contrast, not a desired performance outcome.
3. Confirm weak view receives a nonzero autograd path in full-gradient mode; confirm no change to weak/strong augmentation identities, sample order, batch counts, anchor positions, BatchNorm forward order or RNG consumption. Record any unavoidable implementation difference.
4. Perform a single bounded OOM/finite-grad dry run (no prolonged new training); ensure optimizer state is restored for actual runs, or explicitly restart from a clean seed if dry-run changed it.

## Run and evaluate

- Run exactly 3 full **30-epoch** no-stopgrad EVEN seeds 0,1,2, with status/exit verification, collision-safe output paths, checkpoint hashes and recovery handling. Save per-epoch train supervised MSE, unlabeled consistency MSE, validation MAE and R², best epoch, anchor count, parameter/gradient finiteness. No automated extra seeds, reruns or hyperparameter tuning; failed attempts must be labeled and resuming must verify full optimizer/BN/RNG state.
- Choose best checkpoint by **validation MAE only** exactly as in the historical baseline. Perform **one final test evaluation per completed seed** on that selected checkpoint, and only after model selection is frozen. Record final test MAE (years), R², seed-level paired differences to historical EVEN; use **sample SD ddof=1** for mean ± SD. No test feedback for tuning or restart decisions.
- Compare baseline vs new runs on validation learning curves, selected epoch and final test. Report whether removing stop-gradient improves, harms, or is inconclusive under n=3; avoid small-n significance assertions. Distinguish measured performance from algebraic stop-grad property, and quantify potential BN/optimizer/numerical confounders.
- Supplementary mechanistic metrics ONLY when cheap and fixed in advance: on a fixed held-out **train-unlabeled** diagnostic cohort, report end-of-epoch weak–strong q, weak prediction SD, common prediction mean/SD, and (for offline analysis only) weak age MAE if hidden annotations accessible. These are auxiliary diagnostics, no test leakage and no changes to training. If resource cost is substantial, skip these; do not delay the three runs.

## Deliverables

Create isolated English `reports/utkface_even_no_stopgrad_20261211/REPORT.md` plus per-seed CSV metrics, configurations, verified schedules, source diff and hashes, plots of validation trajectories, output/exit records, and an exact native-baseline comparison. The report's first paragraph must answer: **Does full-gradient weak–strong consistency outperform the original detached-weak EVEN under a matched fixed supervision budget on UTKFace?** Include limitations, unexpected behavior, and a GO/NO-GO recommendation for whether to broaden this ablation, but launch no further campaign.

**Important:** This task file is only an executable instruction for the operational Codex session; committing it to GitHub does not itself start cluster training.
