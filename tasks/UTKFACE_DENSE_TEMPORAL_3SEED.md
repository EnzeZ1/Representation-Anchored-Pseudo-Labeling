# Codex task: UTKFace dense temporal supervision — implement and launch (3 seeds)

**Action requested:** Read this file, inspect the *actual runnable local training repositories* on `gpu02` and `gpu01`, implement the isolated experiment, and **start the jobs** if you have authenticated access. Do not stop at a proposed plan. If you cannot reach the servers, clearly report that limitation and provide exact runnable launch commands; never claim jobs have started without verifying PIDs and logs.

## Objective

Test whether **the temporal placement of an extra fixed budget of labeled minibatches** matters *after the baseline SSL loop is already dense*. This is not an alpha sweep, and must not be described as comparing sparse EVEN with a differently weighted dense baseline.

**Experiment matrix: 18 jobs = 3 schedules × 2 backbones × 3 paired seeds.**

- Dataset: **UTKFace, 5% labels**; use the original canonical split manifest for each seed.
- Backbones: pretrained **ResNet-50** and **DINOv2 ViT-S/14**.
- Seeds: **0, 1, 2**; pair seeds across the three conditions.
- Protocol: **30 epochs**; **563 unlabeled/optimizer steps per epoch**; **29 extra labeled minibatches per epoch**.
- Base loss at every step: `L_u + 1.0 * L_s(base_batch)`.
- Additional loss at each of exactly 29 selected steps: `+ 1.0 * L_s(extra_batch)`.
- Same supervised MSE definition, `lambda_u=1`, `r=1`, weak/strong transforms, optimization, pretrained weights, LR schedule, batch size, gradient clipping, validation-selection rule and data transforms as the established canonical UTKFace Uniform SSR experiment. Do **not** change any historical scripts in place.

Define zero-based extra-anchor step indices **identically every epoch**:

```python
U, L = 563, 29
S = {
    "dense_front": list(range(L)),
    "dense_even": [int((j + 0.5) * U // L) for j in range(L)],
    "dense_back": list(range(U - L, U)),
}
assert all(len(x) == len(set(x)) == L for x in S.values())
```

At each step `t`, do exactly **one backward pass and one optimizer step** on the **sum** of applicable terms:

```python
loss = loss_u + loss_s(base_labeled[t])
if t in S[schedule]:
    loss = loss + loss_s(extra_labeled[next_extra_index])
clip_and_step(model, optimizer, loss)  # exactly once
```

Do **not** average the base and extra supervised losses, increase optimizer steps, change alpha by schedule, or use `front/back`-specific learning-rate schedules.

All 3 conditions must have, **per epoch**:

- 563 unlabeled batches and **563 optimizer steps**;
- 563 **base labeled** batches (recycled as needed) and **29 extra labeled** batches (one traversal): **592 labeled-batch exposures**;
- supervised coefficient mass `563 + 29 = 592` and exactly the same `L_u` formulation.

These new dense variants are *not* exposure-matched with historical sparse EVEN (29 exposures) or pure DENSE (563 exposures), so only compare the three new conditions as strict matched-exposure timing contrasts.

## Reference implementation / reproducibility safeguards

Inspect the **server-local** runnable copy and cross-check the archived references in this repo:

- `essential_code/shared/training/canonical_uniform_frequency.py`
- `essential_code/shared/training/supervised_spacing_decoupling.py`
- `essential_code/shared/scripts/run_supervised_spacing_front_even_back.py`

The `essential_code/shared` archive is not a guaranteed executable unified source tree. Verify active training entrypoints, import paths, frozen manifests, optimizer defaults and availability of UTKFace data/weights from local provenance. Use a new isolated trainer, launcher and output directory; **preserve all existing experimental code, running jobs and artifacts**.

Crucial pairing requirement: use independent, deterministically seeded and auditable labeled **base** and **extra** minibatch streams. For each backbone/seed, the streams (sample order and augmentations) and unlabeled stream must be consistent across FRONT/EVEN/BACK regardless of when an extra batch is consumed. Guard against DataLoader-worker RNG coupling, inadvertent extra-stream consumption from shared iterators, and per-condition seed drift. Persist anchor indices, batch/sample identity digests and RNG provenance. If strict alignment cannot be guaranteed, document what is and is not matched instead of claiming an exact controlled contrast.

Preflight: assert `U=563,L=29`, 29 distinct extra steps, 592 exposures, 563 updates, identical configurations, expected per-seed canonical manifests, isolated outputs, and one-step smoke tests for both backbones. Test full gradient construction at extra and non-extra steps.

## Resource allocation and start

Available capacity **reported by the researcher** (must independently verify with `nvidia-smi`, not assume current availability):

- `gpu02`: up to **8 free GPUs**;
- `gpu01`: up to **4 free GPUs**.

If verified, use a persistent job queue with **up to 12 concurrent runs**, automatically scheduling the remaining **6**. Prefer seed-paired host placement:

- `gpu02`: seeds 0 and 1 (12 jobs; 8 active / 4 queued);
- `gpu01`: seed 2 (6 jobs; 4 active / 2 queued).

Discover the actual free **physical GPU indices**; never hard-code free IDs or displace other jobs. Check code, environment, data, CUDA and artifact compatibility on each host. Use the working local Python env. Run detached/persistent after disconnect, with per-host, per-GPU workers that safely claim jobs; detect failures, avoid silent retries, and never run two jobs on one occupied GPU. Do not modify any paper-only release branch.

Suggested *new* output root, only if absent: `artifacts/dense_temporal_utkface_5pct_20261201/`. Freeze git SHA, exact source SHA256, config hash, full launch argv, GPU/host, PID, seed split digest, batch-stream digests, schedule indices, detailed epoch logs and run status.

**After launching**, verify with actual `nvidia-smi` output, running PIDs, and nonempty progressing logs. Report a compact live table with `host | physical GPU | seed | backbone | schedule | PID | status | log path`, count of queued jobs, source SHA and output root. If nothing can be started, report the precise access or reproducibility blocker.

## Evaluation / deliverables

Select checkpoint by **validation MAE only** (30-epoch selection); evaluate held-out test exactly once per completed run. Record MAE, R², chosen epoch, losses, exact labeled/unlabeled exposure and step counts. Aggregate paired `FRONT − EVEN` and `BACK − EVEN` test MAE by backbone/seed, plus mean, sample SD and appropriately qualified paired CIs for n=3. Lower MAE is better. Do not select alpha or claim superiority based on the test split.

Outputs required: (1) independent implementation/launcher, (2) preflight checks, (3) verified job launch report, (4) reproducible output/config manifest, and (5) results aggregation script/report. Keep all protected data, credentials and private paths out of GitHub commits.
