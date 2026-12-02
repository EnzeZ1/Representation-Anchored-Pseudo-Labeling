# Codex task — supervision-gap shape + optimization drift pilot (3 paired seeds)

## Goal: IMPLEMENT AND LAUNCH, not just write a plan

> **Part A trajectory clarification (2026-12-02):** Please also read [tasks/PART_A_TRAJECTORY_WAVEFORM_CLARIFICATION.md](./PART_A_TRAJECTORY_WAVEFORM_CLARIFICATION.md). The primary Part A deliverable is an **actual per-step supervised-reference-loss trajectory with anchor markers**, not merely a mean gap-drift table. Inspect existing before/after anchor logs first; if intra-gap measurements are unavailable, do not invent curves or launch reruns without further approval. Do not disturb ongoing runs.

Test whether the **shape of supervision gaps** matters when labeled coverage and training budget are held fixed. Compare local irregularity (JITTERED-EVEN) and *front-heavy / back-heavy smoothed inverse-square anchor density* on **UTKFace 5%** and **RSNA Bone Age 5%**. Add lightweight **supervised-reference-loss drift diagnostics** so we can study *how* schedules differ, not only their final MAE.

This is a new exploratory experiment. It is **NOT** a dense-alpha sweep, NOT a new UCVME experiment, NOT the prior extra-batch Dense-FRONT/EVEN/BACK design, and NOT a request to restart prior experiments. Do not mention submission IDs, private reviews, manuscript text, or protected datasets in GitHub.

### Pilot matrix

- Methods: **canonical Plain Uniform** weak-to-strong consistency (`L_u`) + direct supervised MSE (`L_s`); **do not** silently switch to a different regression/uncertainty-aware objective.
- Datasets: **UTKFace 5%** and **RSNA 5%**.
- Backbones: pretrained **ResNet-50**, **DINOv2 ViT-S/14**.
- Seeds: **0, 1, 2** only, paired across schedules and within each dataset/backbone.
- Training length: **30 epochs**; **no early-stop changes**; validation chooses best checkpoint, then evaluate final test once per run.
- Expected original Plain sparse-placement budgets per epoch (verify against actual AS-RUN provenance on the server):
  - UTKFace: **U=563 unlabeled/main optimizer updates**, **M=29 labeled anchors** (one full labeled pass).
  - RSNA: **U=1348 unlabeled/main optimizer updates**, **M=71 labeled anchors** (one full labeled pass).
- Supervision coefficient: **1.0 only at those M anchors**, **0 otherwise**; unlabeled loss at every optimizer step, same `lambda_u` as matched historical scheduling experiment; no extra labeled batches or optimizer updates. **Do not use the previously tuned DENSE alpha values** (RSNA α=0.25/1.0 or UTKFace α=1.0).
- Five schedule conditions: `even`, `jitter8`, `jitter16`, `power_front`, `power_back`.
- **Total 5 × 2 datasets × 2 backbones × 3 seeds = 60 condition-runs.** If the historical EVEN condition is source/config compatible, reuse its finalized MAE as a comparator; for strictly comparable new drift instrumentation, run the `even` diagnostic counterpart too. **Never invent a baseline or silently combine incompatible campaigns.**

Run all 3 seeds for this pilot. **Do not automatically add seeds 3–5 or other settings**; researcher will decide whether to expand after reviewing the pilot results.

## 1. Exact, reproducible schedule definitions

Use **zero-based** optimizer positions in each epoch and exactly M *distinct* anchors in `[0,U-1]`.

### Baseline EVEN

Match the historical midpoint definition:
```python
S_even = [int((j + 0.5) * U // M) for j in range(M)]
```
This must be identical to the prior fixed-budget EVEN scheduling definition. Check UTKFace original `supervised_spacing_decoupling.py` and RSNA actual source/artifacts.

Define cyclic step distances between successive anchors, including the last anchor to the first anchor in the next epoch:
```python
d_even = [S_even[j+1] - S_even[j] for j in range(M-1)]
d_even.append(U - S_even[-1] + S_even[0])
assert len(d_even) == M and sum(d_even) == U
```
The number of unlabeled-only steps in each gap is `h_j = d_j - 1`. The theory-aligned *descriptive statistic* is `H_gap = sum(h_j*h_j for j in range(M))` (the empirical test MAE is not guaranteed to be ordered by this bound term).

### JITTERED-EVEN: q = 8 and 16

Perturb the **gap durations**, not extra supervised weights. Preserve the first and last anchor phase and the exact total step budget. Pair up the first M-1 cyclic gap indices by a deterministic seed-dependent shuffle (the last cyclic gap is left untouched); within each pair, add `+q` to one distance and `-q` to the other. Use an RNG stream independent of model/data/augmentations and keep the pairing **and signs identical across q=8 and q=16** for each dataset/seed:

```python
def jittered(U, M, seed, q):
    import numpy as np
    s = [int((j+0.5)*U//M) for j in range(M)]
    d = [s[j+1] - s[j] for j in range(M-1)]
    d += [U - s[-1] + s[0]]
    assert (M-1) % 2 == 0  # M=29 or 71
    rng = np.random.default_rng(
        np.random.SeedSequence([0x4A495454, U, M, seed])
    )
    order = rng.permutation(M-1).tolist()
    for a,b in zip(order[::2], order[1::2]):
        sign = 1 if rng.integers(0,2) else -1
        d[a] += sign*q
        d[b] -= sign*q
    assert min(d) >= 1 and sum(d)==U
    out = [s[0]]
    for dist in d[:-1]:
        out.append(out[-1] + dist)
    assert len(out) == M and len(set(out))==M
    assert out == sorted(out) and 0 <= out[0] and out[-1] < U
    assert out[0] == s[0] and out[-1] == s[-1]
    return out
```

The `q=0` case must exactly reproduce EVEN. For q=8 and q=16, calculate the *actual* `H_gap` from the final integer schedule; do not assume an approximate closed-form equality. Keep anchor positions the same in every epoch for a given seed.

### INVERSE-SQUARE-STYLE FRONT and BACK

We want *gradually* denser supervision at the beginning, then sparser later, **and its exact time reverse**. This must **not** be the earlier pure FRONT/BACK clustered-at-end schedule.

Specify a **smoothed, bounded inverse-square anchor density** over normalized epoch time `x=t/U ∈ [0,1]`:

```
w_front(x) ∝ 1/(x + c)^2,     c = 0.5    (fixed pilot choice)
w_back(x)  = w_front(1-x)
```

Using the inverse CDF for `w_front`, choose midpoint quantiles:
```python
def power_front(U, M, c=0.5):
    x0 = 1.0 / c
    delta = x0 - 1.0 / (1.0+c)
    anchors=[]
    for j in range(M):
        p=(j+0.5)/M
        x=1.0/(x0-p*delta)-c
        anchors.append(int(np.floor(U*x)))
    assert len(anchors)==len(set(anchors))==M and 0<=anchors[0]<=anchors[-1]<U
    return anchors

def power_back(U,M,c=0.5):
    return sorted(U-1-t for t in power_front(U,M,c))
```

(Ensure NumPy is imported in actual code.) These have exactly M anchors and a **9:1 ratio of endpoint anchor density** under the continuous weighting; they are not proportional to literal `1/i^2` from i=1, which would collapse most anchors into the first few steps. Do **not** tune `c` in this 3-seed pilot.

Because `power_back` is the exact time reverse, the two schedules must have **identical cyclic gap-length multisets and identical `H_gap`**, despite different positions in the learning trajectory. This is a scientifically important pair: differences between their performance cannot be explained by `sum(h^2)` *alone*.

**All schedule definitions should be unit-tested for (U,M)=(563,29),(1348,71), each seed 0/1/2, uniqueness, range, count, consistency across epochs, matched cyclic gap statistic for power_front/back, and exact q=0→even identity.**

## 2. Training controls (non-negotiable)

The only intended difference across the five conditions is **which optimizer steps include `L_s`**, with:

```
if t in anchors:
    loss = L_u(x_u_weak, x_u_strong) + L_s(labeled_batch_j)
else:
    loss = L_u(x_u_weak, x_u_strong)
# one backward and one optimizer step per t
```

- Match **total optimizer updates, unlabeled batches/examples, M supervised anchor updates, and precisely M labeled batch exposures per epoch**; keep each labeled sample sequence aligned with anchor index j across schedules.
- Match train/validation/test split manifests, target normalization, model initialization, optimizer/scheduler, gradient clipping, augmentation transformations, batch size, loss reductions, pseudo-label computation and per-seed training budget exactly within dataset/backbone.
- Use seed-separated DataLoader/augmentation streams and independent schedule RNG so a changed anchor position does NOT shift unlabeled minibatch order or augmentation randomness. For a true paired contrast, make deterministic per-sample augmentations where needed; audit sample IDs and digests. Avoid silently asserting that augmentation draws are matched if only seed is matched.
- **Do not cycle the labeled loader within an epoch**: precisely one pass, M labeled batches for both datasets; one unlabeled pass, U updates/epoch. Refuse unexpected loader lengths, batch-size mismatches, or extra native supervised steps.
- Keep each condition's output isolated; do not modify/delete old runs, Q1 artifacts or the published/paper-only release. Save full source/config/git SHA, command, seed manifests/digests, numeric anchor indices and cyclic gap lengths for each condition.

## 3. Mechanism diagnostic A: supervised-reference-loss drift

The main research question is whether jittered or gradually nonuniform supervision changes **reference supervised loss drift** during unlabeled-only intervals, and how much a supervised anchor corrects it.

- Construct a **fixed small reference probe** (e.g., 32 or 64 images) from each seed's validation set, held constant across schedules, backbones and epochs. **No probe gradient or optimizer update, and no probe-based schedule or alpha tuning.** Do not use test data in diagnostics.
- In diagnostic epochs **1, 5, 10, 20 and 30**, record `R(theta)` at each anchor *immediately before* and *after* the optimizer update, and at the start/end of each gap where feasible. Optionally log a sparser every-20-steps sample for the time-series plot. `R` is the same supervised regression loss on the fixed probe; also track original physical target units if convenient.
- Always use `torch.no_grad()`, `eval()`, then restore training mode and all relevant RNG states. Guard against instrumentation altering the optimizer trajectory, shuffled data order, BatchNorm running statistics, dropout state, and model gradients. Run a **diagnostic-on vs diagnostic-off deterministic smoke comparison**, at least over early steps, and establish numerical identity (or document a discrepancy before formal launches).
- Per gap `m`, compute `drift_m = R(theta_pre_anchor_m) - R(theta_post_previous_anchor)` (use true consecutive anchor states and handle first/last epoch boundaries carefully; do not synthesize an empirical wrap-around). For each anchor compute `correction_m = R(theta_post_anchor_m) - R(theta_pre_anchor_m)`; negative values mean an immediate reduction in reference loss.
- Report interval length vs drift; fraction of intervals with positive drift; severity/long-gap stratification; reference-loss trajectory by epoch and schedule. Distinguish noisy measured drift from the theory's upper-bound penalty `H_gap`. Gradient cosine on selected checkpoints is optional only if it does not change optimization or materially slow the pilot.
- Log the runtime overhead of diagnostics; prioritize scientific train/eval compatibility and all five schedules over overly expensive probes.

## 4. Statistical comparison and what counts as an interesting result

- Compare **test MAE** (years on UTKFace, months on RSNA), best validation epoch, R², mean±sample SD (n=3), plus paired per-seed differences against EVEN and full seed-level tables. With n=3, do not overstate statistical significance; note that these are exploratory pilots.
- Plot **(A) reference supervised-loss trajectories; (B) per-gap drift vs h; (C) mean/test MAE and empirical drift vs `H_gap`** for each dataset/backbone. Put distinct datasets/units in different panels or clearly labeled graphics. Use simple separate figures for each if clearer.
- Interpret `power_front` and `power_back` as an especially useful matched-gap statistic contrast: same M/U/`H_gap`, different temporal order. Any difference suggests order-dependent dynamics beyond the single bound term, not that the theorem is mathematically false.
- Analyze JITTER8/16 as fixed-budget perturbations of EVEN; check whether performance is monotone, nonmonotone or unchanged, and whether gap drift tracks `H_gap`.
- Do not treat an observed temporal association as proof of pseudo-label error accumulation. Do not automatically add additional alpha values, methods, ratios, or seeds 3–5.

## 5. Implementation, GPU launch, and deliverables

1. Inspect the **actual as-run server training code and stored manifests**, NOT merely file names or this public archive. Historical code clues:
   - `essential_code/shared/training/supervised_spacing_decoupling.py` (UTKFace anchor protocol);
   - `essential_code/shared/training/canonical_uniform_frequency.py` (UTKFace Uniform loss and optimizer);
   - `essential_code/shared/training/rsna_bone_age_uniform_formal.py` (RSNA canonical Uniform);
   - existing RSNA fixed-budget placement worktree/artifacts if available.
   This public `essential_code/shared` archive is deduplicated across profiles and **is not guaranteed to be directly runnable as a unified package**.
2. Implement separate new **schedule generator + tests + isolated trainer + queue/launcher + aggregator** in a dedicated experimental worktree. Reuse historical scientific config exactly, changing only anchor positions and read-only diagnostics. Run preflight for both datasets/backbones; record provenance.
3. Independently check free GPU indices on available research hosts (gpu01/gpu02/gpu04 as appropriate); **do not assume previous idle GPU reports remain current**. Avoid interfering with any other user/process. Safely queue the 60 condition-runs using available physical GPUs, with at most one training job per verified free GPU and persistent detached workers. Do not launch duplicates or override old artifacts.
4. **Actually launch** eligible jobs after preflight if access is authorized. Verify processes with real PIDs/`nvidia-smi`, nonempty logs and saved status. **Do not falsely claim any run has started** if SSH/GPU/data access is unavailable.
5. Report `host | GPU | dataset | backbone | schedule | seed | PID | progress | log path`, remaining queued count and failures, plus later results and source/config hashes. If preflight reveals a schedule incompatibility, fix the new implementation and report it rather than altering historical definitions without notice.
6. Results and plots can remain on server private storage. Do not publish images, restricted data, patient information, private paths with credentials, raw test predictions, or under-review manuscript material in the public repo.

**Pilot success criterion:** provide an auditable, controlled 3-seed comparison for both datasets and two backbones; characterize whether jitter severity and time-reversed inverse-square density change MAE and drift. **Researchers will decide later whether the effect justifies adding more seeds.**
