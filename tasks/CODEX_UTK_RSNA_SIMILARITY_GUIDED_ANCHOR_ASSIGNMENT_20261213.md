# Codex — Similarity-guided supervised anchor assignment, UTKFace + RSNA

Researcher authorization: run the small two-dataset experiment below. This supersedes the proposed UTKFace-only assignment task. Goal: determine whether matching existing labeled supervision to related unlabeled learning contexts reduces effective learning difficulty and improves SSR at fixed supervision budget. Keep the existing loss, backbone and EVEN positions. No new objective, architecture, active labeling, or unrelated sweep. Execute on the operational cluster; do not disturb active jobs.

## Design

Datasets: UTKFace and RSNA bone age, 5% labeled, Plain SSR, ImageNet-pretrained ResNet-50, seeds 0/1/2, 30 epochs. Use 3 arms per dataset/seed (18 new runs total):
- RANDOM-EVEN: original native shuffled labeled minibatch order (identity permutation of the original shuffled loader).
- MAXMATCH-EVEN: assign labeled minibatches to unlabeled blocks by maximum total representation similarity.
- MINMATCH-EVEN: minimum total similarity, directional negative control.

Start from the verified historical centered-EVEN native protocol and frozen as-run source for each dataset. UTKFace historical reference 6.8003 +/- .1416 years, RSNA 14.2192 +/- .6613 months (sample SD, verify seed-level provenance). Fresh RANDOM is the primary comparator; historical results secondary. UTKFace has T=563 and K=29 positions/anchors per epoch, batch=32. RSNA historical focused pilot is expected to have T=1348, K=71; verify from actual source, loaders, manifests and schedule rather than hard-coding an unverified value. Use the dataset's exact native batch sizes, drop_last, preprocessing, optimizer/scheduler, target scaler, augmentation and checkpoint selection. Preserve original detached weak teacher, lambda_u, clipping, dropout and BN behavior. Do not use the no-stopgrad variant.

## One simple matching algorithm

For each epoch, materialize or reconstruct the exact native shuffled labeled minibatches B_i^L, i=0,...,K-1, and native unlabeled minibatch positions U_t, t=0,...,T-1. Keep all batch compositions, sample identities and unlabeled order unchanged.

Use original centered EVEN positions t_j=floor((j+0.5)*T/K), subject to exact verified as-run schedule. Define unlabeled block I_j=[floor(j*T/K), floor((j+1)*T/K)), containing anchor t_j; B_j^U is the union of unlabeled examples in those positions. Verify blocks partition all T positions and each contains its anchor. An A step is joint L_s+lambda L_u, never an extra optimizer step.

Use a separate frozen ImageNet-V1 ResNet-50 encoder in eval mode to cache deterministic 2048-dimensional GAP features for canonical training images only. Use the native dataset's deterministic evaluation transform, including RSNA channel conversion and preprocessing. Do not use target values, predicted ages, hidden annotations, or validation/test data for matching. File metadata/filenames containing ages must not enter scoring. L2-normalize each image feature z. Define normalized centroids of original labeled batches and unlabeled blocks:
    ell_i = normalize(mean_{x in B_i^L} normalize(z(x)))
    u_j   = normalize(mean_{x in B_j^U} normalize(z(x)))
    S_ij  = ell_i dot u_j.
Document numerical epsilon. The single primary score is cosine similarity of centroids; no learned scorer or hyperparameter search.

Let pi(j)=i assign original batch i to anchor j. Use scipy.optimize.linear_sum_assignment(-S) for MAX and linear_sum_assignment(S) for MIN, verifying returned row/column convention, deterministic ties, permutation validity and optimum score ordering. RANDOM uses original batch order. Each labeled minibatch is used exactly once, same samples and exposures. Preserve labeled stochastic augmentations attached to original batch IDs, not newly assigned positions (materialize in native loader order or equivalently reproduce its isolated augmentation stream). No regrouping of individual images or changes to unlabeled order.

This is an epoch-preplanned assignment using known training input identities, not online adaptive scheduling. Access to planned unlabeled image features is allowed, never future training results or unlabeled ages. The intended benefit is a more relevant corrective signal for unlabeled learning; do NOT claim the curriculum is ordered from easy to hard or that cosine proves actual difficulty. Reordering unlabeled minibatches would be a separate intervention and is NOT authorized here.

## Preflight and fairness

Verify authoritative source, run/split/scaler/initial-state hashes, schedules, original batch plans, exact exposure counts and epoch lengths for both datasets. Use a single isolated minimal assignment adapter, preserving historical source and artifacts. Precompute/cache frozen features once per dataset (reuse across seeds when canonical image IDs permit). Isolate RNG for cache/matching; no advancement of native training RNG. Compare hashes of per-epoch unlabeled IDs/tensors and labeled tensors keyed by original batch ID across arms; same underlying tensors, differing only in labeled assignment order. If historical tensor equality cannot be achieved, retain exact fresh arm-to-arm matching and explain historical comparison limits. Same actual anchor indices, loss coefficient mass, optimizer steps, all labeled/unlabeled example exposures, initial weights and model-selection policy. Different BN/Adam states after updates are expected downstream effects, not separately controlled variables.

Save an immutable per-epoch batch plan, S matrix, three permutations, assigned scores, max/min/identity objective sums, row/column and ID checks. Assess whether random mixed minibatches provide real score contrast: report max-minus-native, max-minus-min mean cosine, doubly centered S variability, and fixed-seed 256 random permutation null summaries. Do not switch metric or regroup batches based on these results. A near-tie is a meaningful limitation; distinguish successful numerical matching from meaningful semantic separation.

Verify idle GPU availability, memory, disk, finite dry run and existing queues. No interrupts, duplicate science keys, automatic extra seeds or sweeps. Schedule all 18 authorized jobs with queue tracking if insufficient GPUs; do not claim jobs launched when only queued. Use isolated directories and preserve attempts. Record feature extraction/cache cost, assignment time, wall clock and peak VRAM. Report blocked runs honestly. Native nondeterministic CUDA prevents bitwise trajectory matching; verify actual inputs and disclose host/environment differences.

## Evaluation

Train 30 epochs and select best checkpoint by native validation MAE only. After freezing selection, exactly one final test evaluation per completed seed. Report test MAE in physical units, R2, selected epoch, per-seed paired changes vs fresh RANDOM-EVEN and descriptive mean +/- sample SD (ddof=1). Report MAX vs MIN separately; no small-n significance claims. Historical EVEN is only a secondary comparison.

Use existing native training logs to test the motivation without confusing low consistency with correctness: report per-epoch mean unlabeled consistency MSE, supervised loss at anchors, validation curves, and optional cheap fixed held-out training-unlabeled probe diagnostics before/after anchors if already supported by native hooks. Never use hidden labels to assign, optimize, tune or choose checkpoints. If using them for retrospective probe error, explicitly isolate that code and separate the results; otherwise omit. A smaller Lu alone is not evidence of easier or better learning. If available, summarize pre/post anchor probe-error changes and stratify by assigned similarity, noting state and time confounding. Do not add expensive extra diagnostics or new experiments.

Primary success: MAX improves validation-selected test MAE vs fresh RANDOM in a reproducible seed-matched direction, supported by actual matching contrast and preferably replicated across both datasets. A monotone MAX/RANDOM/MIN pattern would support the hypothesis more strongly, but is not assumed. Mixed/null results are valid; feature similarity is only a proxy for relevant supervision, not a proven measure of gradient transfer or difficulty. No further training automatically if results are negative.

## Deliverables

Create isolated report root reports/similarity_guided_anchor_assignment_20261213/REPORT.md (English), with live launch/queue status, exact per-key completion, integrity/preflight artifacts, source diff/hashes, matching contrast and cost summaries, seed-level and aggregate tables and validation/assignment plots. Include a direct GO/NO-GO on whether batch assignment deserves a Paper 1 extension. No manuscript edits or changes to prior runs; do not publish private results. The GitHub task commit alone does not launch cluster jobs; run this spec in the authorized operational Codex environment.
