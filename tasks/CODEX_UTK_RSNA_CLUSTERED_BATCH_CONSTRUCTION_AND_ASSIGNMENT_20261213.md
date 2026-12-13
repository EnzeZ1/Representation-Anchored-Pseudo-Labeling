# Codex — Phase II: clustered batch construction + similarity-guided supervision (UTKFace and RSNA)

Researcher authorization: run the two new arms specified below on UTKFace and RSNA. The first similarity-assignment study formed both labeled batches and unlabeled blocks randomly; maximizing cosine similarity between their centroids may have averaged away meaningful local structure. Test the researcher's hypothesis that **within-batch similarity matters**, before deciding whether the data-aware supervision direction is worth pursuing. Preserve Plain SSR and EVEN anchor positions. Simple method, no new loss, architecture, gradient intervention or adaptive schedule.

## 1. Reuse Phase I and establish the factorial comparison

Read task `tasks/CODEX_UTK_RSNA_SIMILARITY_GUIDED_ANCHOR_ASSIGNMENT_20261213.md`, commit 43f95befa4ae93613a5fb200b370561d553abd16. Runtime on gpu01/gpu04: `/nobackup/enzez/similarity_assignment_20261213`. Audit authoritative completion records, actual full-epoch input/budget hashes, existing matching matrices and score contrast. Last supplied snapshot was 17/18 valid, RSNA MINMATCH seed2 still running. Do not assume that snapshot is current; do not interrupt or duplicate it. Check stale step counters for completed UTKFace keys against authoritative histories. Existing RANDOM and MAXMATCH are the main Phase I controls.

Factorial design:
| Arm | L batch / U block construction | L-to-U assignment |
|---|---|---|
| RANDOM-EVEN (existing) | native random | native random |
| MAXMATCH-EVEN (existing) | native random | Hungarian maximum |
| CLUSTER-RANDOM-EVEN (new) | feature-coherent | random permutation |
| CLUSTER-MAXMATCH-EVEN (new) | same feature-coherent batches/blocks | Hungarian maximum |

Only **12 new runs**: 2 new arms x 2 datasets x seeds 0,1,2; 30 epochs, 5% labeled, ResNet-50 ImageNet-V1, Plain SSR. No new MINMATCH arm or reruns of existing controls. If Phase I integrity blocks a comparison, disclose it rather than automatically launching additional jobs. Complete existing audits before final claims. Report the original matching contrast first; no assertion of centroid concentration until measured.

## 2. Batch construction: change the content, not the budget

Use Phase I's verified frozen ImageNet-V1 GAP feature cache (L2-normalized, deterministic native evaluation transforms, training images only). No unlabeled age values, ground-truth-derived age bins, pseudo-label values, validation/test features, or age-bearing metadata may enter grouping, matching, or training decisions. Image IDs only index features. Reuse exact cohort/split, original epoch seed and sample-selection plan; no extra encoder training.

For each seed and epoch, retrieve the original native selected L and U image IDs, including exact dropped IDs. Construct new batches by a **capacity-constrained spherical k-means** scheme, independently on the L images and U images:
- K L groups, each with the exact corresponding native labeled minibatch size. UTKFace K=29, size32; RSNA K=71, native batch size8 with partial last batch as verified.
- K U groups, each with the exact number of images required by the original centered-EVEN block I_j=[floor(j*T/K),floor((j+1)*T/K)). T=563 UTKFace and 1348 RSNA, verify actual values. Within each U group, deterministically shuffle its members, then split into native U minibatch sizes for that block (including partial final batch as applicable). Each group is a coherent local learning context, not merely a coherent 32-image minibatch inside a randomly mixed 600-image block.
- Construct groups without replacement, exact capacities, every included image once; same epoch-specific selected image sets as Phase I. Independently cluster L and U (do not match labels at clustering time); randomly initialize/order cluster slots using a predeclared isolated seed. No sorting by age, cluster similarity or estimated difficulty over the epoch. Randomized slot identity/order is shared by both new arms. Record any unavoidable partial-batch capacity constraints.
- Use a practical deterministic capacity-constrained assignment solver, e.g., capacitated min-cost flow on image-to-center edges if tractable; otherwise a clearly documented deterministic greedy balanced assignment (assign highest-scoring available edges subject to remaining capacity, then recompute normalized centroids). Do not expand a huge N x N slot matrix. Fixed 10 iterations maximum; use deterministic k-means++ initialization and fixed seed; retain best feasible within-cluster objective across those iterations, not based on downstream metrics. A greedy assignment is an approximate balanced clustering solver, not a globally optimal k-means algorithm. Predeclare algorithm and exact tie-breaking before looking at training outcomes; do not tune cluster number, metric, iterations, or switch based on validation/test results. Verify complete partitions and exact cardinalities every epoch.
- For RSNA's unequal final L minibatch, prevent its reassignment from silently changing per-anchor batch size or supervision mass. Prefer constructing the partial labeled group once and keeping it assigned to the same native anchor in BOTH new arms, solving the assignment over equal-sized remaining groups. Document this restriction, its impact on scores, and Phase I's original treatment of partial batches. If native Phase I used a different permitted partial-batch routing, report the difference explicitly; preserve overall image exposure, anchor coefficient, and actual sizes in paired new-arm comparison. Do not pad, duplicate or drop additional images.

Keep grouping and per-image augmentation attached to original epoch/image IDs, not reassignment positions. Use exact materialized native augmentations from the original loader stream, or an equivalent deterministic replay of its per-image transform/RNG. Preserve train-mode weak/strong/labeled routing. Verify per-image hashes against Phase I where possible (compare by ID, not ordered tensor hash, since grouping and U order intentionally change). If exact historical per-image augmentations cannot be recovered, do not fake matching: guarantee exact identical tensors across the two new arms and report the cross-phase difference. Avoid unbounded caching of transformed tensors; use a bounded per-epoch cache/replay plan. Grouping changes BN contexts and SGD noise; these are expected consequences and possible mechanisms, not eliminated confounds.

## 3. Only difference between the two new arms

Once the epoch's clustered batches and U blocks have been frozen, form the same centroid cosine score as Phase I:
    ell_i = normalize(mean_{x in L_i} normalize(z(x)))
    u_j   = normalize(mean_{x in U_j} normalize(z(x)))
    S_ij  = ell_i dot u_j.
CLUSTER-RANDOM: use a seeded independent random permutation of eligible L groups, no similarity-dependent selection.
CLUSTER-MAXMATCH: maximize sum_j S[pi(j),j] with scipy.optimize.linear_sum_assignment(-S), respecting the fixed partial-batch constraint if applicable. Verify pi[column]=row. Exactly one L group per anchor, no relabeling or repetition.

Identical U block order, U minibatch identities/order/tensors, L group compositions/tensors, initial model, anchor positions, loss, RNG plan and optimizer recipe across these two arms. L order is the sole paired intervention within clustered conditions. Do not add any difficulty sorting/curriculum over epochs, extra labels, local pseudo-label loss, uncertainty scoring, or dynamic repr refresh. The term "learning difficulty" is a hypothesis, not a direct measurement by cosine.

## 4. Mandatory preflight, including whether clustering actually works

Before formal runs, use label-blind fixed plans and compare Phase I native random batching versus new clustered construction:
- distribution of within-L-group, within-U-block and within-U-minibatch cosine cohesion (e.g. mean cosine to centroid; use comparable exact metrics);
- between-centroid cosine/distance distribution and centroid spread; score-matrix doubly centered variability;
- max-minus-random and max-minus-min feasible mean assignment similarity; 256 fixed random-permutation null scores, same eligibility constraint for comparison;
- membership/capacity/exposure/anchor verification and exact feature/cache/source hashes.
Use all training-only features; report per-epoch/seed summaries without hidden-age inspection for design or tuning. If clustering does not materially improve feature cohesion or produce actual assignment contrast, flag the limitation; do not silently adjust the method or switch to a different representation. A correctly implemented finite experiment is still useful, unless preflight integrity, memory or data safety fails. Do not claim clustering solves task difficulty on geometric evidence alone.

## 5. Train and evaluate

Use verified Phase I frozen native recipe and centered EVEN anchors. UTKFace T=563 K=29, batch32/drop_last=True, Adam LR1e-4 WD.001 clip5. RSNA T=1348 K=71 batch8/drop_last=False, encoder/head Adam LR1e-4/1e-3 WD0 no clipping. Verify exact native hyperparameters and all other settings from artifacts rather than overriding discrepancies; keep lambda_u=1, detached weak target, native augmentation, scheduler, BN, dropout. Same 30 epochs, optimizer step counts, supervision exposures, nominal loss coefficient mass; same validation-only checkpoint selection and exactly one final test per completed seed. No use of unlabeled ground truth to construct groups. Reuse existing probe hooks only, no new expensive diagnostic study.

Check actual live devices and memory; queue all 12 authorized keys on available compatible resources without disturbing existing jobs. Do not launch duplicate jobs or modify original files. Isolated code/runtime/output directories, immutable plans and source diff, dry-run finiteness, exit/ledger checks, real completed step counts, no automatic retries/new seeds. Report actual status and blocked keys, not guessed completion. Save per-epoch grouping plans, all IDs, per-image augmentation hashes, S and permutations, cohesion, time/VRAM/feature cache cost and validation history. Report backend nondeterminism and host differences.

Final comparisons, per seed and mean +/- sample SD (ddof=1), MAE in physical units and R2:
- CLUSTER-RANDOM vs RANDOM: batch construction effect at random assignment (includes clustered U order and grouped L composition/BN effects).
- CLUSTER-MAXMATCH vs CLUSTER-RANDOM: incremental matching effect with identical clustered groups and U order (primary causal comparison of the new arms).
- Existing MAXMATCH vs RANDOM: assignment effect under random construction.
- Descriptive factorial interaction = (CLUSTER-MAXMATCH - CLUSTER-RANDOM) - (MAXMATCH - RANDOM) for MAE. Negative indicates extra matching benefit under clustering; quantify per-seed and don't overinterpret n=3.
- CLUSTER-MAXMATCH vs RANDOM: total method performance. Existing MINMATCH remains a secondary reference, not required to complete the factorial.
Report validation curves, consistency MSE, supervised MSE at anchors, native probe summaries when available; low consistency MSE alone is not correctness. No claim of SOTA or reduced intrinsic difficulty from an MAE difference alone. If clustered arms both deteriorate, consider diversity/BN and temporal concentration as hypotheses only; no new ablations authorized. If CLUSTER-MAXMATCH improves over clustered random but not original random, report that tradeoff explicitly.

## 6. Deliverables

English report `reports/clustered_anchor_assignment_20261213/REPORT.md` with first section explaining whether random internal batching was a plausible limitation of Phase I, based on measured cohesion/contrast, and whether clustering + matching actually beats random construction and assignment. Include full factorial table, seed-paired comparisons, cost, limitations and a clear GO/NO-GO. No manuscript edits, new loss, unrelated sweep, or private result publication. This task file does not itself execute on the cluster: operational Codex must run it.
