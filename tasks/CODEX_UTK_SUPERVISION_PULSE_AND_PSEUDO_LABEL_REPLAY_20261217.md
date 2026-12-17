# UTKFace | How long does one supervised update last?

**Codex task, 2026-12-17.** In the operational training environment, implement and run two linked diagnostics. First measure the response to a single supervised loss term (Idea 3). Then intervene on subsequent pseudo-labels (Idea 2). Save both results even when the response is zero, adverse, or changes sign. This document is a handoff. Committing it does not start jobs.

## 1. Scope and source of truth

Use the verified Phase I UTKFace RANDOM-EVEN training path. Read [the assignment protocol](CODEX_UTK_RSNA_SIMILARITY_GUIDED_ANCHOR_ASSIGNMENT_20261213.md) and [the Phase III integrity checks](CODEX_UTK_ANTI_CLUSTERING_AND_GRADIENT_BROADCAST_20261213.md) for provenance only. Ignore their launch, cancellation, and final-test instructions. The public `training/uniform.py` cycles labeled batches at every step and is unsuitable as the schedule driver.

- UTKFace 5% labeled, Plain weak-to-strong consistency with detached weak predictions, ResNet-50 ImageNet-V1, seeds 0, 1, 2. Verify native split, scaler, initial states, shuffled L/U batches, dropped IDs, augmentation plan, loss reductions and fixed validation probe against the private Phase I code and manifests.
- Expect the 30-epoch recipe, 563 updates and 29 centered anchors per epoch, batch 32, drop last, Adam LR 1e-4, WD 0.001, StepLR every 10 epochs with gamma 0.1, global clip 5 and lambda_u = 1. Respect the native forward order, scheduler and model modes. Resolve mismatches from provenance before execution.
- This is a validation-only mechanism pilot. **Zero test inference, zero test-based decisions.** No hidden ages for U, new labels, deliberate label corruption, gradient broadcasting, schedule sweep, second dataset or extra baseline campaign. Do not modify or cancel earlier jobs, change historical artifacts or edit a paper. Keep all data and outputs private.

## 2. Freeze the design before looking at effects

Use **45 paired branch points**. For each seed, take epochs 1, 5, 10, 15 and 25 (one-based), and anchor ordinals 5, 15 and 25 (one-based) within each epoch. With zero-based j and t, expect `t_j = floor((j + 0.5) * 563 / 29)`, giving steps 87, 281 and 475. Verify against native logs. All 50 following U batches fit in the same epoch. Record both index conventions.

Use one untouched native parent trajectory per seed. Reuse exact resumable states where available. Otherwise reconstruct only the required parent prefixes from verified initialization and inputs, at most one pass per seed through the last needed fork. Preserve the original schedule configuration. A reconstructed trajectory may differ numerically from history. Label it accordingly. Never substitute a validation-selected checkpoint for an earlier training state.

At each fork snapshot just before the scheduled update t. Include parameters, buffers (especially BatchNorm), train/eval modes, Adam moments and counters, scheduler, scaler if present, RNG states (Python, NumPy, CPU and GPU) and data position. Clone without shared mutable storage. Save or regenerate exact L and weak/strong U tensors for this window. Use isolated RNG streams or replay per-step states for identical dropout draws. No branch, probe, or cache may advance the parent. Resume the parent with its normal anchors intact.

Write an immutable plan with all keys, probe hash, seed/split and source hashes, numeric settings, tolerances and planned comparisons. Use isolated scratch space, check disk and GPU capacity, and run on available resources without disturbing other work.

## 3. Idea 3 — apply one supervised pulse

For each frozen fork, make two copies. At step t both run exactly the native anchor forwards on the same inputs in the same order. Both see the same L images so any BN update and dropout consumption from that forward are matched. Only A uses the true-label loss for its gradient.

| Branch | Single update at t | Updates t+1 through t+50 |
| --- | --- | --- |
| A | Native joint supervised + lambda_u × U | U only, using A's own current detached weak predictions |
| B | Same forwards, omit the supervised loss from backward | U only, using B's own current detached weak predictions |

Take exactly one native clipped Adam step at t in both branches. Verify identical pre-update U targets and BN buffers across the matched anchor forwards. B has the same prior supervised training history as A. The treatment is one additional supervised loss contribution at this fork, with no claim of equal supervision budget.

Define lag 0 immediately after that step. Lags 1 to 50 count further optimizer updates. Use the same subsequent U batches and weak/strong augmentations in all branches. Suppress every later L forward and loss inside the window, even at a normally scheduled anchor. The parent continues normally outside the experiment. Mark the first skipped anchor on plots. Measurements beyond that point describe a deliberately extended U-only interval.

Record each donor's actual detached target tensor used in the consistency loss **before each future update**. Store at full original precision in native training units, keyed by fork, donor, lag, ordered opaque sample IDs and input hashes. Retain shape/dtype, normalization and checksums. Keep these two tapes immutable. No exchange occurs in this stage.

## 4. Idea 2 — replay the other branch's pseudo-labels

After A and B have finished a window, create C and D from independent copies of the saved **post-update lag-0** states. Include all optimizer, RNG and buffer state. Do not apply the treatment again.

| Branch | Initial state at lag 0 | Source of U targets at lags 1–50 |
| --- | --- | --- |
| A | A | A, live |
| B | B | B, live |
| C | B | A, recorded |
| D | A | B, recorded |

For each lag k, C optimizes its own strong prediction against A's saved weak target for that exact batch and step. D does the converse. Keep the receiver's native weak forward for RNG and BN, discard its proposed target, and substitute only the donor's detached target at the loss input. Keep all other operations local to the receiver. Never copy donor gradients, weights, buffers, optimizer state or strong predictions during replay. C and D cannot influence A or B. This is offline replay with two fixed donors.

Run both stages on every technically valid window regardless of the sign or magnitude of A versus B. Sequential execution per fork is fine. Save the A/B measurements and tapes before replay and retain valid stage-one data if replay fails.

## 5. Preflight and controls

1. Use a small synthetic test to verify time indices, detached targets, post-update state cloning, sign conventions, and the identities below. Intentionally scramble sample order or lag and confirm the loader rejects it.
2. Use deterministic compute for the diagnostic windows across A/B/C/D and controls, keeping the parent backend settings intact. Record backend differences. Confirm probes, fork handling and RNG restoration leave the next parent update unchanged in a controlled replay. Check finite values, correct clipping and one optimizer step per update.
3. Before bulk execution, use the first planned fork per seed for full 50-step **self-replay controls**. From state A replay A's tape, and from state B replay B's tape. Check the corresponding live trajectory at every step, including loss, parameters, BN buffers, Adam state and probe outputs at measured lags. Reuse valid pilot windows. Record maximum differences and require exact equality in deterministic mode or justify a frozen numerical tolerance from same-path repeats before effect analysis. Report the observed numerical floor.
4. At every fork verify A = D and B = C at lag 0, including probe outputs. Require zero target-source effects there. Verify all 50 tape keys, no label reuse after t, input hashes, intact parent and no nonfinite or skipped updates. Log any unresolved failure and affected keys. Block invalid comparisons, preserve attempts and continue independent valid work. Never relax checks based on effect size.

## 6. Measurements and interpretation

On the fixed native validation subset measure **MAE in years** before t and at lags 0, 1, 2, 5, 10, 18, 19, 20, 30, 40 and 50. Use eval mode, no gradients, identical fixed transforms and inverse scaling. Restore model modes, buffers and RNG. Denote a branch's MAE at lag k by E_X(k).

**Primary readout at lag 18.** All selected windows have reached 18 subsequent U updates before the next native anchor. Also report the exact last pre-next-anchor lag `t_next - t - 1` per fork, the immediate effect and the full curves. Do not select a peak lag after inspecting results.

| Quantity at a common lag | Formula | Positive values mean |
| --- | --- | --- |
| Total pulse effect | E_B − E_A | The original pulse helps under self-generated targets |
| Target effect starting from B | E_B − E_C | A's targets help the receiver that missed the pulse |
| Target effect starting from A | E_D − E_A | Replacing A's targets with B's hurts the receiver that got the pulse |
| State effect using B's tape | E_B − E_D | The post-pulse state helps at fixed B targets |
| State effect using A's tape | E_C − E_A | The post-pulse state helps at fixed A targets |

Verify both decompositions of the total at each lag. Pair the first target effect with the state effect using A's tape, and the second with the state effect using B's tape. Report the difference between target effects as the interaction. Avoid percentage-mediated ratios, especially around zero. Log donor target mean absolute disagreement in years and receiver consistency losses per step. Disagreement does not identify which donor is more accurate.

Average paired contrasts over the 15 planned forks within each seed first. Show individual seeds, then the equal-weight mean and sample SD (ddof=1) across seeds. Break out epochs descriptively and report missing keys and denominators. Use matched forks for all four-way contrasts. Shared parent windows are correlated. Do not count 45 forks as 45 independent seeds.

Describe how the signed total changes relative to lag 0, including adverse effects, sign reversals and inconclusive cases. Consistent target effects in the same direction across both recipient states and seeds above self-replay noise would support transmission through future pseudo-labels in these windows. State effects include parameters, Adam memory and downstream BN dynamics. Crossed targets can be mismatched to a receiver. Discuss mixed results and this limitation explicitly. These diagnostics alone cannot establish a unique causal fraction, the accuracy of hidden U targets or the optimality of EVEN.

## 7. Deliverables

Maintain a private English report under `reports/utk_supervision_pulse_replay_20261217/REPORT.md` with the live seed × epoch × anchor ledger, exact commands, provenance, integrity checks, runtime paths, compute and peak memory. Save machine-readable branch MAEs, per-fork paired contrasts, target differences, seed summaries and validation plots. Show total response over time with the native gap marked and both replay contrasts alongside the fixed-target state contrasts. Use a common zero line and show individual seeds.

Conclude separately for each question. How long is a single pulse detectable, and what changes when only future targets are exchanged? Report null or adverse results plainly. Distinguish planned, running, blocked and verified completed work. Keep code and artifacts in an isolated operational worktree and private runtime. No automatic follow-up experiments or public result uploads.

## 8. Choose one or two figures for every finding

Apply this section to the private report from both diagnostics, including any findings already written. This is a reporting update only. If training is underway, leave it running and use its existing outputs. If results are already available, work from those files without restarting training, changing the analysis plan or running inference.

1. Read the report and inventory each distinct empirical finding, including null, adverse and mixed outcomes. Give each a short ID and a one-sentence statement supported by the measurements. The two research questions can yield several findings each.
2. Inspect existing plots and their source tables first. For each finding, select **one primary figure** that directly shows the relevant comparison. Add **at most one companion figure** only when it answers a distinct question, such as whether the aggregate pattern holds across seeds. A clearly identified panel of a shared figure may serve multiple findings. Explain the choice in one sentence. Avoid redundant plots, decorative images and cherry-picked examples.
3. If existing plots are inadequate, generate the missing figure from validated saved measurements with a reproducible script. Use only the matched observations relevant to the claim. Mark unsupported claims as pending or unsupported and name the missing evidence. Never substitute illustrative data, a schematic or a different experiment for empirical evidence.

### Candidate comparisons

Choose according to the observed results. These are examples, not predetermined findings.

| Question behind a finding | Primary figure | Optional companion |
| --- | --- | --- |
| How long does the effect last? | Plot signed validation MAE difference E_B − E_A at the measured lags, with a zero line, lag 18 highlighted and the first skipped native anchor at lag 19 or 20 marked by schedule. | Paired lag-0 and lag-18 contrasts by seed, or an epoch breakdown if the finding concerns training stage. |
| Do subsequent targets carry the effect? | Show E_B − E_C and E_D − E_A on the same scale over lag, labeled by receiver state. | At lag 18, show the two target effects for each seed alongside the measured self-replay error in the same units. |
| Does the initial state still matter with targets fixed? | Compare E_B − E_D and E_C − E_A over lag, labeled by the tape held fixed. | Show the two valid decompositions from Section 6 at lag 18 with signed components and their common total. Avoid percentages. |

### Deliver the figures with the findings

- In the private `REPORT.md`, place each selected figure or a precise panel link immediately below the finding. Add a compact index mapping finding ID and statement to the primary figure, optional companion, selection rationale and source table/script. Cover every reported finding and flag any gaps explicitly.
- Keep captions self-contained. State the comparison, units, sign, included seed and fork counts, and any uncertainty or missing data. Show individual seeds and follow Section 6 for aggregation. Mark actual measurements and distinguish the deliberately extended U-only interval. Keep null effects visible.
- Save linked PNG previews and vector PDFs for generated plots in the private report's `figures/` directory. Retain the plotting command and source data references. Render and inspect each selection at report size, check all links, and verify plotted values, signs and captions against the tables. Return the private report path and finding-to-figure index to the researcher. Do not publish results or modify the manuscript.
