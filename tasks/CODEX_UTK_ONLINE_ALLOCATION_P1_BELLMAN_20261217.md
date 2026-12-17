# Codex task | UTKFace online supervision allocation with P1 and Bellman

**Operational assignment, 2026-12-17.** Implement both controllers in an isolated working tree, test them, run the full 20-key pilot on the available research GPUs, monitor through completion, audit the saved artifacts and produce a private report. Once invoked in the cluster environment, proceed through launch after successful checks. A public task commit by itself does not schedule training.

## 1. Experiment and limits

Can a controller trained exclusively from online unlabeled observations choose better times for the same labeled updates than centered EVEN or a matched random timing control? Compare a one-shot predictor (P1) with sequential stopping (Bellman). The primary scientific measurement is validation MAE in years. Proxy improvement alone is insufficient.

| Family | Keys per seed | Timing rule |
| --- | --- | --- |
| Control | `even` | Centered EVEN |
| Control | `random_slot` | Uniform draw from offsets 0, 2, 4 in each eligible block |
| P1 | `p1_corr`, `p1_ccc`, `p1_mse`, `p1_div` | Choose once at the center |
| Bellman | `q_corr`, `q_ccc`, `q_mse`, `q_div` | Stop now or wait and observe again |

Cross all ten arms with seeds **0 and 1**. Launch 20 fresh runs, including the matched controls. This random control randomizes **timing**. Historical RANDOM-EVEN randomized batch assignment at fixed times. Keep native shuffled batches and their assignment in all arms. No teacher, AGOP, offline predictor fitting, MAE rewards, counterfactual branch training, extra architectures, extra seeds or datasets. No historical cancellations or reruns outside the matrix. No public result uploads.

### Native recipe

Use the actual private Phase I UTKFace RANDOM-EVEN source, split, manifests, scaler, initial states and loader protocol. See the [Phase I task](CODEX_UTK_RSNA_SIMILARITY_GUIDED_ANCHOR_ASSIGNMENT_20261213.md) and [pulse checks](CODEX_UTK_SUPERVISION_PULSE_AND_PSEUDO_LABEL_REPLAY_20261217.md) for provenance only. Do not execute earlier tasks. The public dense uniform loop is unsuitable as a sparse schedule driver.

- UTKFace 5%, Plain SSR, ResNet-50 ImageNet-V1, batch 32 with drop_last, 30 epochs, Adam LR 1e-4, weight decay 0.001, StepLR every 10 epochs with gamma 0.1, global clip 5, lambda_u=1. Verify actual Phase I settings. Resolve discrepancies from source and log them.
- Keep weak-to-strong MSE with detached weak predictions. Each U step has exactly one native optimizer update. On the chosen step add the native supervised loss before clipping, using the next original L batch once. No extra main-model step. Preserve train-mode BN, dropout and native forward order.
- Match all per-seed image IDs, L/U order, dropped IDs, augmented tensor hashes, initialization and scheduler across arms. Decouple L loading and augmentation from timing. Stream or buffer one L batch as necessary. Preserve native RNG for main-model computation. Never feed labels, filenames, hidden ages, validation or test metrics, historical trajectories, training epoch or LR to a controller.

## 2. Block clock and hard budget

Use zero-based optimizer updates 0 through 562. Verify the 29 native centers `t_j = floor((j + 0.5) * 563 / 29)`. Within each eligible block choose exactly one of `t_j + {0,2,4}` for its original L batch. Every other update uses U only. All arms follow this clock.

- For centers 0 through 27 by ordinal, measure the state **before** updates at offsets 0, 2 and 4. Measure the common outcome **after** update at offset 18, regardless of when L was consumed. Offset 18 precedes the next center. Never expose later observations to earlier decisions.
- The last center is step 553. Its lag 18 would fall outside the epoch. Always supervise at 553 in every arm. Exclude this tail from controller learning, exploration counts and decision diagnostics. No cross-epoch target or shortened horizon.
- Exactly 563 main updates, 29 L contributions and 28 complete decision episodes per epoch. Across training expect 16,890 updates, 870 supervised batches and 840 eligible episodes per run. No transfers between blocks.

## 3. Unlabeled observations and four higher-is-better objectives

Per seed sample 64 training-U images uniformly without replacement by opaque index with an isolated RNG. Cache one native weak and one strong tensor per image once. Reuse these fixed tensors within and across all arms for that seed. Retain their normal training exposures. This probe is separate from all validation and test examples. Run the same four probes per eligible episode in controls and learned arms. Use eval mode with no gradient, restore previous module modes and RNG, preserve BN buffers, and chunk probe inference if needed. Measure probe overhead.

Let x and y be the two 64-vectors of predictions in native standardized output units. Compute detached population moments (ddof=0) in float64. Write vx, vy for variances and c for covariance.

- State for P1: [Pearson correlation, CCC, consistency MSE]. Bellman appends remaining waiting opportunities (2, 1, 0) divided by 2. This is the only clock feature.
- `corr`: c / sqrt(vx * vy). Return zero and flag low variance when min(vx,vy) < 1e-12.
- `ccc`: 2c / (vx + vy + (mean(x)-mean(y))^2). Return zero and flag a denominator below 1e-12.
- `mse`: negative mean((x-y)^2). Use positive MSE as the input feature.
- `div`: CCC - max(0, 0.25 - sqrt((vx+vy)/2)). The fixed floor 0.25 and penalty weight 1 are pilot defaults in standardized units. Keep the raw SD and penalty separately. Verify low-variance flags even for a perfect correlation. Reject nonfinite values.

For an arm's chosen score F, denote its values by F0, F2, F4 and F18. These scores measure agreement and spread. A common age bias can leave them unchanged. Never interpret them as measured age accuracy.

## 4. Implement both controllers

### P1: one decision

MLP 3 -> 32 -> 16 -> 3 with SiLU after each hidden layer, linear outputs in offset order [0,2,4]. At offset 0 save all forecasts before seeing the outcome. Choose the largest predicted F18 (or explore below) and commit to that timing. At offset 18 insert (state0, selected_index, F18) into replay. Minimize MSE on the selected output via gather. Never impute targets for unobserved actions. Do not backpropagate into the SSR model.

### Bellman: finite-horizon stopping

MLP 4 -> 32 -> 16 -> 2, same hidden activations. Outputs [STOP, WAIT]. Initialize an independent frozen target copy. At 0 and, if still waiting, at 2, choose a legal action using current observations. At 4 force STOP. Immediately consume L at STOP, then continue U-only through the common endpoint. This ends decision making in the block. Do not create post-STOP decisions.

For a realized stopping offset k, insert only these transitions once the outcome is available:

- Each earlier WAIT at i gives (state_i, WAIT, F[i+2]-F[i], state_{i+2}, false).
- STOP gives (state_k, STOP, F18-F[k], null, true). No bootstrap into the next block.
- TD target = r for terminal transitions and r + max over legal actions of Q_target(next_state, action) otherwise. Discount 1. Mask WAIT at offset 4 during both action selection **and target computation**. Regress the chosen Q value on the detached TD target with MSE.
- Check every episode: summed rewards = F18 - F0. For example, WAIT at 0 then STOP at 2 with scores 0.80, 0.78, 0.91 gives -0.02 and +0.13, total +0.11. The final score is observed with delay. Do not issue an extra reward at 18.

### Shared learning defaults

Train each controller from scratch online in its own run. Keep controller initialization, exploration and replay sampling in separate seeded streams, isolated from the backbone. Use identical initial controller weights within a family and seed. Use CPU for the small networks, Adam LR 1e-3, clip norm 5, FIFO replay capacity 512, uniform batches of 32 without replacement. Perform one controller optimizer update per completed episode once 32 transitions exist. Hard-copy Q to target every 32 controller updates. Carry learning state across epochs. Greedy ties choose earliest supervision.

Use episode-level epsilon-greedy. Let n count completed eligible episodes. For n < 84 explore uniformly. Then use epsilon = max(0.10, 1 - 0.90*(n-84)/252). Each episode draw a uniform offset and a coin with the same independent seed stream across arms. On exploration, Bellman waits until the drawn offset and stops there. Independent STOP/WAIT coins would bias the offset distribution. On exploitation it replans from the new state after each WAIT. The random control always uses the same uniform offset stream. Log pre-action forecasts, actual choices, exploration, forced actions, proxy outcomes, realized returns and TD targets separately. Never learn from unexecuted alternatives.

## 5. Implementation, tests and launch

1. Create a new private operational worktree and runtime named `utk_online_allocation_p1_bellman_20261217`. Preserve earlier code and outputs. Implement the native adapter, probe, two controllers, validation harness, deterministic run matrix, queue/launcher and report generator. Record task commit, source diff and hashes, environment, seeds, probe and input hashes, exact commands and a frozen machine-readable configuration before formal training.
2. Unit-test all three offsets, forced STOP and Bellman target masking with a deliberately huge illegal WAIT value, terminal no-bootstrap, reward telescoping, selected-head-only P1 loss, delay and no lookahead, exact counters, zero-variance handling and seed reproducibility. Test exploration frequency against the planned uniform distribution. Confirm the controller does not change backbone gradients, RNG or BN through probing.
3. In a disposable preflight, force offset 0 and compare the training path with native EVEN under matched inputs, weights and RNG. Check all three placement paths, finite Adam updates and no dropped/duplicated L batches. Use deterministic debug checks for equivalence, restore native backend flags for training. Verify the ImageNet weights, software stack and actual 2080 Ti compatibility, available memory, storage and GPU allocation on the cluster. Smoke test actual batch 32 on representative hardware. Do not silently change training batch size, BN, precision or the objective to fit memory. Release temporary graphs and reduce only probe chunks or loader prefetch if needed.
4. **After preflight, launch and monitor all 20 eligible keys** on up to 20 available, authorized GPUs, one worker per GPU. Respect the site scheduler and existing reservations. Queue excess work. No killing earlier jobs or taking occupied devices. Use atomic per-key claims and isolated directories. Check for already queued/running/completed keys before launch. Keep failures and retry only verified infrastructure failures with preserved records and identical settings. Save resumable epoch-boundary states including both optimizers, LR scheduler, controller, Q target, replay, counters, RNG, loader generators and probe identity. No duplicate science keys.
5. Report actual start evidence promptly: arm, seed, host, physical GPU, PID or scheduler ID, log path and first verified advancing update. Separate PLANNED, BLOCKED, QUEUED, RUNNING, FAILED and COMPLETE_VALID. Maintain the live ledger and monitor through exit and audit. If a resource is unavailable, give the exact error and continue independent eligible work. Do not infer completion from a submitted job or exit code alone.

## 6. Evaluation and private deliverables

This is a two-seed development screen. **No test inference** in this sweep. Log full validation MAE in years and R2 each epoch, with no gradients or controller access. Primary ranking: paired validation MAE at epoch 30. Also report best validation MAE with its epoch (earliest tie), kept separate from the fixed-epoch comparison. Keep test data sealed for any separately authorized confirmation.

- Report all 20 keys, raw seed values, means, sample SD (ddof=1) and paired MAE changes versus fresh EVEN and random_slot. Compare P1 vs Bellman within the same scoring rule. Both use the same candidate support, but Bellman can observe later states. Do not attribute any entire gap solely to TD learning. Two seeds are exploratory.
- Check action distributions by epoch, greedy vs exploratory outcomes, near-constant schedules, low-variance alerts, validation curves, achieved score changes, probe/model/controller time, wall time and peak GPU memory. For P1 compare pre-update chosen-action MSE with persistence (F0). For Bellman report TD errors and realized returns. Separate prediction accuracy on observed choices from unobserved action rankings. Do not use validation to tune controller weights or exploration.
- Save private code, configuration, launch commands, raw episode logs, per-epoch metrics and audit tables. Write an English live/final report at `reports/utk_online_allocation_p1_bellman_20261217/REPORT.md` with one or two relevant figures per finding including null/adverse findings, linked PNGs, vector PDFs, captions and plotting scripts. Identify which methods improve against both controls for both seeds and which merely raise proxy rewards. Disclose timing, probe, seed and protocol limitations. No new sweep or paper changes.
