# Codex execution task — RSNA Q1: DENSE supervision-strength sensitivity ONLY

**Supersedes all previous UTKFace dense-placement and RSNA Q1+Q2 instructions.**

## Precise objective

Answer this single question with verified data:

> Can we provide a well-tuned DENSE baseline, given that DENSE already achieves lower mean MAE than EVEN on both RSNA backbones?

**Q2 is already answered with the completed RSNA fixed-budget FRONT/EVEN/BACK controls. Do NOT launch, rerun, extend, or reanalyze Q2 experiments.** No new UTKFace experiment, no Dense-FRONT/EVEN/BACK extra-batch experiment, and no additional alpha-independent timing/placement experiment.

**Scientific framing — mandatory:** Our **DENSE is a proposed, theory-motivated temporal supervision allocation**, not an off-the-shelf method or a conventional baseline. At the fixed nominal supervised mass (alpha = 71/1348), DENSE tests the hypothesis that **small, frequent supervision** can outperform **infrequent full-strength anchors** (EVEN). The reviewer's phrase *'well-tuned dense baseline'* is a request for an additional comparator/sensitivity test, **not a reclassification of our original DENSE as a pre-existing baseline**. The new alpha=0.25/1.0 runs vary total supervised coefficient mass, so interpret them as **supervision-strength sensitivity / validation-selected DENSE variants**, NOT fixed-mass mechanistic evidence. Report DENSE outperforming EVEN plainly, without mistaking different labeled exposure for a controlled placement effect.

## 0. First inspect running jobs; reuse rather than duplicate

The researcher's prior Phase A RSNA sweep reportedly started **12 jobs**:
- Backbones: ResNet-50 and DINOv2 ViT-S/14.
- Alpha values: **0.25 and 1.0**.
- Paired tuning seeds: **0, 1, 2**.
- Therefore `2 backbones × 2 alphas × 3 seeds = 12 Phase A runs`.

**Preserve and finish any correctly configured active RSNA Phase A jobs.** Inspect host/GPU/PIDs, source, configs, logs, progress and status; do not assume GPU availability and do not run duplicates.

Separate, historically completed RSNA **DENSE-MASS-MATCHED** (alpha `71/1348 ≈ 0.05267`) and sparse EVEN (71 full-strength anchors among 1348 steps) may be reused as references **only if their as-run configurations, splits and evaluation are compatible**.

**Stop launching unrelated experiments** left in the old issue/task: pause/disable queued dispatch of the UTKFace extra-29-batch 18-run design or any unnecessary new Q2 jobs. Safely identify process ownership before stopping an obsolete job; preserve completed/partial logs and checkpoints, never kill other users' processes, and never stop the RSNA alpha sweep. If a job is ambiguous, report rather than guessing. No new training other than Q1.

## 1. Phase A — select alpha by validation, not by test

Training design: RSNA Bone Age 5% (original canonical split manifest per seed); 30 epochs and 1348 optimizer/unlabeled steps per epoch, **labeled supervision on every optimizer step**, one recycled labeled batch each step; same original **Plain Uniform unlabeled consistency objective**, weak/strong views, architecture, transforms, optimizer/decay, LR schedule, gradient clipping, batch size, pseudo-label protocol and evaluation setup across alpha values. Confirm these details against actual as-run source rather than blindly hard-coding.

At step `t`: `L_t = L_u(t) + alpha * L_s(t)` for **all** `t=0..1347`; verify `L_u` uses the same canonical Uniform implementation as the earlier RSNA schedule experiments. Alpha alters the supervised coefficient only, not coverage, count of updates, labeled sampling strategy or dataset split.

- Collect 0.25 and 1.0 results for seeds 0,1,2 (12 existing Phase A runs) and compatible historical `alpha=71/1348` results if usable.
- Select the best alpha **from validation MAE aggregated over seeds 0,1,2**, separately for each backbone if needed. Do **not** select using test metrics.
- Treat this as a bounded, pre-specified supervised-coefficient sensitivity check, NOT an open-ended hyperparameter search: use the historical mass-matched `alpha=71/1348` (only if config-compatible) and the already-running `alpha=0.25,1.0` settings. **Do not launch alpha=2.0, alpha=0.1 or any additional alpha values.** Select the best of the evaluated candidates using validation only. If `alpha=1.0` is best at the upper boundary, report it explicitly as **best among evaluated alpha values**, not a global optimum. Stop after collating the completed 12 Phase A results; **no Phase B**.
- Produce alpha-by-backbone-by-seed validation results, mean ± SD and precise configuration compatibility notes.

## 2. Final read-only RSNA Q1 analysis — NO Phase B

**Researcher decision: Phase B is canceled. Do NOT launch seeds 3–5 or any other new training.** All 12 RSNA Phase A runs are completed and independently validated (four gpu01 results may still need registry reconciliation). Use **only existing seed 0–2 artifacts** for the direct reviewer response.

The validation-chosen coefficients from completed 30-epoch Phase A are:
- ResNet-50: alpha=1.0 (best validation MAE 11.7902 months);
- DINOv2-S/14: alpha=0.25 (best validation MAE 12.6563 months).

Observed test MAE on these same tuning seeds (mean ± sample SD, in months):
- ResNet-50 EVEN 14.9096 ± 0.4756 vs chosen DENSE 12.0766 ± 0.0166. Paired DENSE−EVEN -2.8330, 95% CI [-4.0306,-1.6354].
- DINO EVEN 18.1324 ± 5.4710 vs chosen DENSE 12.6351 ± 0.3962. Paired DENSE−EVEN -5.4973, 95% CI [-19.2619,8.2673].

These comparisons are **not held-out confirmation**, their CIs do not account for hyperparameter-selection uncertainty, and DINO's CI crosses zero. Sparse EVEN has 71 labeled-batch exposures/epoch vs all-step DENSE's 1348. Never claim a labeled-exposure-matched DENSE/EVEN comparison.

Our mass-matched low-alpha DENSE is a proposed **theory-motivated temporal allocation** (weak supervision every step), NOT an off-the-shelf method. The additional alpha grid is a *supplementary supervision-strength sensitivity experiment*, not the core fixed-mass comparison.

Q2 is already answered by completed RSNA FRONT/EVEN/BACK controls in Plain and UCVME. **Do not rerun or expand Q2.**

## 3. Output requirements

Reply with:
1. **Real operational status:** which Phase A jobs are running/completed/failed, host, physical GPU, PID and log path; which obsolete UTK/Q2 queues were disabled, whether any obsolete training processes are still running. Never claim to have launched/stopped anything without verification.
2. **Validation tuning matrix:** backbone × alpha × seed; mean ± SD, selected alpha, candidate-grid boundary caveat; avoid cherry-picking.
3. **Completed Phase A Q1 comparison:** validation-selected alpha by backbone and seed 0–2 DENSE versus compatible EVEN results, with honest paired CI and its limitations.
4. **Direct short answer to reviewer Q1:** report the completed three-seed validation-selected DENSE variant against EVEN, stating explicitly that there is **no Phase B**, that the same three tuning seeds were used for test reporting, and that DENSE has greater labeled exposure; the low-alpha mass-matched test is a distinct theory-motivated fixed-mass experiment. Do not make unsupported well-tuned-global-optimum or held-out-confirmation claims.
5. Source git SHA, source+config hashes, exact run commands, output roots and artifact inventory.

Use existing local server repositories and private data. Do not overwrite other experiments, publish confidential datasets or checkpoints to this **public** GitHub repository, or leak private review content. If you have no access to remote GPU hosts, report the blocker explicitly and provide reproducible launch commands; never pretend you executed them.

**Priority:** final written Q1 reply from already completed runs. **Absolutely no Phase B or other new training.**
