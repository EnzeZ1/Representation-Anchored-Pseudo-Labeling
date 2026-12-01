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
- To address the reviewer's tuning request, examine the validation trend **as a separate coefficient-sensitivity analysis**, not as a test of the fixed-mass hypothesis. If the optimum is on the grid boundary and GPU/budget permit, consider a small *predeclared* extension on the relevant side (e.g. `alpha=2.0` if 1.0 wins, or `alpha=0.1` if the lower end wins); execute only when scientifically warranted and avoid uncontrolled sweeps. Report clearly whether additional tuning was performed and the finite candidates explored. It is not necessary to launch extra grid points solely for appearance.
- Produce alpha-by-backbone-by-seed validation results, mean ± SD and precise configuration compatibility notes.

## 2. Phase B — frozen-alpha held-out paired comparison

Once alpha has been selected by Phase A validation, **freeze** it and, if resources are available, evaluate with **held-out paired seeds 3,4,5** for both backbones (normally **six DENSE runs in total**). Reuse existing runs ONLY if truly identical to the frozen configuration.

- Pair against historical RSNA 5% **EVEN** results for the exact same backbone, seed, data split, model settings, optimizer, unlabeled loss, epoch budget and validation-selected checkpoint rule. Check the source provenance carefully.
- Do not use ANY test results to select alpha; final test evaluation should be once per trained run after selecting its checkpoint on validation MAE.
- Report mean test MAE ± sample SD by backbone and the paired **`DENSE − EVEN`** differences, per-seed deltas, mean ± sample SD and a 95% paired CI (be explicit n=3; no categorical claim if CI crosses 0).
- **Important fairness limitation:** Sparse EVEN uses only 71 labeled minibatch exposures/epoch; dense α-sweep uses 1348. Although they share 1348 optimizer steps, they are **not labeled-exposure matched**. Clearly state this; Q2's separate matched FRONT/EVEN/BACK experiment already addresses isolation of sparse placement, so do not claim Q1 itself provides an exposure-matched causal attribution.
- If historical controls are incompatible, report exactly which dimensions differ and the minimum valid reruns, rather than mixing results or silently changing the recipe.

## 3. Output requirements

Reply with:
1. **Real operational status:** which Phase A jobs are running/completed/failed, host, physical GPU, PID and log path; which obsolete UTK/Q2 queues were disabled, whether any obsolete training processes are still running. Never claim to have launched/stopped anything without verification.
2. **Validation tuning matrix:** backbone × alpha × seed; mean ± SD, selected alpha, candidate-grid boundary caveat; avoid cherry-picking.
3. **Frozen Phase B matrix:** backbone × seed × alpha × chosen validation epoch × DENSE MAE × compatible EVEN MAE; paired test differences/CI where available.
4. **Direct short answer to reviewer Q1:** report the validation-selected DENSE variant and whether it beats EVEN on comparable paired RSNA runs. State explicitly that this **supplementary tuning analysis** changes nominal supervised mass and labeled exposure relative to sparse EVEN, while the previously reported weak DENSE (alpha=71/1348) is the separate **theory-motivated fixed-mass hypothesis test**. Distinguish pending from final.
5. Source git SHA, source+config hashes, exact run commands, output roots and artifact inventory.

Use existing local server repositories and private data. Do not overwrite other experiments, publish confidential datasets or checkpoints to this **public** GitHub repository, or leak private review content. If you have no access to remote GPU hosts, report the blocker explicitly and provide reproducible launch commands; never pretend you executed them.

**Priority:** complete and properly analyze Q1; **no more Q2 training**.
