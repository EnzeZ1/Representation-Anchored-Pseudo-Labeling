# Codex execution task — RSNA controls for two specific evaluation questions

> **2026-12-01 CORRECTION; supersedes the previous UTKFace extra-batch experiment request.** Read this file FIRST. The previous Dense-FRONT/EVEN/BACK design added 29 batches on top of fully weighted dense training and does **not** directly answer the two questions below. This task does NOT authorize deleting prior results or interrupting unrelated jobs.
>
> Experimental provenance and code belong in the existing private server workspace, not in public GitHub artifacts. Keep private manifests, model outputs and any unpublished review documents off this public repository.

## Goal: answer exactly these TWO questions, not a different research project

**Q1 — Well-tuned conventional DENSE benchmark on RSNA:** The existing low-alpha dense mass-matched schedule already has lower mean test MAE than sparse EVEN for both RSNA backbones. Provide a real, sufficiently tuned **standard dense mixed-supervision baseline** and a fair, explicit comparison; never claim EVEN wins against DENSE if the data disagree.

**Q2 — EVEN's isolated contribution, matching coverage/exposure/steps across methods:** Compare **FRONT, EVEN and BACK** within each SSR objective with the same supervised-containing step coverage, labeled exposure (batch count *and, where possible, identical sample IDs*), number of total optimizer steps and unlabeled-data exposure. Apply the matching protocol to more than one method, especially **Plain Uniform** and **UCVME**, rather than conflating Sparse EVEN vs Dense (which have unequal labeled exposure). Explain what matching means; don't imply the different pseudo-label objectives are identical across methods.

## 0. URGENT process audit on gpu01/gpu02 and any prior RSNA host

Researcher reported gpu02 had 8 idle cards and gpu01 had 4, but availability must be confirmed live.

- Enumerate actual running PIDs, per-GPU utilization, job queues, argv/config, logfile paths, last progress, owners and output roots.
- **Do not terminate the RSNA 5% alpha-sweep** already launched: alpha `0.25` and `1.0`, R50 and DINO, seeds 0,1,2, reportedly 12 runs, plus any valid historical `71/1348` reference. Inspect whether those runs still exist/running/complete, avoid duplicate dispatch, and preserve all artifacts.
- The previously requested **UTKFace extra-29-batch Dense-FRONT/EVEN/BACK (18 runs) is deprioritized**. Stop *further QUEUED dispatch only* after verifying which queue belongs to it. Inventory already-running jobs and preserve their outputs. Report their progress and ask the researcher before terminating active processes unless safely pausing obsolete owned workers is already explicitly authorized by their current session. Never disrupt unrelated jobs or delete results.
- Report audit before starting additional work; if no server access, do not claim to have launched or stopped anything.

## 1. Q1: benchmark a well-tuned conventional dense loop, **RSNA Bone Age 5%**

**Baseline definition:** 1348 SSL optimizer steps/epoch, supervised MSE plus fixed underlying unlabeled consistency objective at **every** step, all training hyperparameters held fixed except supervised coefficient `alpha`. An ordinary dense loop is not the novel scientific hypothesis itself. The original **weak dense / nominal mass matched** (`alpha = 71/1348 ≈ 0.05267`) is a separate theoretically motivated control, not a well-tuned default baseline.

Use identical RSNA 5% split manifests per seed, 30 epochs (verify exact historical protocol), R50 and DINOv2-S/14, same augmentation and optimizer settings, data sampling policy, unlabeled weight, best-validation checkpoint selection, train/val/test split, source and hardware precision within a meaningful comparison. Alpha candidates at least `71/1348`, `0.25` and `1.0`, reusing completed runs if scientifically identical. If validation favors a grid boundary, consider targeted extension (e.g. `0.1`, `0.5`, `2.0` as justified) instead of advertising a tiny grid as a globally tuned optimum. **Select alpha using validation MAE only**, separately by backbone if necessary. Report every attempted alpha and validation mean±SD. Freeze the choice before a held-out evaluation on paired seeds 3,4,5 if compatible historic EVEN controls exist. Do not use test MAE to select alpha; do not fabricate tuned performance. If protocol differences preclude reusing historic runs, explain precisely and rerun only needed matched cells.

Report: `alpha | backbone | n | validation MAE | final test MAE | SD | chosen? | compatible control?` plus comparison against existing RSNA EVEN on paired compatible seeds. Label nominal coefficient mass matching vs actual labeled exposure explicitly.

## 2. Q2: direct fixed-budget placement controls within **Plain and UCVME**, on RSNA 5%

**First reuse and audit the existing campaigns** rather than initiating redundant jobs:

- RSNA Plain / Uniform: purported **48 runs = 4 schedules × 2 backbones × 6 paired seeds (0–5)**, including FRONT/EVEN/BACK and DENSE-mass-matched; the strict placement trio has **1348 steps and 71 full-strength supervised anchors per epoch**.
- RSNA uncertainty-aware UCVME: purported **24 runs = 4 schedules × 2 backbones × 3 paired seeds (0–2)** under a fixed-budget placement design. Audit true UCVME loss, batch semantics, step count and source before asserting matching.

For **FRONT / EVEN / BACK within each method** verify from logged, as-run code (not assumptions):
- identical `1348` optimizer updates/epoch and epoch/total budget;
- identical `71` supervised-containing anchors/epoch, supervised coefficient and `71` labeled minibatch exposures/epoch;
- same split, seed, labeled sampler and (if possible) matched sequence of actual labeled sample IDs; same number of unique labeled examples visited;
- identical `1348` unlabeled updates and number of unlabeled samples/views seen per epoch;
- no hidden warm-up, extra supervised passes, optimizer steps or native supervision on non-anchor steps; method-specific unlabeled loss preserved *within each method*.
- **Coverage ambiguity:** report BOTH (a) coverage of optimizer positions with supervised gradients (71/1348) and (b) dataset/pseudo-label acceptance coverage, if a method dynamically weights or selects unlabeled examples. If pseudo-label acceptance cannot be fixed without changing a method, state that it is endogenous and report it separately; do not assert pseudo-label acceptance is matched when it is not.

**Across methods** align the *same numerical budgets and matched data protocol* (71 labeled exposures, 1348 total updates, identical label splits and unlabeled coverage where method permits); do not try to equalize different methods' learning objectives or claim absolute Plain-vs-UCVME differences causally identify EVEN. The estimand is `FRONT - EVEN` and `BACK - EVEN` within each method/backbone/paired seed. If existing UCVME is not actually matched, fix with the smallest new experiment necessary; preserve old results with a clear provenance label.

For context ONLY (verify raw paired values before using): previous RSNA 5% mean MAE:
- Plain R50 `FRONT 18.714 / EVEN 14.635 / BACK 16.849 / DENSE-mass 12.315`
- Plain DINO `26.573 / 18.125 / 26.105 / 14.312`
- UCVME R50 `14.992 / 13.055 / 14.806 / 12.710`
- UCVME DINO `19.755 / 19.087 / 21.801 / 16.166`

The DENSE column is **NOT matched-exposure placement evidence**. Only the FRONT/EVEN/BACK comparison isolates fixed-anchor timing. Compute actual per-seed paired differences, sample SD, 95% CIs from raw results; acknowledge CIs containing zero, especially some R50 contrasts, and avoid universal test-error claims.

## 3. Relation to prior paper results and interpretation

Original UTKFace 5% Table 7 is a **theory-motivated weak-DENSE mass-matching hypothesis**, not an established tuned baseline:
- EVEN-29: 29 supervised steps among 563, weight 1;
- weak DENSE: 563 supervised steps, weight 29/563.
Both have nominal supervised coefficient mass 29; exposure 29 vs 563 is **not** matched. The original theorem is about `sum_m h_m^2` for gaps between supervised anchors: it does not prove generalization, nor ordering for differently weighted dense schedules.

Do not replace Q1/Q2 with a new experiment about adding extra labeled batches to full-weight dense SSL. That question is optional follow-up, currently lower priority.

## 4. Deliverables and direct answer format

1. **Immediate operational audit**: active/queued/stopped per experiment, hosts, physical GPU, PIDs, logs, expected versus actual counts; distinguish RSNA alpha and obsolete UTKFace extra-batch queue.
2. **Run reuse matrix**: condition × backbone × seed, validation/test status, source/git/config checksum, real schedule/labeled exposure/step counts, whether strictly comparable.
3. **Only necessary additional training**: finish the RSNA alpha tune/held-out comparison, and repair/repeat UCVME placement only if existing controls fail matching. Keep independent output roots; never overwrite old run artifacts.
4. **Direct scientific results** with two labeled paragraphs/tables answering Q1 and Q2. Q1: alpha tune protocol, actual validation-picked alpha and paired held-out DENSE-vs-EVEN results; if pending, say pending. Q2: matched coverage/exposure/updates for FRONT/EVEN/BACK across Plain/UCVME, with per-backbone paired effect and CI. Distinguish mean ranking vs significance.
5. Commit only safe code, summary scripts and metadata documentation to an isolated branch, with no protected data/results or reviewer identifiers. Reference exact paths and log commands.

After reading this revision, **do not continue the old task**. Start with the process audit and the Q1/Q2 evidence matrix. Reply with actual status, not a hypothetical plan.
