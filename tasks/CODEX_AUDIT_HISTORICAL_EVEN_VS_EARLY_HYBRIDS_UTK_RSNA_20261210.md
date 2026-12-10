# Codex priority analysis task — audit historical sparse EVEN versus early FRONT+EVEN and BACK+EVEN (UTKFace & RSNA)

## Immediate researcher request (2026-12-10)

The researcher sees a possible RSNA benefit from early **BACK+EVEN**, and asks for an **independent, read-only compatibility and paired-comparison audit** against the existing historical **sparse EVEN** control. **Check first; do not presume the cross-campaign comparison is valid.**

Do both **UTKFace 5% / Plain / ResNet-50** and **RSNA 5% / Plain / ResNet-50**, seeds 0, 1, 2, 30 epochs. Compare precisely these three native weak-to-strong arms:
- historical **sparse EVEN** (the high-resolution R50 baseline, not dense EVEN);
- new **FRONT+EVEN / W→S** in the first three epochs, native sparse EVEN thereafter;
- new **BACK+EVEN / W→S** in the first three epochs, native sparse EVEN thereafter.

Do NOT accidentally include W→W in the three-arm main comparison, except as supplemental context. Do NOT confuse the early hybrids with historical pure FRONT or pure BACK schedules. Do NOT use mass-matched weak-coefficient DENSE-EVEN or unit-strength full-density training as the baseline. The new hybrid factorial study is already **24/24 COMPLETE_VALID**; preserve it, do not rerun it.

### Numbers to independently verify, not to copy as presumed compatible

From archived prior high-resolution three-seed summaries:
- UTKFace historical sparse EVEN test MAE **6.8003 ± 0.1416 years**;
- RSNA historical sparse EVEN test MAE **14.2192 ± 0.6613 months**.

From the completed new factorial campaign (W→S only):
- UTKFace FRONT+EVEN **6.7333 ± 0.0811**, BACK+EVEN **6.7603 ± 0.0800** years;
- RSNA FRONT+EVEN **14.5846 ± 0.6384**, BACK+EVEN **13.4623 ± 0.6287** months.

These suggest exploratory mean-only hybrid-minus-EVEN differences UTKFace ~-0.067/-0.040 years and RSNA ~+0.365/-0.757 months, respectively. **Neither cross-campaign pairing nor scientific equivalence is established by these numbers.** Do not promote a numerical improvement to an experiment finding until audited.

## Exact paths to locate and read

New factorial campaign:
- `/nobackup/enzez/early_anchor_bootstrap_20261209/` on gpu01 (UTKFace) and gpu02 (RSNA).
- Report generated from gpu04 repository: `reports/early_anchor_bootstrap_20261209/`; final report's `seed_results.csv`, `paired_seed_deltas.csv`, `per_condition_manifest.csv`, `validation_history.csv`, `training_source_hashes.csv`; per-run `config.json`, `history.csv`, `metrics.json`, `test_predictions.npz`, `schedule_epoch_XX.json`, `reference_probe.json`, `bootstrap_cohort.json`.
- New scientific schedule: UTK `U=563, K=29, C=6`; RSNA `U=1348, K=71, C=15`; **the hybrid treatment is ONLY epochs 1–3**, native centered sparse EVEN from epoch 4.
- Task and execution specification: `tasks/CODEX_EARLY_ANCHOR_TIMING_INVARIANCE_BOOTSTRAP_2X2_UTK_RSNA_20261209.md`.

Historical baseline provenance:
- Find the **actual three high-resolution Plain R50 EVEN seed-0/1/2 run artifacts**, config/run manifests and source snapshots, especially under prior high-res waveform and dense campaigns. Search `reports/highres_dense_20261208/` and related historical RSNA/UTKFACE placement/waveform output on gpu04/gpu01/gpu02. Historical summaries alone do not establish the correct baseline.
- Consult `tasks/CODEX_PRIORITY0_MASS_MATCHED_DENSE_EVEN_HIGHRES_RSNA_UTKFACE_20261206.md` and historical waveforms tasks for references and location clues. The dense task is NOT the EVEN baseline.
- Verify each historical `EVEN` run's test metric from its selected checkpoint and saved predictions; verify source/config fingerprints of exactly these runs, not just their parent campaign labels.
- If any historical raw artifact is inaccessible or missing, stop that comparison at **NOT AUDITABLE** (do not fabricate evidence, CI or paired statistics). Report exact missing path/field.

## Mandatory reproducibility/equivalence checklist

For **each dataset and seed**, compare historical EVEN to the new hybrid's common native recipe, and generate a machine-readable, side-by-side compatibility matrix, identifying **MATCH / EXPLAINED DIFFERENCE / SCIENTIFIC MISMATCH / UNKNOWN**:
1. Dataset version, full train/validation/test split IDs and hashes, label ratio, labeled IDs and order, unlabeled IDs, normalization/target units and inverse transform, task metrics, validation selected checkpoint rule, best epoch versus last epoch, full test-set identity and exact evaluation script (and predictions if saved).
2. Model architecture/backbone and pretrained weights/initialization hashes, state_dict key shapes, native Plain detached pseudo-label formulation, weak/strong augmentation implementations and RNG ownership, pseudo-target source, supervised objective, supervised-versus-unlabeled loss weighting/scale, optimizer (Adam/AdamW), weight decay, gradient clipping, LR scheduler, batch sizes, `U,K`, number of epochs, data loader recycling, distributed/GPU flags, BN/dropout train/eval behavior and gradient accumulation. Check total 30K unit-strength supervised anchor updates and 30U unlabeled-containing optimizer positions across experiments.
3. **Critical: exact historical EVEN anchor positions for every epoch**, including index convention, centered versus other rounding, first/last positions, duplicates and whether units are iterations versus batches. Compare to new hybrid's epoch-4-to-30 EVEN schedule. A schedule mismatch is a treatment/control confound. The new hybrid first-three-epoch schedule difference is intentional.
4. Compare **seed-specific train split and initialization**, then saved per-epoch source ID/tensor/augmentation hashes where available. New four-arm pilot has internally matched streams, but **historical EVEN might differ in unlabeled/labeled augmentations or sample ordering** due to changed RNG and preprocessing, and raw source parity alone does not prove equivalence. Independently audit this and document any unobservable pairing limits. For this experiment, the chronological allocation differences across schedules are intentional but input identity schedules should be matched as closely as possible.
5. Compare training software source snapshot SHA256, relevant patched files, environment torch/torchvision/CUDA/cuDNN/Python, nondeterminism flags, device types, checkpoint selection and side effects of diagnostics. The new campaign uses some GPU environment differences; distinguish operational from scientifically meaningful differences, but do not declare bitwise equivalence across hardware.
6. For waveforms, compare fixed-probe 32-image IDs/labels/normalization/hash/measurement timestamps. **Probe mismatch does not automatically invalidate comparable final TEST MAE if full test splits/metrics match**, but does invalidate direct longitudinal waveform pooling. Keep test comparison and waveform compatibility verdicts separate.
7. Verify archived baseline n=3 and new arms n=3 correspond to **the same three seed IDs 0/1/2**, not merely equal seed counts. Cross-campaign same seed number is not automatically a mathematically paired realization; report pairing strength explicitly.

## Conditional statistics after audit

If and only if **test results and the underlying scientific protocols are sufficiently equivalent**, produce:
- One 3×2 (EVEN / FRONT+EVEN / BACK+EVEN × UTKFace/RSNA) mean ± **sample SD** table based on the newly verified **three per-seed raw metrics**. Clearly label historical EVEN as a distinct campaign.
- For each dataset, seed-level (F−E), (B−E), (F−B) values, paired means ± sample SD (ddof=1), relative differences versus matched E, and **n=3 paired t 95% CIs with df=2**, but label any only-nominal seed matching as **cross-campaign exploratory / not rigorously paired** rather than claiming paired inference. Where seeds are not genuinely aligned, report only descriptive contrasts; do not call them paired t CIs.
- Verify the candidate `RSNA BACK+EVEN vs EVEN ~-0.7569 months (~-5.32%)` directly from trusted raw seed-level outputs; show whether each seed benefits, whether effects are dominated by one seed, and the uncertainty. For UTKFace, assess if small differences are within run-to-run variance; avoid overstating.
- Check also validation-selected best checkpoint and full-validation curves (if accessible), model/test-output verification; do not cherry-pick later checkpoint or measure the cohort labels as test.
- If historical EVEN is **not** comparable, state the exact blocker and scientifically minimal remedy. **Do not launch new training or a replacement EVEN run automatically**; request researcher approval first. The likely clean prospective fix would be up to **six** fully matched sparse EVEN controls, one per dataset×seed, run with new campaign native recipe and identical diagnostics; only suggest if needed.

## Deliverables and scope

Produce a concise evidence-based English audit report with:
- explicit **dataset-level TEST-MAE comparability verdict** and **separate waveform comparability verdict**, with evidence;
- exact source/artifact paths and relevant SHA256/manifest comparisons;
- full verified 3-arm table and per-seed contrasts **only when justified**;
- precise reasons for any mismatch; implication for whether the apparent RSNA BACK+EVEN advantage can be included in Paper 1;
- recommendation: use archived baseline / label exploratory / request six new matched EVEN controls.

Write a read-only analysis and machine-readable comparison artifacts, e.g. `reports/early_anchor_bootstrap_20261209/analysis_even_compatibility/` (CSV/JSON, and plots only if useful). **No changes** to original trainer configs, source snapshots, datasets, models, test predictions, historical results, job registry, current queues, or manuscript. No new GPU jobs or test inference. Preserve the completed 24/24 campaign's authoritative states and prior reports. The task should be carried out on the cluster by the operational Codex agent; this committed GitHub file alone does not execute the remote audit.
