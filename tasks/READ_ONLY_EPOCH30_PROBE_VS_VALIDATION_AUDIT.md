# Codex: READ-ONLY audit — why does JITTER-8 look better on an epoch-30 probe plot while EVEN has better test MAE?

**Do not start or stop any training, launch instrumentation, change jobs, recompute best checkpoints, or modify original artifacts.** The user wants to verify and explain this apparent mismatch from already-completed results. This is separate from the ongoing Part A/B work.

## Context / primary comparison

Pilot: `gap_shape_drift_pilot_20261202`, canonical 5%-labeled Plain Uniform objective, same supervised-anchor count/update budget within dataset. Begin with **RSNA / ResNet-50 / seed 0 / epoch 30**, comparing **EVEN** with **JITTER-8**. The posted plot suggests the *fixed 32-image validation probe's normalized-target supervised MSE* is often lower for JITTER-8 than EVEN at epoch 30, yet the 3-seed **held-out test MAE** favors EVEN: RSNA/R50 EVEN 13.6123 ± 0.3501 vs JITTER-8 13.7870 ± 0.4468 months (means ± sample SD). This is not a contradiction unless they concern the same data, model checkpoint and loss metric.

Also check **UTKFace / R50 / seed 0 / epoch 30** (EVEN vs JITTER-8, same observation); assess seeds 0,1,2 to avoid drawing conclusions from seed 0 alone.

## Exact files to inspect

Use the actual server-private attempt directories under:
`/nobackup/enzez/gap_shape_drift_pilot_20261202/`

And existing coarse figures/report under:
`/nobackup/enzez/gap_shape_part_a_trajectory_20261202/results/coarse_20261202/`

Read each condition's existing `reference_events.csv`, `reference_probe.json`, `anchor_drift.csv`, `history.csv`, `metrics.json`, `metadata.json`, `status.json`, plus saved checkpoint metadata or `best.pt` **read-only**. Use per-host artifact paths if centralized SSH aggregation is stale. Trace provenance by full path, dataset/backbone/schedule/seed, config hash, split/probe digest, and observed checkpoint epoch. Be careful: the diagnostic epoch-30 probe values are usually from the *epoch-30 model*, but test MAE is reported from the **validation-selected best checkpoint**, which may be an earlier epoch.

## Questions to answer with evidence

**1) Is the visual impression numerically true?**
- Extract the *measured* pre/post anchor probe MSE observations at **epoch 30** from EVEN and JITTER-8 for RSNA/R50/seed 0. No interpolation of unobserved intervals.
- Report epoch-30 probe MSE mean/median and distribution/quantiles across *actually sampled events*, ideally compare matched common step indices if they exist; be explicit that schedules have different anchor positions and event counts/placement may affect simple event averages.
- If the same 32-image probe has the same sample/hash and transforms, confirm. Note that a fixed validation-probe MSE is not full-validation MAE.

**2) What does full validation say at the SAME epoch?**
- Extract **epoch-30 full validation MAE** from `history.csv` for BOTH conditions (per seed 0; repeat seeds 1/2); this should be in months/years as applicable.
- Extract **best validation epoch and its MAE** for EACH schedule; confirm whether they differ. Compare full epoch-30 validation MAE to best-val and final test MAE in a concise table.
- If test results were evaluated from the best checkpoint, explicitly distinguish that from epoch-30 probe. Never falsely equate test with epoch-30 model.
- Only if saved epoch-30 state already exists and evaluation can run safely read-only, consider calculating probe MAE on the SAME probe at the same checkpoint to distinguish data-set vs metric effects. Do not recreate training or overwrite files. If not available, report the limitation.

**3) How stable is the apparent advantage?**
- Build paired seed-level tables for **RSNA/R50** and **UTKFace/R50**, seeds 0/1/2: epoch-30 probe normalized MSE summary; epoch-30 full validation MAE; best-val MAE/epoch; best-checkpoint test MAE. Explicitly state whether the probe ordering is consistent across seeds.
- Check if the mean test difference could be dominated by a seed; report per-seed `JITTER8 - EVEN` in the original target units (RSNA months; UTKFace years). State n=3 and avoid unwarranted significance claims.

**4) What actually explains the mismatch?**
Separate empirically supported causes from hypotheses:
- **Metric mismatch:** normalized MSE on a fixed 32-image probe vs MAE in original units.
- **Sample mismatch:** small validation probe vs full validation vs held-out test.
- **Checkpoint mismatch:** epoch-30 model vs validation-selected best checkpoint.
- **Seed aggregation mismatch:** one seed/epoch plot vs n=3 test average.
Do NOT automatically claim overfitting, generalization gap, or bias unless direct artifacts support it. Do not claim all probe steps are comparable across different anchor schedules; event timestamps differ.

## Deliverable

Return one compact table with rows `dataset | backbone | seed | schedule | e30 probe MSE [clearly defined summary] | e30 full-val MAE | best epoch | best-val MAE | best-checkpoint test MAE` plus a small per-seed JITTER8-minus-EVEN comparison and a **2–4 sentence verdict**: which of the four explanations is actually supported, and whether JITTER8 is genuinely better on the full validation metric at epoch 30 or only on the fixed probe.

Provide exact private artifact paths, code and row references, and any unresolved missing measurements. **Do not train, relaunch, or publish patient-level data, private predictions, or confidential review context.** Do not post detailed private numeric results in public GitHub comments; report results directly in the Codex session.
