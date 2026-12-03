# Codex task — verify completion, refresh cross-seed trajectory figure at Epoch 0 / 10 / 20 / 30

**User request:** Current gap-shape pilot should be nearly finished. Check the actual completion/validation status and regenerate the **previous RSNA / ResNet-50 cross-seed comparison figure**, now showing training stages **0, 10, 20, 30 together**. This is a **read-only audit and plotting task**. Do not launch or stop training, modify queue state, alter original experiments, overwrite existing figures or use stale central aggregation as the source of truth.

## 1. Check the campaign first

- Verify the 60 original condition-runs from `/nobackup/enzez/gap_shape_drift_pilot_20261202`: 5 schedules × 2 datasets × 2 backbones × 3 paired seeds. Schedules: `even`, `jitter8`, `jitter16`, `power_front`, `power_back`.
- Audit live host-local artifacts/status on gpu01, gpu02, gpu04, since earlier the central cross-host aggregator was stale due to SSH authentication. Do not report all 60 complete unless evidence supports that.
- For each run, confirm 30-epoch history, status/metrics, matching source/config, validation-best checkpoint reload and one final test; count `COMPLETE_VALID`, active, incomplete, failed, and truly missing.
- Also check the **separate four approved high-resolution Part A instrumentation runs**, if present. Report not-started/running/completed and their output paths. Do NOT dispatch them as part of this status check.
- Give a compact current status table and any remaining actual work.

## 2. Main figure to update

Prior figure: RSNA Bone Age 5%, ResNet-50, seeds 0/1/2, schedules `even`, `jitter8`, `jitter16`, `power_front`, `power_back`, across-seed anchor-index-aligned mean ± sample SD. Previously plotted Epoch 1, 10 and 30, with Power epoch-30 results partially missing.

Please produce a **fresh single PNG** with four epoch columns **0, 10, 20, 30** and the same five schedule rows, keeping consistent colors/legend, the same normalized 32-image validation probe definition, and clear pre/post-anchor markers and vertical update segments.

**Important: Epoch 0 versus Epoch 1.**
- Training epoch 1 corresponds to the first training pass. **Epoch 0 is the initialization state before any optimizer update**, not an epoch with 71 anchor events.
- First search existing event logs, initialization reference measurements and checkpoints for an actual fixed-probe `R(theta_0)` on each seed and schedule. If a real, comparable initialization measurement exists, draw it as an explicitly labeled **initial-state point** (or a compact initial-state comparison panel), **not a fake within-epoch trajectory**. For matched seed/model initialization, values should match across schedules (verify).
- If epoch-0 probe loss was NOT recorded and cannot be recovered from a stored identical initialization state, **do not invent, interpolate, or relabel Epoch 1 as Epoch 0**. Instead output (a) the best true-data four-column figure **Epoch 1,10,20,30**, clearly explaining that Epoch 0 was unavailable, and (b) an optional separate four-stage chart including an empty/not-recorded Epoch 0 placeholder if needed. Ask before doing new inference/training to reconstruct missing data.
- **Use actual epoch 20 data** from recorded diagnostic epochs 1/5/10/20/30; do not conflate it with epoch 10 or 30.

## 3. Plot rigor

- Within each actual measured epoch, use the original `reference_events.csv` pre/post values and the actual anchor ordinal (1..71). Mean ± **sample SD (ddof=1)** over seeds 0/1/2. Do not smooth.
- For jitter conditions, anchors differ in their actual optimizer-step positions across seeds: label the x-axis **anchor index**, NOT optimizer step. Do not claim this is a time-step-aligned mean trajectory. Make an optional single-seed step-aligned overview separately if helpful.
- Lines across gaps must be **dashed** and described as connecting observed endpoint values, not as observed interior dynamics. Pre→post anchor changes are observed; mark them with **solid vertical segments**.
- Show true `n` per epoch/schedule. Prior snapshot POWER-FRONT and POWER-BACK at Epoch 30 had only **2/3** seeds. Recheck whether the third seed finished; **never pool incomplete runs and never silently label n=2 as n=3**.
- Keep one y-axis scale across rows within each epoch column, while using independently labeled scale for different epoch columns if necessary to retain late-stage detail. A separate short-caption or inset for extreme early spikes is okay; never truncate spikes without explicit note.
- Show source date/time snapshot, probe definition (normalized supervised MSE on 32 validation images), and a legible legend.

## 4. Deliverables / requested report

- Actual completion check: `completed / running / failed / missing`, plus host and artifact evidence. Explicitly give separate status of four high-resolution instrumentation runs.
- One refreshed cross-seed comparison PNG with all five schedules and four stages (0 if real data exists; otherwise 1,10,20,30). Save **new** filenames under a new analysis directory; do not overwrite previous plots.
- Optional vector PDF of same figure, actual data CSV, analysis script, reproducibility/source hashes.
- 3–5 sentences on observed trajectory behavior: amplitude of pre/post local corrections, early/late excursions, and whether even appears to have lower observed upper-tail excursions, without asserting a universal theoretical or final-MAE ordering. Explicitly mention n=3 limitations and unobserved gap interiors.
- Return **actual file paths** to the resulting PNG/PDF and an honest statement about Epoch 0 observability.

**No new 60-run pilot variants, no new seeds, no alpha tuning, no automatic reruns.**
