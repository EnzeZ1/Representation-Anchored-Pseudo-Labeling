# Codex research task — FAST UTKFace test of two excursion hypotheses (2026-12-03)

**Researcher priority: speed.** Investigate two hypotheses from actual Plain SSR experiments on **UTKFace 5%**, starting with **ResNet-50**. Do the read-only portions **first and report results immediately**, rather than waiting for extra training. No full 30-epoch rerun, no new seeds/backbones/schedules, no new full benchmark campaign, no interventions on completed pilot/focused artifacts.

## Hypotheses

**H1: “Bad pseudo-labels” versus “good pseudo-labels.”** Some repeated pseudo-label consistency updates may be harmful and produce sustained upward supervised-reference-risk motion; good ones may not. Test whether a measurable **pseudo-label-error proxy** predicts the sign/magnitude or persistence of `Delta R` in a way that does not just restate `R` itself. Original unlabeled samples have no target y; **never claim direct ground-truth error for these batches**. A labeled diagnostic cohort is a proxy, not the actual unlabeled training-batch pseudo-label error.

**H2: Early suppression matters later.** Lower early **anchor-relative positive excursions** may be associated with lower late supervised-reference-loss level (and possibly better held-out test MAE), beyond simply different early initial loss.

Also inspect the user's observed **post-anchor rebound/resets**: after a local correction, does reference loss stay low or rapidly rise again? Do not assume every post-anchor update is beneficial.

## Exact existing artifacts

- Original completed 60-run gap pilot: `/nobackup/enzez/gap_shape_drift_pilot_20261202/attempts/` (UTKFace/R50 and UTKFace/DINO seeds 0,1,2 × EVEN/JITTER8/JITTER16/POWER-FRONT/POWER-BACK); saved per-run `reference_events.csv`, `anchor_drift.csv`, `history.csv`, `metrics.json`, configs, probe details.
- Focused 10-run complete high-resolution data: UTKFace R50 **seed 0**, 5 schedules, epochs **1/5/10/20/30**, every **2 optimizer updates** in local steps **0–199**, plus pre/post at anchors:
  - `/nobackup/enzez/gap_shape_part_a_focused_20261202/` (EVEN/JITTER16)
  - `/nobackup/enzez/gap_shape_focused_extension_20261202/` (JITTER8/POWER-FRONT/POWER-BACK).
  - Final summary/figures `/nobackup/enzez/gap_shape_focused_extension_20261202/results/final_20261203_054832/`; preview `/nobackup/enzez/Representation-Anchored-Pseudo-Labeling/preview/part_a/focused_final_20261203/`.
- Existing source provenance is frozen; verify probe tensors, input batch streams and logging semantics before making exact comparisons. Focused reruns have known numerical divergence from original pilot despite seed/input matches, so **do not pool focused and original traces** as if they were the same optimization trajectory.
- Training actual `L_u` is weak→strong detached pseudo-label MSE, and anchor update is **joint `L_u+L_s`**; alpha=1 at anchors, lambda_u=1; score `R` is fixed-probe validation normalized MSE.

## Phase 1 — immediate, read-only (highest priority)

**A. Anchor-rebound analysis** on five **UTKFace/R50/seed0** focused high-res traces:
- For each anchor in fully observed local step windows, measure `pre R`, `post R`, immediate change `C=post-pre`, maximum and final observed `R` before the next anchor, `positive excursion=max(0,max_within_gap R-post R)`, rebound fraction relative to correction (define carefully, avoid dividing by ~0), time to return above pre-anchor level, and gap length.
- Report fraction of correcting anchors (`C<0`) where next observed 2-step samples ever exceed post-anchor level, and fraction exceeding *the pre-anchor* level, with time-to-rebound; show separate early epochs 1/5/10 and late 20/30. **Beware: 'no rebound' must distinguish `not observed` from `no observed rebound`; exclude truncated gaps from complete-gap summaries.** No fabricated per-step paths.
- Make one compact plot with 3 illustrative measured rebound patterns (persistent reduction, gradual rebound, large excursion) AND full per-condition summary including positive excursion p90/p95; label actual epochs/steps/schedule.

**B. H2: early excursion versus late level**:
- Use original UTKFace original pilot **all 5 schedules × 3 seeds × 2 backbones** if logged diagnostic events allow. Primary analysis within backbone, with n=15 condition-runs each, and seed/schedule-aware breakdown. If events at diagnostic epochs 1/5/10/20/30 are present, define `early_score` from per-gap positive endpoint drift / observed pre-anchor spike magnitude at epochs 1/5/10 and `late_level` from post-anchor reference MSE at 20/30; also test vs selected-checkpoint final test MAE. Report **absolute** score and **baseline-adjusted** score (relative to own epoch-start or prior post-anchor), since initial/probe reference MSE varies across seeds.
- Paired within-seed comparisons to EVEN are more informative than pooled schedule-level correlation. Report scatter with schedule symbols, seed IDs and Spearman/Pearson descriptive correlations; no claiming independent samples from serial anchors; n=3 unique seeds per setting. Do not say predictive/causal if only correlation.
- Confirm if 32-image validation probe differs across seeds, target scalers differ; normalized MSE comparisons across seeds must be qualified. The late-level is at recorded anchor states (sampling-density biased), not exact step-time average or asymptotic 'convergence'. A secondary R50 seed0 high-res analysis may use uniform time-step grid, but cannot create independent seeds.

**Output Phase 1 immediately**: figure(s), CSVs, a concise verdict H2 supported/mixed/not supported, and rebound frequency. If execution access cannot look at all GPU servers, use available local copies and clearly label missing coverage; do not block Phase 1 for H1.

## Phase 2 — fastest defensible H1 pseudo-label-quality proxy

**Inspect existing logs/arrays FIRST** for pseudo-target predictions or labeled diagnostic examples at the SAME step states as measured high-res reference risk. If available use those directly. Otherwise:
- For a **small, isolated, strictly optional diagnostic** if needed for H1, reuse the frozen UTKFace/R50 seed0 source, use only **one schedule (prefer JITTER16 due early excursions)**, and at most **epoch 1** with measurements in the **first 200 optimizer steps**; optionally the whole one epoch only if essential to reproduce the exact input schedule. No 30 epochs. No other conditions unless separate approval.
- Make **32–64 training-labeled diagnostic examples** in a fixed read-only cohort **disjoint from the supervised-reference validation probe**; use weak augmentation to compute `pseudo = stopgrad f_theta(x_weak)` and their available true y to estimate `pseudo MAE`/quality without training on diagnostic labels during measurement. If a disjoint training-labeled diagnostic cohort cannot be constructed without contaminating training data/protocol, use a segregated validation diagnostic cohort but report the overlap and limitation explicitly, and **NEVER use its values for training, weight selection, early stopping or checkpoint selection**. These are diagnostic proxies for unknown unlabeled-target correctness, not actual errors on unlabeled training minibatches.
- At matched measured optimizer states assess (i) diagnostic pseudo-label error, (ii) supervised-reference `Delta R` and (iii) continuous upward-run lengths; test association or lagged association at consistent temporal sampling. Optionally score individual example quality and concentration, but **avoid circularity** (do not score pseudo quality on exact same validation images used to compute R without flagging tautology).
- Preserve training/probe RNG/model/BN/optimizer states before/after diagnostic forwards; use eval clones for reference/proxy where appropriate; acknowledge evaluation-mode vs train-mode pseudo-label difference. Compare replay to existing pilot/focused observed anchor events, and explicitly disclose any numerical non-reproduction (one earlier RSNA replay diverged despite matching input hashes). Keep diagnostics in a **new** artifact directory.
- This proxy is not a causal good-vs-bad-pseudo-label intervention and cannot prove that real unlabeled batch pseudo-label error causes excursion. No test set usage for mechanism diagnostics, no training on validation labels, and no feedback to schedule/optimizer.
- If replays are already running / resources unavailable, do **not** wait on GPU to deliver completed Phase 1; report Phase 2 as pending/unsupported by existing states rather than guessing.

## Deliverables

1. **Fast read-only A+B first:** one or two clear PNGs and machine-readable tables plus concise numerical findings about rebound and H2, with exact path/source/provenance.
2. **H1 proxy second if economical:** short trace/correlation, matched time positions and controls, clear actual-vs-proxy limitation. If unavailable explain minimal extra measurements and do not invent pseudo-label correctness.
3. Short final verdict, per hypothesis: **supported / mixed / not supported / not identifiable**, confidence and main confounders. Distinguish local correction, sustained reduction, transient excursions and lower late-stage *level*.
4. Exact actual run count, elapsed resource cost and verified status; original attempts/files unmodified. Do not block first deliverables on optional GPU work.

**Most important: be fast and scientifically conservative.**
