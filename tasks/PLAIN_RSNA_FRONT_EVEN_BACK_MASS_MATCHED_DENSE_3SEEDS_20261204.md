> **SUPERSEDED / DO NOT EXECUTE AS A STANDARD MAE-ONLY CAMPAIGN — 2026-12-04 researcher clarification.** The user wants **high-resolution fixed-probe waveform instrumentation for FRONT / BACK / coefficient-mass-matched DENSE**, alongside existing EVEN, on RSNA/R50 seeds 0–2 — **not a repeat of historical FRONT/EVEN/BACK/DENSE final-MAE experiments**. See [PLAIN_RSNA_FRONT_BACK_DENSE_HIGH_RES_WAVEFORMS_SEEDS012_20261204.md](./PLAIN_RSNA_FRONT_BACK_DENSE_HIGH_RES_WAVEFORMS_SEEDS012_20261204.md). Reuse existing EVEN high-res runs and avoid duplicate starts. If any trainers based on this superseded task are already running, report status; do not kill active work without researcher approval.

# Codex task — Plain SSR / RSNA 5% / R50: FRONT vs EVEN vs BACK vs mass-matched DENSE

**Researcher clarification, 2026-12-04:** Run **Plain / Uniform weak-to-strong pseudo-label consistency** (not SimRegMatch). Earlier SimRegMatch tasks were based on a misunderstanding and have been marked **CANCELLED / DO NOT EXECUTE**. First check whether any SimRegMatch jobs were inadvertently started; **report, do not automatically kill running processes**. Do not initiate any new SimRegMatch work.

## Core scientific question

Within exactly the same **Plain SSR** unlabeled objective and main-update protocol, compare:
- **Sparse supervised placements:** FRONT / EVEN / BACK, with `K=M=71` supervised-containing optimizer steps per epoch, coefficient `omega=1` at anchors.
- **DENSE, nominal coefficient-mass-matched:** direct supervised regression used at **every** main optimizer step, `omega=M/U=71/1348≈0.052670623` per step.
- Every condition has **`B=sum_t omega_t=71` per epoch**, `lambda_u=1`, and 30 epochs.

This tests *where supervised updates are placed* and *sparse-strong vs frequent-weak* at a fixed nominal coefficient mass. It does NOT match total labeled exposures or necessarily effective supervised gradient magnitude across sparse vs dense.

### Intended matrix
- Dataset: **RSNA Bone Age 5%**, original frozen split/normalization and benchmark manifest.
- Backbone: **ResNet-50** only.
- Paired seeds: **0,1,2**.
- Conditions: **front, even, back, dense_mass_matched**.
- Intended total: **4×3=12 unique scientific keys**, but **do not rerun any previously completed, fully protocol-compatible keys**. If completed comparators are genuinely identical in run recipe and manifest, reuse verified results and save compute. Do not opportunistically pool records from different historical campaigns/protocols and call them paired.
- No DINO, extra seeds, α sweep, JITTER/POWER, SimRegMatch, UCVME, or high-resolution diagnostic training.

### Exact loss
At main optimizer step `t=0,...,U-1`, with `U=1348` expected and `M=71` expected (verify on source/manifest):
```
L_t = L_u(weak, strong; model) + omega_t * L_s(labeled minibatch)
L_u = MSE( model(strong), stopgrad(model(weak)) )   # follow as-run Plain recipe exactly
```

| Condition | Explicit supervised positions | coefficient | sum_t coefficient |
|---|---|---|---|
| FRONT | t = 0,...,M-1 | 1 | M |
| EVEN | t_j = floor((j+1/2)*U/M), j=0..M-1 | 1 | M |
| BACK | t = U-M,...,U-1 | 1 | M |
| DENSE | every t=0,...,U-1 | M/U | M |

**BACK must be pure last-M clustered placement**, not the alternate old `back_loaded=[0]+last M-1`. Audit and explicitly match the intended FRONT/EVEN/BACK definition of previous RSNA matched-budget Plain placement study; if it differs, report before running.

If the as-run manifest/loader differs from nominal U/M, do not silently assume 1348/71; report and derive the verified correct alpha and per-step budget before launch.

## Crucial matching controls
- Plain `L_u` pseudo-target computation (including augmentation and detach), model, optimizer, scheduler, BN mode, data transforms, split, normalization, main batch size, and exactly **U unlabeled/main optimizer steps per epoch** identical.
- In all three sparse schedules: exactly `M` direct labeled minibatches per epoch, **one labeled pass**, aligned by anchor ordinal `j` across FRONT/EVEN/BACK, with deterministic same-seed labeled/unlabeled data order, transforms and RNG independence. One joint update at anchor (`L_u+L_s`), not an extra supervised optimizer step.
- In dense: direct labeled loss at every step with coefficient `M/U`; explicit documented **labeled recycling/repeat sampling** across `U` main steps. Reuse the same ordered labeled stream where possible; count exposures precisely and report differences. The total labeled exposure **will be greater in dense**, so `sum omega=B` is coefficient-only matching. Data loader and BN/extra forward effects must be recorded.
- Do not reintroduce historical per-step supervised gradients into non-anchor Plain runs. No SimRegMatch calibration labels, no extra uncertainty network. No change to relative pseudo-label strength `lambda_u=1`.
- Match paired initialization and main/unlabeled input streams within each seed across all 4 conditions; audit transforms/sample-ID hashes; record that dense inherently changes labeled forward count and BN effects.

## Important reuse audit
The researcher's repository already contains **historical RSNA Plain FRONT/EVEN/BACK** placement experiments (including six-seed summary) and **a separate mass-matched Plain DENSE** experiment. A separate 60-run JITTER/POWER campaign also contains EVEN rows, but its recorded protocol differs numerically from historical placement controls. Before running anything:
1. Inspect complete original source, configs, manifest/cohort hashes, optimizer, training objective, labeled exposure, actual placements, seed pairing and metrics, for each available candidate comparator.
2. Check whether the four arms can be **validly compared on identical protocol**. Use matched completed originals when scientifically identical; do **not** equate previous experimental conditions based on schedule name alone.
3. Prefer preflight report listing `reusable`, `incompatible`, `not found` per condition/seed with evidence. Only launch genuinely missing conditions and avoid double starts.
4. If implementing the four-condition comparison coherently would require a different protocol from historical Plain, save a fresh isolated common-protocol matrix; never overwrite originals, and clearly label this new campaign.

## Launch and quality gates
1. Read-only availability and source audit first, report existing active jobs (including any incorrectly launched SimRegMatch runs). If SimRegMatch tasks are merely queued and can be withdrawn without stopping running trainers, stop **dispatching** them; never kill already running jobs without researcher approval.
2. Smoke test real/synthetic small subset: anchor positions, `omega`, `sum omega=M`, U/M, same `L_u` from all conditions on same state and same batch, `lambda_u`, single optimizer step, no extra labeled exposure for sparse and exactly U direct labeled loss evaluations for dense.
3. If compatible, run the missing condition-keys (maximum 12) only on currently available, authorized GPUs without interrupting ongoing user/other user processes. Preserve run metadata and seeds for reproducibility.
4. Epochs=30, validation-selected best checkpoint, guarded **exactly-once** final test, no test-driven schedule or hyperparameter selection. Report test MAE (months), R², selected epoch, seed-level results, **mean±sample SD n=3**, paired differences against EVEN, labeled exposures and compute costs.
5. Keep original 60-run, prior placement, Plain DENSE tuning, UCVME and SimRegMatch artifacts/sources untouched. New copies/experiments in isolated directories. Maintain exact source/manifest/command/PID/hashes. Do not assert completion when just launched.

## Outcomes / wording
- We are **not** showing that fixed `B` implies identical supervision budget in data-access/FLOPs; dense may recycle labels many times.
- We are **not** using theoretical gap penalty to guarantee a DENSE MAE advantage.
- If dense performs better/worse, report plainly; do not select seeds or tune α based on test data.
- This **is Plain SSR only**; no native calibration-label dependence in this objective.

## Deliverables
- A compact status report on whether any SimRegMatch runs were launched accidentally (no automatic termination).
- First, protocol/reusability audit and actual runnable work plan.
- Then actual launch/complete status by `host GPU PID condition seed epoch result_dir`.
- Final 4-arm, seeds0–2 paired test MAE/R² table and exposure/compute comparison; provenance and validation checks.
