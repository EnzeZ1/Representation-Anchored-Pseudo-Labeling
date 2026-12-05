# Codex forensic audit — Why do original pilot and high-resolution replays disagree? (2026-12-05)

## Research question and authorization

The researcher asks for a **clear, evidence-backed explanation** of why the original Plain gap-shape pilot and the later instrumented high-resolution training runs produce different final test MAEs, including rank reversals **for the same dataset/backbone/schedule/seed**. This is a reproducibility and causal-provenance audit, not a request to tune methods or obtain favorable results. Give a firm conclusion only to the extent supported by verified data; separate **observed differences**, **ruled-out hypotheses**, and **unresolved hypotheses**. The generic statement "CUDA nondeterminism" alone is NOT an adequate explanation.

Repository: `EnzeZ1/Representation-Anchored-Pseudo-Labeling`, branch `experiments/supervision-gap-shapes-pilot-20261202`. Review the frozen *as-run* sources on hosts rather than treating the deduplicated `essential_code/shared` archive as a single executable source.

**Safety / scope:** Do not stop, pause, reschedule, or modify any current jobs, queue locks, GPU reservations, training sources, checkpoints, metrics, or existing reports. Do not launch full new 30-epoch experiments. Start with read-only inspection. Only if actual cause remains unresolved and a GPU is demonstrably available **without affecting authorized live work**, you may run a **small, isolated 1-epoch or shorter controlled diagnostic** with explicit memory budget and new output directory; do not consume a reserved GPU or reassign queue resources. If no suitable GPU exists, provide a precise next-step experiment rather than running it. Prefer CPU-based static and numerical comparisons first. Keep all GitHub/report text in **English**; return a succinct English executive summary plus findings ready for the researcher to discuss in Chinese.

## Known concrete discrepancy to reproduce/verify

RSNA Bone Age 5%, ResNet-50, same scientific key, seed 0:
| Schedule | Original pilot test MAE (months) | High-res test MAE (months) | Difference (high-res - pilot) |
|---|---:|---:|---:|
| EVEN | 13.261644 | 14.090289 | +0.828645 |
| JITTER16 | 13.812375 | 14.544553 | +0.732178 |
| POWER_FRONT | 14.113990 | 12.771491 | -1.342499 |

The ranking changes between EVEN and POWER_FRONT. Across the *instrumented* RSNA R50 runs for seeds0–2, mean MAE for EVEN = 14.219212, POWER_FRONT = 13.321786; the **original pilot three-seed results** differ and should remain authoritative for its own performance table. **No silent mixing or cherry-picking**.

Source locations from live audit (verify exact artifacts and hashes):
- Original pilot owner-authoritative runs across `gpu01`, `gpu02`, `gpu04`, under `/nobackup/enzez/gap_shape_drift_pilot_20261202/attempts/rsna__resnet50__<schedule>__seed_<seed>/attempt_1/run`.
- High-res seed0 on `gpu04` under `/nobackup/enzez/gap_shape_part_a_focused_20261202/` and `/nobackup/enzez/gap_shape_focused_extension_20261202/`. For example `.../attempts/rsna__resnet50__even__seed_0/attempt_1/run`, `.../jitter16.../run`, `.../power_front.../run` according to actual registry.
- High-res seed1: `gpu04:/nobackup/enzez/gap_shape_focused_seed1_20261203/`; seed2: `gpu04:/nobackup/enzez/gap_shape_focused_seed2_20261203/`.
- Every focused run may include `waveform.csv`, `history.csv`, `metrics.json`, `config.json`, `reference_probe.json`, `predictions`, `validation.json`. Original pilot has its own manifests and history. See the 2026-12-05 audit report, and inspect actual frozen artifacts.
- The earlier replay of an apparent RSNA JITTER16 seed2 epoch1 extreme peak also failed exact matching (historical R ~50.179 at step117, replay R ~26.301), which may indicate the general reproducibility issue.

## Required forensic workflow — report evidence at each phase

### A. Verify comparability, not just same human-readable seed

1. Build a **15-row paired table** for RSNA R50 five schedules × seeds0/1/2: original pilot vs instrumented run, final test MAE/R2, best validation epoch, signed difference, actual host/GPU model, provenance paths, source/config hashes. Include UTK R50 seed0 five schedules as a secondary cross-check. Recompute numbers only from saved authoritative metrics; no new test invocation.
2. Check train/validation/test split identities; labeled subset IDs, their order; unlabeled ID order and batch size/drop_last; augmentation code/transforms and weak/strong view routing; target normalization; initial weights and regression head initialization; optimizer type, LR/scheduler, weight decay, dropout, gradient clipping; per-epoch updates and anchor positions; pseudo-label generation; model train/eval and BN behavior; exact selected checkpoint criterion. Compare **manifest hashes**, not merely seed integers. Distinguish matching split identities from matching stepwise batch/augmentation streams.
3. Compare specific source-file bytes/checksums and line-level diffs of pilot vs high-res frozen trainer, logging wrapper, data module, model, schedule function, RNG setup, checkpoint selection. Explicitly classify every change as (a) instrumentation-only, (b) change to numerical forward/backward or optimizer updates, (c) potentially RNG/BN/loader-altering, or (d) unrelated.
4. Check exact framework/PyTorch/CUDA/cuDNN versions, GPU models (original runs distributed gpu01/gpu02/gpu04 vs high-res gpu04), CUBLAS_WORKSPACE_CONFIG, torch deterministic settings, cudnn.benchmark/deterministic, TF32, autocast/mixed precision, workers, persistent_workers, data generators, Python process state, and distinct launcher environment variables. State what cannot be retrospectively recovered.

### B. Test whether monitoring changes training

1. Audit reference-probe calls and save guards, including `model.eval()` / restored train mode, `torch.no_grad()`, CUDA/CPU/Python/NumPy RNG save/restore, DataLoader worker generators, BN running_mean/running_var and num_batches_tracked, optimizer/scheduler states, and any hidden CUDA kernel / async effects. Read-only probe code should not change model or training data stream. **Proof via code inspection does not automatically mean empirical non-interference.**
2. If archived **same-state** model/optimizer/RNG snapshots exist, calculate whether a no-probe control and a probe-enabled path produce exactly identical next-step sampled batch IDs, weak/strong tensors, pseudo-targets, loss, gradients, BN buffers, optimizer state, and parameters. Do not conflate different initializations or archived trajectories.
3. If no adequate checkpoint/trace exists, and a truly unreserved, safe GPU is available, run a **minimal paired short replay** from the exact same saved initial state/environment with instrumentation on vs off. Capture the **first divergence** step, field and magnitude; if both diverge without a probe due to nondeterminism, repeat no-probe same-state twice as a determinism control. Do NOT launch full 30-epoch replications. Strictly isolate output directories and make no modifications to existing experiments.
4. Separate evidence for monitoring's direct side effects from divergence caused by different GPU kernels/hardware, asynchronous numerical drift, or different RNG/data streams. Do not claim any root cause without a discriminatory observation. In particular, mere different final MAEs do not prove instrumentation interference.

### C. Quantify the observed run-to-run mismatch

- Compare earliest logged training losses, LR, validation MAE/selected epoch across original vs focused. Identify **earliest observable disagreement** and whether it first occurs before any high-res probe. If saved per-step values are not comparable, say so.
- Report differences in final metrics per seed and schedule; check for consistent bias or random sign, plus whether high-res rankings reflect independent samples rather than systematic protocol drift. n=3 is insufficient for strong preference claims.
- If all configs match but on different GPU models and no first-divergence evidence exists, classify underlying cause as **unresolved numerical reproducibility**, not "proven CUDA nondeterminism".
- Confirm whether all 20 focused runs' source and probe hashes are consistent within each comparable set, and whether pilot and focused underwent identical checkpoint selection/test guards.

### D. Scientific implications and remedy (no retroactive reinterpretation)

Provide an explicit decision:
1. Can the **original 60-run pilot** remain the main performance evidence? On what grounds?
2. Are **high-resolution trajectories** valid observational results for **their own instrumented runs**, even if not exact reconstructions of the original pilot? Under what caveats?
3. What causal language about supervised anchors is supported? Supervised-containing joint updates vs isolated supervised-gradient effects; reference probe is seed-specific validation normalized MSE, not test MAE.
4. What minimal change (instrumentation guard fix, reproducibility settings, seeded data streams, consistent hardware, or dedicated focused re-run) would establish trust? Mark **necessary**, **recommended**, and **optional** separately.
5. Do we need to withdraw/qualify the proposed RSNA high-res three-seed curves, power-front-vs-even rankings, or specific earlier conclusion?

## Deliverable format

- **Executive conclusion** in 5–8 factual English sentences stating whether the root cause is *identified*, *partially identified*, or *unknown*.
- **Tables**: per-seed paired metrics, exact diff in protocol/source/hardware/RNG/logging; pass/fail/unknown for each plausible cause.
- **First-divergence evidence** (file, line/step and measured values) if available; otherwise what exact evidence is missing.
- **Recommendation for Paper 1**: phrasing that prevents conflating pilot performance and separate instrumented trajectories.
- Timestamp (America/Chicago), host(s) queried, exact report path, and whether a short diagnostic was actually launched.
- Be concise but decisive; do not write generic caveat-only prose.
