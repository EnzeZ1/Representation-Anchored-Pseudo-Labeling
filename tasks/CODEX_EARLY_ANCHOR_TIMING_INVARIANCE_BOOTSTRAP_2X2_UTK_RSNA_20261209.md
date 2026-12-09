# Codex execution task — Paper 1: early anchoring × invariance 2×2 with bootstrap diagnostics (UTKFace + RSNA)

## Researcher authorization (2026-12-09)

Execute a focused **Paper 1 mechanism study**, **not Paper 2/adaptive allocation**. The two scientific hypotheses are:
1. **Early supervision / bootstrapping:** front-loaded supervised correction may improve initial predictions, reducing errors in the pseudo-label targets used to train subsequent model states.
2. **Early consistency / invariance:** weak-to-strong consistency may provide useful augmentation invariance even when initial pseudo-labels are noisy; concentrating supervision very early might trade off with this benefit.

Do **both datasets from the start** (UTKFace and RSNA). Use a **2×2 design**: (FRONT+EVEN vs BACK+EVEN in the first 3 epochs) × (weak-to-strong vs weak-to-weak consistency in the first 3 epochs). After epoch 3, all 4 arms return to the identical native sparse EVEN schedule with native weak-to-strong consistency for epochs 4–30. This isolates whether early training changes the later bootstrapped trajectory.

**This is an experiment request.** Run on authorized research servers after preflight; do not merely write a plan or simulate metrics. No impact on already running trainers/other users; use safe scheduling and logs. The manuscript and existing experiment results must remain unchanged.

## Exact matrix — up to 24 new 30-epoch jobs

- **Datasets:** UTKFace 5% labels and RSNA Bone Age 5% labels.
- **Model/objective:** frozen native **Plain SSR**, ResNet-50; do NOT switch to SimRegMatch, UCVME or DINO. Native detached pseudo-label and weak/strong view construction except for the controlled early weak-to-weak treatment.
- **Seeds:** 0, 1, 2, paired dataset split/model initialization/ordered training streams within each seed. Native validation-selected checkpoint and exactly-once guarded test; 30 epochs.
- **Four arms per dataset/seed:**
  - `front_even__w2s`: first 3 epochs FRONT+EVEN, native weak-to-strong `L_u` throughout;
  - `back_even__w2s`: first 3 epochs BACK+EVEN, native weak-to-strong `L_u` throughout;
  - `front_even__w2w`: first 3 epochs FRONT+EVEN, weak-to-weak `L_u` in epochs 1–3 only, then native weak-to-strong;
  - `back_even__w2w`: first 3 epochs BACK+EVEN, weak-to-weak `L_u` in epochs 1–3 only, then native weak-to-strong.
- **Total: 2 × 3 × 4 = 24 new scientific keys maximum.** No extra schedule sweeps, warm-up epochs, α sweeps, extra seeds, or methods without new approval. Reuse a key only if the entire 2×2 protocol, diagnostics, probe and as-run source match; old periodic FRONT/BACK and EVEN curves do NOT substitute for these early-only hybrids.
- Original **sparse EVEN** can be used as an external reference only if its scientific protocol is compatible. Do not silently launch 6 additional EVEN reference jobs; report any incompatibility, and make the four-arm 2×2 the primary comparison.

## Preserve the actual EVEN budget (not extra supervision)

Verify from the frozen as-run manifest for each dataset before dispatch:
- RSNA nominal `U=1348` optimizer steps/epoch, `K=71` sparse unit-strength supervised-containing updates/epoch, `lambda_u=1`; choose cluster `C=15`, uniform core `K-C=56`.
- UTKFace nominal `U=563`, `K=29`, `lambda_u=1`; choose cluster `C=6`, uniform core `K-C=23`.
- If actual native U or K differ, **do not silently continue**; report discrepancy and adapt only by retaining the verified native budget with equivalent ~20% cluster if scientifically justified.
- In **each epoch**, including treatment epochs, exactly K supervised anchors, each with coefficient 1, each using exactly one labeled batch at anchor ordinal. No additional supervised batches, loss coefficient mass, optimizer steps or labeled forward count relative to sparse EVEN. Total training supervised coefficient budget is 30 K; overall unlabeled optimizer steps 30 U. No extra training step for a clustered anchor.

**Deterministic hybrid schedule specification (zero-indexed per-epoch steps):**
1. Construct `CORE = [floor(U * (j + 0.5) / (K-C)) for j in 0..K-C-1]` and verify unique, increasing, within bounds.
2. Set `FRONT_CLUSTER` equal to the **first C integers in [0,U-1] not in CORE**; `FRONT_EVEN = sorted(CORE ∪ FRONT_CLUSTER)`. This explicitly avoids collisions and makes an early consecutive cluster plus a spread-out core.
3. Construct `BACK_EVEN = sorted(U-1-t for t in FRONT_EVEN)`. This is an **exact temporal mirror** of FRONT_EVEN; validate it contains K unique positions and has identical *internal* inter-anchor-gap multiset and equal periodic squared-gap sum under a cyclic epoch convention. This controls gap lengths better than separately rounded quantiles, but finite-training boundary effects remain. Since CORE is centered-even, the reflected core should match its original set; record any numeric exception.
4. In **epochs 1,2,3**, use FRONT_EVEN or BACK_EVEN according to arm. In **epochs 4–30**, use standard sparse `EVEN_K = [floor(U * (j + 0.5)/K) for j in 0..K-1]` for ALL four arms. Record per-epoch schedule positions/hash.
5. Same labeled batch sequence **by anchor ordinal**, not optimizer step, for each seed/epoch across both timing arms. Match full unlabeled batch order and augmentation RNG streams; validate with per-epoch hashes. Use isolated RNG generators for changes in `weak_to_weak` routing. Where genuine stochastic view routing cannot be bitwise paired, report the difference and preserve the treatment as the only intentional change to `L_u`.

**Important distinction:** treatment changes *within-epoch* early versus late anchoring during the **first three training epochs only**. This probes the lasting effect of early-training phase differences; do not call it a global EARLY-heavy versus LATE-heavy budget comparison. Also, difference between FRONT_EVEN and BACK_EVEN cannot be attributed solely to initial state; model states, optimizer trajectory, and stochastic gradients may differ.

## Weak-to-weak versus weak-to-strong (the invariance factor)

- Keep the original `L_u` weighting, reduction, detached target, model, optimizer, LR scheduler and all other objective terms.
- For epochs 1–3, `w2s` uses the native teacher weak-view pseudo-label and student strong view, `L_u = MSE(f_theta(strong(x)), stopgrad(f_theta(weak(x))))`.
- `w2w` uses a **second independently augmented weak view** on the student side, with detached target from the first weak view: `L_u = MSE(f_theta(weak2(x)), stopgrad(f_theta(weak1(x))))`. Both weak views need independent augmentation samples, not the same tensor; preserve native BN/train-mode semantics and log implementation. This is *weaker consistency augmentation*, not “zero invariance”.
- All arms are native `w2s` from epoch 4 onward.
- When possible, pre-generate or hash *matched underlying image identities* and *independently defined augmentation streams* for fair comparison. Do not unintentionally alter supervised augmentation or unlabeled sample exposure. Treat changed weak/strong augmentation as intended experimental factor; don't claim unchanged pseudo-label objective in this contrast.

## Mechanism diagnostics — no training/test leakage

**Primary outcomes:** validation-selected final **test MAE and R²** from 30-epoch models, seed-level paired differences with descriptive mean ± **sample SD (ddof=1)**, and exact n=3 95% **paired t confidence intervals** with strong small-sample caution. Checkpoint chosen by full validation MAE only; report best validation epoch and full per-epoch validation history.

**Secondary, read-only diagnostics to support or falsify the bootstrapping interpretation:**
1. **Fixed validation probe supervised reference MSE:** reuse existing seed-specific **32-image fixed validation probes** when compatible. Measure after updates on a **coarse whole-trajectory grid**, e.g. every 40 optimizer steps, throughout epochs 1–30; additionally use the standard focused every-2-step windows at epochs 1, 2, 3, 5, 10, 20, 30 in first and last 200 positions. Save actual global step, epoch, local step, schedule/anchor flag, pre/post identifiers. Do NOT connect unobserved intervals as if measured. Report probe normalized-target MSE separately from validation/test MAE.
2. **Pseudo-label target error on a fixed diagnostic cohort:** select unlabeled-training IDs via label-blind fixed sampling; use held-out ground-truth annotations **ONLY for isolated offline diagnostic measurement** if accessible under the research protocol. Log weak-view pseudo-label MAE/RMSE and calibration over epochs 0 (before training), 1, 2, 3, 5, 10, 20, 30. No diagnostic labels may enter train loss, checkpoint selection, schedule selection or automatic hyperparameter optimization. If labels of nominally unlabeled examples cannot be accessed safely/legitimately, use held-out validation-probe examples for a separate proxy diagnostic, and label it clearly. Never present validation proxy as test pseudo-label accuracy.
3. **Consistency / invariance signal:** on fixed augmentation seeds per diagnostic sample, record weak–strong prediction MSE, weak–weak prediction MSE and where feasible backbone representation distance (normalized feature space). Include an output/feature variance statistic to flag trivial constant prediction collapse. No claim that low consistency loss equals good labels.
4. **Gradient-alignment and bootstrap bias diagnostic** at a sparse set of checkpoints (e.g. epoch 0,1,3,5,10,30): using a fixed diagnostic batch and frozen model copies, estimate `cos(g_s,g_u)`, norms, and optional `||g_u(pseudo)-g_u(oracle)||` via ground-truth replacement **for measurement only**. For strict comparability of pseudo-target quality, where feasible use a **shared frozen student model** and swap in saved pseudo-label targets from each arm for the same diagnostic inputs; isolate target quality from student-state changes. Only use truly available labels; never consume these diagnostic gradients in any optimizer step or leak them into training.
5. Save actual labeled-anchor pre/post `ΔR` at measured locations and unlabeled-only post-update changes; compare actual changes rather than infer supervised causality from a waveform alone. Include both positive/negative excursions and differing early/late trends.

**Guardrails:** Run all diagnostics on isolated `eval`/frozen copies or with guaranteed restoration of PyTorch BN buffers, train/eval mode, optimizer, scheduler, Python/NumPy/PyTorch CPU/CUDA RNG and loader generator states; verify a small instrumented/no-diagnostics smoke produces compatible scientific training settings. Diagnostic backprop must be `autograd.grad` on a temporary model / no optimizer update; never modify training `.grad` buffers or checkpoint selection. Verify no test inferencing until exactly-once final chosen-checkpoint evaluation.

**Feasibility:** Coarse+high-res+gradient diagnostics may be expensive on 2080 Ti. Profile memory/time on a small pilot without changing scientific parameters, cap microbatch size for diagnostics, and *prefer the scientifically valid 24-run experiment plus primary diagnostics over a GPU OOM*. If optional gradient/feature diagnostics are infeasible, record precisely which were omitted, don't fabricate them. Do not alter the 2×2 factor design to obtain faster results.

## Analysis deliverables

- Per-condition manifest `dataset, seed, arm, U, K, C, epoch_schedule_hash, seed/split/init hashes, label/unlabeled stream IDs and hashes, native `L_u` route per epoch, diagnostics/probe hash, time/host/GPU, source commit`.
- Table for each dataset, 4 arms × 3 seeds, final test MAE/R² and validation-selected checkpoint; summaries, paired contrasts:
  - FRONT+EVEN minus BACK+EVEN **within each invariance setting**;
  - weak-to-strong minus weak-to-weak **within each timing setting**;
  - difference-in-differences for interaction (`(F_w2s-B_w2s)-(F_w2w-B_w2w)` per seed).
  - Also compare to archived sparse EVEN w2s as a separately labeled baseline only if compatible.
- Outcome figures: complete 30-epoch reference MSE trajectories (observed points only), zoomed early first/last-window high-res traces, pseudo-label error over epochs, consistency/invariance signal over epochs, and gradient-alignment diagnostic if feasible. Save **vector PDFs + >=300dpi PNG**, matching source CSV/NPZ and a reproducible plot script. Use shared scales for comparisons; no smoothing, fake curves, invented error bands or hidden dropped seeds.
- A concise **hypothesis-evidence table**: does FRONT+EVEN improve early pseudo-label accuracy? does w2s improve generalization beyond early pseudo-label quality? does any early advantage persist after all arms switch to the same EVEN+w2s at epoch 4? Note any instability/negative result frankly.
- Do not assert RL's deadly triad or literal behavior cloning applies; treat RL bootstrapping as an analogy only. The SSR mechanism is teacher/student self-generated targets with detach; do not claim that early noise is beneficial without controls.

## Execution, status, and priorities

1. Perform **fresh, live, read-only preflight** of datasets, source/probe parity, archived 42/42 high-priority campaigns, available GPUs, active queue/lock ownership; that audit report is historical and must not be taken as live scheduler status. Never kill active trainers or remove live locks. Preserve ongoing legacy campaign.
2. Build a durable **24-key run registry** with deduplication, per-key state, log and output paths. Stage both datasets together; schedule onto legitimate available/authorized GPUs respecting per-job VRAM. The researcher explicitly requests to **run the experiments** rather than only plan them. Begin launching safely once preflight passes. If blocked by occupied GPUs, create a runnable pending queue and report exact blocker and which keys were not launched.
3. Validate epoch counts, finite metrics, full schedule match, no unexpected extra supervision or unlabeled steps, no unapproved test probes, and stable dataset/stream hash evidence. On power interruption, do not call stale status `RUNNING`; preserve partial traces and resume only from a scientifically complete optimizer/scheduler/RNG checkpoint, otherwise restart a clean *new attempt* without cherry-picking.
4. Return a concise English status including **actual launched PIDs/GPUs**, number COMPLETE_VALID/RUNNING/QUEUED/BLOCKED, direct source/artifact paths and a plan for finishing queued keys without unauthorized intervention. A GitHub task file is not itself an installed live queue. Separate per-key scientific completion from registry finalization.
5. Keep all reports, plots, GitHub files, descriptions and commits **in English**. No change to the Paper 1 manuscript, theorem, native historical experiments, recorded metrics or figure references without separate researcher request.
