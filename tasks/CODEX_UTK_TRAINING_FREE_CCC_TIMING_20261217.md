# Codex task | Can unlabeled agreement tell us when to supervise?

**Execute this private offline diagnostic now when invoked in the research environment.** Use the saved [matched forks](CODEX_UTK_P1_BELLMAN_DIAGNOSTICS_20261217.md) from task commit `d8cbac65210c53f78f733c28f45f7e38e9abf057`. This is a small extension to the fixed-budget placement analysis. Keep the manuscript untouched. No model training, new GPU forks, test access, hyperparameter search, controller fitting, public results or changes to historical artifacts. A task commit by itself does not start the job.

## 1. Freeze the question before reading outcomes

When one labeled update can be placed at +2 or +4, does worsening weak/strong agreement during two preceding unlabeled updates indicate that using the label immediately is more valuable? The observations must exist **before** that decision. A hindsight winner chosen with endpoint CCC cannot answer this question.

For a window centered at t, restrict the decision to the two branches that have waited through updates t and t+1. Let C0 and C2 denote CCC across the fixed original 64-image training-U probe immediately before updates t and t+2. Let M_h(a) be full validation MAE in years measured **after** update t+h when the same L batch was consumed at t+a. Freeze the following rule, including ties, without inspecting labels or endpoint scores.

- X = C2 − C0. Select +2 if X ≤ 0, else +4. No epsilon, threshold tuning, teacher or auxiliary predictor.
- Y_h = M_h(4) − M_h(2). Positive favors stopping at +2. A negative X–Y association is hypothesized. Score the actual decision directly even if the correlation is weak.
- Primary horizon h=18. Keep the identical decision for h=37. Do not use the +0 branch to construct X, or any observation at +4 or later. +0 is an EVEN comparator. These windows test the last binary decision only. Never use X to decide retrospectively whether to stop at +0.
- Write the versioned plan, input identities, rules, cohorts and audit gates in the new private output directory first. The hypothesis follows exploratory aggregate results and this analysis remains exploratory.

## 2. Resolve the private inputs

Locate the completed `utk_p1_bellman_diagnostics_20261217` runtime and its private report on their owning hosts. Read the source index, analysis and fork code, primary attempt ledger, failed attempts, methods and artifact hashes. Find the full-precision shared-prefix CCC or raw probe moments and the matched validation outcomes. Verify seed, parent, epoch, ordinal, successful attempt, reconstructed state and probe identity. Match only the selected valid attempt per window. Preserve the excluded failed attempt. No silent averaging or mixing historical observations with reconstructed branches.

Build and save a reproducible adapter plus a private wide CSV with columns

```text
parent,seed,epoch,ordinal,c0_wait2,c0_wait4,c2_wait2,c2_wait4,m0_18,m2_18,m4_18,m0_37,m2_37,m4_37
```

Use canonical arm names, zero-based ordinal and one-based epoch. Each c column is the pre-action observation on the specified delayed branch, at the indicated time. Use full precision. If one common observation was recorded before forking, document the verified shared tree and reference it for both. If separate observations exist, compare them independently. The historical controller's old state on a different numerical path is inadmissible. The frozen predecision traces for hypothetical WAIT prefixes are a possible source if tied to the same reconstructed state. Confirm all endpoint arrays use the same validation examples and scaling. Leave the three h=37 fields empty outside random_slot. Export at round-trip precision.

If a field is absent, reconstruct from saved raw vectors or moments under the original CCC definition when possible. Never infer a per-window value from aggregate summaries, a decision output or a post-intervention probe. If a subset is genuinely unavailable, identify the unavailable keys and precise missing measurement. Report only verifiable subsets in a separately labeled partial run, retaining all integrity checks that apply. Do not launch new training or silently bridge missing states. Provide the minimal private data export or capture instructions needed to finish.

## 3. What the matched comparison must establish

**Primary** use early control parents EVEN and random_slot, epochs 1/3/5, ordinals 5/15/25, two original seeds, 36 windows total. Show the two seed estimates separately, then their equally weighted mean. **Persistence** use 18 early random_slot windows at both +18 and +37, paired on the exact same keys. Report all 42 long windows by stage. Secondary results include middle (10/15), late (25/30), each parent separately, and all 420 windows descriptively. Look for duplicated states in the shared exploration period. Repeated states, windows and actions are dependent. Do not treat them as independent replications.

For each stratum g = (parent, seed, epoch), keep the observed number of +2 and +4 decisions and shuffle them across the three ordinals. Let S be the indicator of choosing +2 and p_g its within-stratum mean. The exact mean MAE reduction relative to this permutation control is

```text
mean_i [(S_i − p_g(i)) Y_i]
```

This is the weighted mean of within-stratum population covariances. It follows from M(rule) = M(4) − S Y and E[M(shuffle)] = M(4) − p_g Y. It isolates the benefit of matching actions to windows beyond action frequency within each stratum. It cannot establish which feature drives that benefit. Report how many strata actually have both actions. A constant action gives zero matched gain. Independently check by enumerating all six permutations per stratum. Include a fixed-ordinal sensitivity check across seeds or epochs to see whether the rule merely reflects position. Do not claim that a positive correlation or a win over uniform establishes useful state dependence.

Compare with always +2, always +4, uniform {2,4}, the matched shuffle, EVEN +0 and uniform {0,2,4}. Report raw MAE, baseline minus rule in years, action frequencies, ties, mean Y by decision, errors on high-stakes choices, regret to the hindsight best of +2 and +4, Pearson and Spearman by seed and training stage, and within-stratum centered association. A best fixed choice on the same evaluation rows is an optimistic comparator. Report which windows drive any benefit and whether removing each early epoch changes the sign. If the second disjoint probe has **predecision** observations, apply the identical rule as a robustness check with no retuning.

## 4. Deliverables and decision

Save everything privately under a new `utk_training_free_ccc_timing_20261217` report root. Include the adapter, commands, code, input and output manifest, audit, decision rows, summaries, editable plotting code and PNG/PDF figures. Deliver one small English report and a short Chinese conclusion with raw seed effects. Lead with the result of the matched shuffle comparison.

1. Scatter X against Y at +18, split by seed, with zero lines and distinct parent markers. Show the primary early windows prominently and a separate stage breakdown of all available windows. Show points even when the slope is adverse.
2. Plot per-seed benefit against matched shuffle and fixed choices and paired retention at +18 and +37 using the same random_slot keys. No error bars treating windows as independent seeds.
3. Decide whether this rule merits prospective testing, remains unresolved or should be dropped. Require positive early matched-shuffle gain in each seed and inspect performance against both fixed actions before recommending it. A sign reversal at +37 precludes a claim of persistent improvement. Distinguish opportunity, observable selection and lasting benefit. If the rule fails, report that failure without flipping the sign or searching thresholds. No full-run claims, automatic new experiments or manuscript changes.

## 5. Reference scorer

Extract this Python block into the private workspace as `score.py`. Run `python score.py windows.csv new_output_directory` with NumPy, pandas, Matplotlib and SciPy. This scorer assumes the complete audited matrix. It produces the core statistics and early plots. Complete the provenance, sensitivity, independent checks and remaining figures above separately. Record any necessary adaptation. Synthetic checks only verify arithmetic and do not count as results.

```python
"""Offline matched-window analysis. See the task for the input contract."""
from itertools import product
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KEY = ["parent", "seed", "epoch", "ordinal"]
STRATA = KEY[:3]
CONTROLS = ["even", "random_slot"]
ARMS = CONTROLS + [f"{a}_{b}" for a, b in product(["p1", "q"], ["corr","ccc","mse","div"])]
EPOCHS = [1, 3, 5, 10, 15, 25, 30]
PRE = ["c0_wait2", "c0_wait4", "c2_wait2", "c2_wait4"]
M18 = ["m0_18", "m2_18", "m4_18"]
M37 = ["m0_37", "m2_37", "m4_37"]

def check(d):
    expected = set(product(ARMS, [0,1], EPOCHS, [5,15,25]))
    keys = set(d[KEY].itertuples(index=False, name=None))
    if keys != expected or len(d) != len(expected):
        raise ValueError("Expected exactly one selected valid row per planned key")
    r = d.parent.eq("random_slot")
    for sub, cols in [(d, PRE + M18), (d.loc[r], M37)]:
        if not np.isfinite(sub[cols].to_numpy(dtype=float)).all():
            raise ValueError("Nonfinite or missing required measurements")
    if d.loc[~r, M37].notna().any().any():
        raise ValueError("Unexpected long-horizon observations")
    if (d[PRE].abs() > 1 + 1e-12).any().any() or (d[M18 + M37] < 0).any().any():
        raise ValueError("Invalid CCC or MAE")
    for k in [0, 2]:
        if not d[f"c{k}_wait2"].eq(d[f"c{k}_wait4"]).all():
            raise ValueError(f"Shared-prefix mismatch at offset {k}")

def score(d, horizon):
    a = d.copy()
    a["horizon"] = horizon
    a["stage"] = np.select([a.epoch <= 5, a.epoch <= 15], ["early", "middle"], default="late")
    a["x"] = a.c2_wait4 - a.c0_wait4
    a["stop"] = (a.x <= 0).astype(int)
    m0, m2, m4 = (a[f"m{i}_{horizon}"] for i in [0,2,4])
    a["y"] = m4 - m2
    a["chosen"] = np.where(a.stop.eq(1), m2, m4)
    p = a.groupby(STRATA).stop.transform("mean")
    a["p_stop"] = p
    a["mixed_stratum"] = (p > 0) & (p < 1)
    a["gain_shuffled"] = (a.stop - p) * a.y
    a["gain_even"] = m0 - a.chosen
    a["gain_fixed2"] = m2 - a.chosen
    a["gain_fixed4"] = m4 - a.chosen
    a["gain_uniform24"] = (m2 + m4)/2 - a.chosen
    a["gain_uniform024"] = (m0 + m2 + m4)/3 - a.chosen
    a["regret24"] = a.chosen - np.minimum(m2, m4)
    a["room24"] = a.y.abs()/2
    a["tie"] = a.y.eq(0)
    a["correct"] = np.where(a.tie, np.nan, (a.stop.eq(1) == (a.y > 0)).astype(float))
    if not np.allclose(a.gain_shuffled, p*m2+(1-p)*m4-a.chosen, atol=1e-12, rtol=1e-10):
        raise ValueError("Matched shuffle identity failed")
    return a

def corr(x, y):
    if x.nunique() < 2 or y.nunique() < 2:
        return np.nan
    return x.corr(y)

def stats(a):
    g = a.groupby(STRATA)
    centered = a[["x","y"]] - g[["x","y"]].transform("mean")
    b = a.loc[a.stop.eq(1), "y"]
    w = a.loc[a.stop.eq(0), "y"]
    means = a[[k for k in a if k.startswith("gain_")] + ["chosen","regret24","room24","correct"]].mean()
    return dict(n=len(a), n_strata=g.ngroups, mixed=int(g.mixed_stratum.first().sum()),
                stop_n=int(a.stop.sum()), ties_x=int(a.x.eq(0).sum()), ties_y=int(a.tie.sum()),
                pearson=corr(a.x,a.y), spearman=corr(a.x.rank(),a.y.rank()),
                within_pearson=corr(centered.x,centered.y),
                mean_y_stop=b.mean(),mean_y_wait=w.mean(),
                gain_best_fixed24=min(means.gain_fixed2, means.gain_fixed4), **means.to_dict())

def scatter(a, output):
    fig, axes = plt.subplots(1, 2, figsize=(8.8,3.7), sharex=True, sharey=True, layout="constrained")
    for seed, ax in enumerate(axes):
        s = a[a.seed.eq(seed)]
        ax.axhline(0, color="#788596", lw=.8)
        ax.axvline(0, color="#788596", lw=.8)
        for arm, marker, color in [("even","o","#087F88"),("random_slot","^","#B95519")]:
            z = s[s.parent.eq(arm)]
            if len(z):
                ax.scatter(z.x,z.y, color=color, marker=marker, s=41, alpha=.78,
                           edgecolors="white", linewidths=.45, label=arm)
        ax.set_title(f"Seed {seed}   ·   {len(s)} windows")
        ax.set_xlabel("CCC change before the decision")
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("MAE(+4) − MAE(+2)  [years]")
    for ext in ["pdf","png"]:
        fig.savefig(f"{output}.{ext}", dpi=200)
    plt.close(fig)

def main(source, out):
    d = pd.read_csv(source, float_precision="round_trip")
    check(d)
    first = score(d, 18)
    later = score(d[d.parent.eq("random_slot")], 37)
    cols = KEY + ["x","stop"]
    if not first[first.parent.eq("random_slot")][cols].equals(later[cols]):
        raise ValueError("Decision changed across horizons")
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    records = []
    for h, frame in [(18,first),(37,later)]:
        frame.to_csv(out/f"decisions_{h}.csv",index=False)
        ctrl = frame[frame.parent.isin(CONTROLS)]
        scatter(ctrl[ctrl.stage.eq("early")], out/f"early_{h}")
        groups = [("controls",ctrl)]
        if h == 18:
            groups += [("all_descriptive",frame)]
        groups.extend(frame.groupby("parent"))
        for cohort, rows in groups:
            for seed, s in rows.groupby("seed"):
                for stage, block in [("all",s), *s.groupby("stage")]:
                    records.append(dict(h=h, cohort=cohort, seed=seed, stage=stage, **stats(block)))
    pd.DataFrame(records).to_csv(out/"summary.csv", index=False)

if __name__ == "__main__":
    main(*sys.argv[1:])
```
