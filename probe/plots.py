"""Generate summary figures from Probe P7 CSV outputs.

Usage:
    python -m probe.plots --report_dir $WORK/probes/run1/report
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_p7_new_gen_dominance(report_dir: Path, plots_dir: Path):
    p = report_dir / "dominance_P7_gen.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty or "local_vs_bo_lead" not in df.columns:
        return
    dims = sorted(df["dim"].unique())
    fig, axes = plt.subplots(
        1, len(dims),
        figsize=(7.5 * len(dims), max(5, 0.38 * len(df["family"].unique()) + 1.5)),
        constrained_layout=True, squeeze=False,
    )
    for idx, dim in enumerate(dims):
        ax = axes[0, idx]
        sub = df[df["dim"] == dim].sort_values("local_vs_bo_lead").reset_index(drop=True)
        y = np.arange(len(sub))
        vals = sub["local_vs_bo_lead"].to_numpy(float)
        lo = sub["local_vs_bo_ci_lo"].to_numpy(float)
        hi = sub["local_vs_bo_ci_hi"].to_numpy(float)
        colors = ["#d95f02" if r == "LOCAL" else "#1b9e77" if r == "BO" else "#7570b3" for r in sub["sig_regime"]]
        ax.barh(y, vals, color=colors, alpha=0.85)
        ax.errorbar(vals, y, xerr=[np.maximum(vals - lo, 0), np.maximum(hi - vals, 0)], fmt="none", ecolor="black", elinewidth=0.9, capsize=2)
        ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r['family']} ({r['winner']})" for _, r in sub.iterrows()], fontsize=8.5)
        ax.set_xlabel("Best Local (BOBYQA/NM) Lead vs Best BO (GP_YJ/TURBO) (>0 = Local wins)")
        ax.set_title(f"P7_gen (d={int(dim)}): Local vs BO Regime Contrast")
        ax.grid(axis="x", alpha=0.25)
    fig.savefig(plots_dir / "p7_new_gen_dominance.png", dpi=140)
    plt.close(fig)


def plot_p7_rebalanced_vbs_stability(report_dir: Path, plots_dir: Path):
    p_rf = report_dir / "rf_selector_baseline_P7.csv"
    p_st = report_dir / "label_stability_P7.csv"
    if not p_rf.exists() and not p_st.exists():
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    if p_rf.exists():
        df_rf = pd.read_csv(p_rf)
        if not df_rf.empty:
            dims = sorted(df_rf["dim"].unique())
            k_pick = 4 if 4 in set(df_rf["K"]) else int(df_rf["K"].max())
            x = np.arange(len(dims))
            w = 0.2
            sbs_v, fam_v, rf_v, vbs_v = [], [], [], []
            for d_val in dims:
                sub = df_rf[(df_rf["dim"] == d_val) & (df_rf["K"] == k_pick) & (df_rf["model"] == "RF")]
                if sub.empty:
                    sub = df_rf[(df_rf["dim"] == d_val) & (df_rf["model"] == "RF")].sort_values("K").tail(1)
                r0 = sub.iloc[0]
                sbs_v.append(r0["global_SBS_mean_lr"])
                fam_v.append(r0["family_oracle_mean_lr"])
                rf_v.append(r0["selector_mean_lr"])
                vbs_v.append(r0["xseed_VBS_mean_lr"])
            axes[0].bar(x - 1.5 * w, sbs_v, w, label="Global-SBS", color="#999999")
            axes[0].bar(x - 0.5 * w, rf_v, w, label="RF (t=n_init)", color="#2b8cbe")
            axes[0].bar(x + 0.5 * w, fam_v, w, label="Family-Oracle", color="#e6ab02")
            axes[0].bar(x + 1.5 * w, vbs_v, w, label="Cross-Seed VBS", color="#1b9e77")
            axes[0].set_xticks(x)
            axes[0].set_xticklabels([f"d={int(d)}" for d in dims])
            axes[0].set_ylabel("Held-out eval-seed mean_lr (lower = better)")
            axes[0].set_title(f"P7_bal (K={k_pick}): Rebalanced Selector vs Oracles")
            axes[0].legend(fontsize=8)
            axes[0].grid(axis="y", alpha=0.25)
    if p_st.exists():
        df_st = pd.read_csv(p_st)
        if not df_st.empty:
            k_pick = 4 if 4 in set(df_st["K"]) else int(df_st["K"].max())
            max_tr = int(df_st["train_seeds"].max())
            sub = df_st[(df_st["K"] == k_pick) & (df_st["train_seeds"] == max_tr)]
            for d_val, g in sub.groupby("dim"):
                axes[1].plot(g["margin_delta"], g["split_half_agreement"], marker="o", label=f"d={int(d_val)} ({max_tr} train seeds)")
            axes[1].axhline(0.75, color="orange", linestyle="--", linewidth=0.9, label="75% target")
            axes[1].axhline(0.80, color="red", linestyle="--", linewidth=0.9, label="80% target")
            axes[1].set_xlabel("Margin filter delta (runner_up - winner)")
            axes[1].set_ylabel("Split-half seed agreement")
            axes[1].set_ylim(0.0, 1.05)
            axes[1].set_title(f"P7_bal (K={k_pick}): Rebalanced BEST Label Stability")
            axes[1].legend(fontsize=8)
            axes[1].grid(alpha=0.25)
    fig.savefig(plots_dir / "p7_rebalanced_vbs_stability.png", dpi=140)
    plt.close(fig)


def plot_p7_ela_coverage(report_dir: Path, plots_dir: Path):
    p = report_dir / "ela_coverage_P7.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    dims = sorted(df["dim"].unique())
    fig, axes = plt.subplots(
        1, len(dims),
        figsize=(7.0 * len(dims), max(5, 0.28 * len(df["bbob_family"].unique()) + 1.5)),
        constrained_layout=True, squeeze=False,
    )
    for idx, dim in enumerate(dims):
        ax = axes[0, idx]
        sub = df[df["dim"] == dim].sort_values("coverage_ratio").reset_index(drop=True)
        y = np.arange(len(sub))
        ax.barh(y, sub["coverage_ratio"].to_numpy(float), color="#2b8cbe", alpha=0.85)
        ax.axvline(1.0, color="black", linestyle="--", linewidth=1.0, label="1.0 = within-BBOB density")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r['bbob_family']} -> {r['nearest_proc_family']}" for _, r in sub.iterrows()], fontsize=8)
        ax.set_xlabel("ELA Coverage Ratio (NN dist to procedural / NN dist within BBOB)")
        ax.set_title(f"P7 (d={int(dim)}): Stage-1 Procedural Coverage of BBOB-24")
        ax.legend(fontsize=8)
        ax.grid(axis="x", alpha=0.25)
    fig.savefig(plots_dir / "p7_ela_coverage.png", dpi=140)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report_dir", required=True)
    a = ap.parse_args(argv)
    report_dir = Path(a.report_dir)
    plots_dir = report_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_p7_new_gen_dominance(report_dir, plots_dir)
    plot_p7_rebalanced_vbs_stability(report_dir, plots_dir)
    plot_p7_ela_coverage(report_dir, plots_dir)
    print(f"Saved plots in {plots_dir}")


if __name__ == "__main__":
    main()
