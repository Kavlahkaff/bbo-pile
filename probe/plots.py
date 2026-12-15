"""Generate publication-grade summary figures from Probe E CSV outputs.

Usage:
    python -m probe.plots --report_dir $WORK/probes/run1/report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_dominance_heatmap(report_dir: Path, plots_dir: Path):
    p = report_dir / "dominance_probeA.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    lr_cols = [c for c in df.columns if c.startswith("lr_") and c != "lr_RS"]
    if not lr_cols or df.empty:
        return
    df = df.sort_values(["suite", "winner", "lead_vs_2nd"], ascending=[True, True, False]).reset_index(drop=True)
    mat = df[lr_cols].to_numpy(float)
    # Gap to best optimizer per row (0.0 = best, positive = worse)
    gap = mat - np.nanmin(mat, axis=1, keepdims=True)
    opts = [c[3:] for c in lr_cols]
    labels = [f"{r['suite']}:{r['family']}" for _, r in df.iterrows()]

    fig, ax = plt.subplots(figsize=(max(9, 0.75 * len(opts) + 2), max(5, 0.28 * len(labels) + 1.5)), constrained_layout=True)
    im = ax.imshow(np.clip(gap, 0.0, 1.5), aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(opts)))
    ax.set_xticklabels(opts, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        j_best = int(np.nanargmin(gap[i]))
        ax.text(j_best, i, "*", ha="center", va="center", color="black", fontsize=10, weight="bold")
    fig.colorbar(im, ax=ax, shrink=0.6, label="mean_lr gap to best optimizer (0 = best, clipped at 1.5)")
    ax.set_title("Probe A: 2D Optimizer × Landscape Dominance Matrix (* = row winner)", fontsize=12)
    fig.savefig(plots_dir / "1_dominance_heatmap_2d.png", dpi=140)
    plt.close(fig)


def plot_dim_budget_phase(report_dir: Path, plots_dir: Path):
    p = report_dir / "phase_transitions_probeB.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    ct = df.groupby(["dim", "budget"])["winner"].value_counts(normalize=True).unstack(fill_value=0.0)
    ax = ct.plot(kind="bar", stacked=True, figsize=(10, 5), colormap="tab20")
    ax.set_ylabel("Share of families won")
    ax.set_xlabel("(dim, budget)")
    ax.set_title("Probe B: Optimizer Winning-Regime Phase Transitions across (Dim, Budget)")
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(plots_dir / "2_dim_budget_phase_map.png", dpi=140)
    plt.close()


def plot_noise_crossover(report_dir: Path, plots_dir: Path):
    p = report_dir / "noise_crossover_probeC.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    lr_cols = [c for c in df.columns if c.startswith("lr_") and c != "lr_RS"]
    noise_order = ["clean", "homoscedastic:0.01", "homoscedastic:0.05", "homoscedastic:0.15", "hetero:0.08"]
    present = [n for n in noise_order if n in set(df["noise_label"])] + [
        n for n in sorted(df["noise_label"].unique()) if n not in noise_order
    ]
    dims = sorted(df["dim"].unique())
    fig, axes = plt.subplots(1, len(dims), figsize=(6.5 * len(dims), 4.5), constrained_layout=True, squeeze=False)
    for idx, dim in enumerate(dims):
        ax = axes[0, idx]
        sub = df[df["dim"] == dim].groupby("noise_label")[lr_cols].mean().reindex(present)
        for col in lr_cols:
            ax.plot(range(len(present)), sub[col].to_numpy(float), marker="o", label=col[3:])
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels(present, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Mean log10 regret (lower = better)")
        ax.set_title(f"Probe C: Noise Crossover (d={dim})")
        ax.grid(alpha=0.25)
    axes[0, -1].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
    fig.savefig(plots_dir / "3_noise_crossover.png", dpi=140)
    plt.close(fig)


def plot_vbs_sbs(report_dir: Path, plots_dir: Path):
    p = report_dir / "portfolio_vbs_sbs.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for scope, g in df.groupby("scope"):
        axes[0].plot(g["K"], g["VBS_gain_over_SBS"], marker="o", label=scope)
    axes[0].set_xlabel("Portfolio size K")
    axes[0].set_ylabel("VBS - SBS gain in mean_lr")
    axes[0].set_title("Oracle Portfolio Gain vs. Portfolio Size")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    # Leave-one-out marginal contribution for largest K of first scope
    first_scope = df["scope"].iloc[0]
    row = df[df["scope"] == first_scope].sort_values("K").iloc[-1]
    loo = json.loads(row["loo_marginal_drop"])
    items = sorted(loo.items(), key=lambda kv: kv[1], reverse=True)
    axes[1].bar([k for k, _ in items], [v for _, v in items], color="#2370cd")
    axes[1].set_ylabel("VBS degradation if removed (mean_lr)")
    axes[1].set_title(f"Marginal Optimizer Value ({first_scope}, K={int(row['K'])})")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].grid(axis="y", alpha=0.25)
    fig.savefig(plots_dir / "4_vbs_sbs_frontier.png", dpi=140)
    plt.close(fig)


def plot_shortcut_audit(report_dir: Path, plots_dir: Path):
    p = report_dir / "shortcut_audit.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    x = np.arange(len(df))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    ax.bar(x - w, df["bal_acc_init"], w, label="t = n_init (initial design only)")
    ax.bar(x, df["bal_acc_t20"], w, label="t = 20 (early optimization)")
    ax.bar(x + w, df["bal_acc_t35"], w, label="t = 35 (mid trajectory)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Probe {r['probe']}\n({r['n_classes']} classes)" for _, r in df.iterrows()])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("5-fold GroupCV Balanced Accuracy")
    ax.set_title("Probe E: Shortcut Audit (Initial-Design vs. Dynamic Selection Signal)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(plots_dir / "5_shortcut_vs_dynamic.png", dpi=140)
    plt.close(fig)


def plot_mixed_hpo(report_dir: Path, plots_dir: Path):
    p = report_dir / "mixed_probeD.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    lr_cols = [c for c in df.columns if c.startswith("lr_")]
    suites = sorted(df["suite"].unique())
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    x = np.arange(len(lr_cols))
    w = 0.8 / max(len(suites), 1)
    for idx, s in enumerate(suites):
        vals = df[df["suite"] == s][lr_cols].mean().to_numpy(float)
        ax.bar(x + idx * w, vals, w, label=s)
    ax.set_xticks(x + 0.4 - w / 2)
    ax.set_xticklabels([c[3:] for c in lr_cols], rotation=25, ha="right")
    ax.set_ylabel("Mean log10 regret (lower = better)")
    ax.set_title("Probe D: Mixed [UNI, INT, CAT] & Real HPO Optimizer Performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(plots_dir / "6_mixed_hpo_ranks.png", dpi=140)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report_dir", required=True)
    a = ap.parse_args(argv)
    report_dir = Path(a.report_dir)
    plots_dir = report_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_dominance_heatmap(report_dir, plots_dir)
    plot_dim_budget_phase(report_dir, plots_dir)
    plot_noise_crossover(report_dir, plots_dir)
    plot_vbs_sbs(report_dir, plots_dir)
    plot_shortcut_audit(report_dir, plots_dir)
    plot_mixed_hpo(report_dir, plots_dir)
    print(f"Saved plots in {plots_dir}")


if __name__ == "__main__":
    main()
