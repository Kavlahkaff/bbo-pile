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


def plot_p1_bbob24_strong_gp_vs_local(report_dir: Path, plots_dir: Path):
    p = report_dir / "P1_gp_vs_local_metrics.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty or "local_lead_vs_strong_gp" not in df.columns:
        return
    dims = sorted(df["dim"].unique())
    fig, axes = plt.subplots(1, len(dims), figsize=(8.5 * len(dims), max(6, 0.27 * len(df["family"].unique()) + 1.5)),
                             constrained_layout=True, squeeze=False)
    for idx, dim in enumerate(dims):
        ax = axes[0, idx]
        sub = df[df["dim"] == dim].sort_values(["suite", "local_lead_vs_strong_gp"]).reset_index(drop=True)
        y = np.arange(len(sub))
        vals = sub["local_lead_vs_strong_gp"].to_numpy(float)
        lo = sub["ci_lo"].to_numpy(float)
        hi = sub["ci_hi"].to_numpy(float)
        colors = ["#d95f02" if r == "LOCAL" else "#1b9e77" if r == "STRONG_GP" else "#7570b3" for r in sub["sig_regime"]]
        ax.barh(y, vals, color=colors, alpha=0.85)
        ax.errorbar(vals, y, xerr=[np.maximum(vals - lo, 0), np.maximum(hi - vals, 0)], fmt="none", ecolor="black", elinewidth=0.9, capsize=2)
        ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r['family']} ({r['best_local']} vs {r['best_strong_gp']})" for _, r in sub.iterrows()], fontsize=7.5)
        ax.set_xlabel("Best Local Lead over Best Strong GP (mean_lr; >0 = Local wins, <0 = Strong GP wins)")
        ax.set_title(f"P1 (d={int(dim)}): Best Local Search vs. Best Strong GP (95% CI)")
        ax.grid(axis="x", alpha=0.25)
    fig.savefig(plots_dir / "p1_bbob24_strong_gp_vs_local.png", dpi=140)
    plt.close(fig)


def plot_p2_ela_coverage(report_dir: Path, plots_dir: Path):
    p = report_dir / "generators_P2_ela_coverage.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    dims = sorted(df["dim"].unique())
    fig, axes = plt.subplots(1, len(dims), figsize=(7.5 * len(dims), max(5, 0.28 * len(df["bbob_family"].unique()) + 1.5)),
                             constrained_layout=True, squeeze=False)
    for idx, dim in enumerate(dims):
        ax = axes[0, idx]
        sub = df[df["dim"] == dim].sort_values("coverage_ratio").reset_index(drop=True)
        y = np.arange(len(sub))
        ax.barh(y, sub["coverage_ratio"].to_numpy(float), color="#2b8cbe", alpha=0.85)
        ax.axvline(1.0, color="black", linestyle="--", linewidth=1.0, label="1.0 = same density as within-BBOB")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r['bbob_family']} -> {r['nearest_proc_family']}" for _, r in sub.iterrows()], fontsize=8)
        ax.set_xlabel("ELA Coverage Ratio (NN dist to procedural / NN dist within BBOB)")
        ax.set_title(f"P2 (d={int(dim)}): Procedural Generator Coverage of BBOB-24")
        ax.legend(fontsize=8)
        ax.grid(axis="x", alpha=0.25)
    fig.savefig(plots_dir / "p2_ela_coverage.png", dpi=140)
    plt.close(fig)


def plot_p3_scaling_and_hvarfner(report_dir: Path, plots_dir: Path):
    p_s = report_dir / "scaling_P3.csv"
    p_h = report_dir / "hvarfner_ablation_P3.csv"
    if not p_s.exists():
        return
    df_s = pd.read_csv(p_s)
    if df_s.empty:
        return
    ncols = 2 if p_h.exists() else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 4.5), constrained_layout=True, squeeze=False)
    ax0 = axes[0, 0]
    med = df_s.groupby(["dim", "budget"])["lead_vs_RS"].median().reset_index()
    labels = [f"d{int(r['dim'])}_T{int(r['budget'])}" for _, r in med.iterrows()]
    ax0.bar(range(len(med)), med["lead_vs_RS"].to_numpy(float), color="#31a354")
    ax0.axhline(0.30, color="red", linestyle="--", linewidth=1.0, label="0.30 decade gate")
    ax0.set_xticks(range(len(med)))
    ax0.set_xticklabels(labels, rotation=25, ha="right")
    ax0.set_ylabel("Median lead vs RS (mean_lr)")
    ax0.set_title("P3: Signal Strength vs (Dim, Budget)")
    ax0.legend(fontsize=8)
    ax0.grid(axis="y", alpha=0.25)

    if p_h.exists():
        df_h = pd.read_csv(p_h)
        if not df_h.empty:
            ax1 = axes[0, 1]
            x = np.arange(len(df_h))
            v = df_h["prior_diff_mean_lr"].to_numpy(float)
            lo = df_h["ci_lo"].to_numpy(float)
            hi = df_h["ci_hi"].to_numpy(float)
            ax1.bar(x, v, color=["#1b9e77" if val < 0 else "#d95f02" for val in v])
            ax1.errorbar(x, v, yerr=[np.maximum(v - lo, 0), np.maximum(hi - v, 0)], fmt="none", ecolor="black", capsize=3)
            ax1.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
            ax1.set_xticks(x)
            ax1.set_xticklabels([f"d{int(r['dim'])}_T{int(r['budget'])}" for _, r in df_h.iterrows()], rotation=25, ha="right")
            ax1.set_ylabel("GP_LOGEI - GP_LOGEI_FLAT (<0 = Hvarfner prior helps)")
            ax1.set_title("P3: Hvarfner sqrt(d) Lengthscale Prior Ablation")
            ax1.grid(axis="y", alpha=0.25)
    fig.savefig(plots_dir / "p3_dim_budget_hvarfner.png", dpi=140)
    plt.close(fig)


def plot_p4_noise_v2(report_dir: Path, plots_dir: Path):
    p = report_dir / "noise_P4.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    lr_cols = [c for c in df.columns if c.startswith("lr_") and c != "lr_RS"]
    noise_order = ["clean", "homoscedastic:0.002", "homoscedastic:0.01", "homoscedastic:0.05", "homoscedastic:0.15", "hetero:0.08"]
    present = [n for n in noise_order if n in set(df["noise_label"])] + [
        n for n in sorted(df["noise_label"].unique()) if n not in noise_order
    ]
    dims = sorted(df["dim"].unique())
    fig, axes = plt.subplots(1, len(dims), figsize=(6.8 * len(dims), 4.5), constrained_layout=True, squeeze=False)
    for idx, dim in enumerate(dims):
        ax = axes[0, idx]
        sub = df[df["dim"] == dim].groupby("noise_label")[lr_cols].mean().reindex(present)
        for col in lr_cols:
            ax.plot(range(len(present)), sub[col].to_numpy(float), marker="o", label=col[3:])
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels(present, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Mean log10 regret (lower = better)")
        ax.set_title(f"P4: Fine-Grained Noise Crossover (d={int(dim)})")
        ax.grid(alpha=0.25)
    axes[0, -1].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
    fig.savefig(plots_dir / "p4_noise_crossover_v2.png", dpi=140)
    plt.close(fig)


def plot_p5_selector_and_stability(report_dir: Path, plots_dir: Path):
    p_rf = report_dir / "rf_selector_baseline_P5.csv"
    p_st = report_dir / "label_stability_P5.csv"
    if not p_rf.exists() and not p_st.exists():
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    if p_rf.exists():
        df_rf = pd.read_csv(p_rf)
        if not df_rf.empty:
            d0 = int(df_rf["dim"].min())
            k_pick = 3 if 3 in set(df_rf["K"]) else int(df_rf["K"].min())
            sub = df_rf[(df_rf["dim"] == d0) & (df_rf["K"] == k_pick) & (df_rf["stage"] == "t=n_init")]
            if not sub.empty:
                r0 = sub.iloc[0]
                labels = ["Global-SBS", "Family-Oracle"] + [f"{m} (t=n_init)" for m in sub["model"].tolist()] + ["Cross-Seed VBS"]
                vals = [r0["global_SBS_mean_lr"], r0["family_oracle_mean_lr"]] + sub["selector_mean_lr"].tolist() + [r0["xseed_VBS_mean_lr"]]
                colors = ["#999999", "#e6ab02"] + ["#2b8cbe"] * len(sub) + ["#1b9e77"]
                axes[0].bar(range(len(labels)), vals, color=colors)
                axes[0].set_xticks(range(len(labels)))
                axes[0].set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
                axes[0].set_ylabel("Held-out eval-seed mean_lr (lower = better)")
                axes[0].set_title(f"P5 (d={d0}, K={k_pick}): Honest t=n_init Selector vs Oracles")
                axes[0].grid(axis="y", alpha=0.25)
    if p_st.exists():
        df_st = pd.read_csv(p_st)
        if not df_st.empty:
            d0 = int(df_st["dim"].min())
            k_pick = 3 if 3 in set(df_st["K"]) else int(df_st["K"].min())
            sub = df_st[(df_st["dim"] == d0) & (df_st["K"] == k_pick)]
            for ns, g in sub.groupby("train_seeds"):
                axes[1].plot(g["margin_delta"], g["split_half_agreement"], marker="o", label=f"{int(ns)} train seed(s)")
            axes[1].axhline(0.80, color="red", linestyle="--", linewidth=0.9, label="80% stability target")
            axes[1].set_xlabel("Margin filter delta (runner_up - winner)")
            axes[1].set_ylabel("Split-half seed agreement")
            axes[1].set_ylim(0.0, 1.05)
            axes[1].set_title(f"P5 (d={d0}, K={k_pick}): Instance-Level BEST Label Stability")
            axes[1].legend(fontsize=8)
            axes[1].grid(alpha=0.25)
    fig.savefig(plots_dir / "p5_selector_regret_and_stability.png", dpi=140)
    plt.close(fig)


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
    # Probe v2 plots
    plot_p1_bbob24_strong_gp_vs_local(report_dir, plots_dir)
    plot_p2_ela_coverage(report_dir, plots_dir)
    plot_p3_scaling_and_hvarfner(report_dir, plots_dir)
    plot_p4_noise_v2(report_dir, plots_dir)
    plot_p5_selector_and_stability(report_dir, plots_dir)
    # Probe P7 plots
    plot_p7_new_gen_dominance(report_dir, plots_dir)
    plot_p7_rebalanced_vbs_stability(report_dir, plots_dir)
    print(f"Saved plots in {plots_dir}")


if __name__ == "__main__":
    main()
