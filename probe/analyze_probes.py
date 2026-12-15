"""Probe E: Decision Engine for Barnard Dataset-Expansion Probes.

Reads all `probe_*.jsonl` files in --in and writes decision tables + summary_report.md to --out:
  1. dominance_probeA.csv        — 2D landscape x optimizer dominance matrix with 95% bootstrap CIs
  2. phase_transitions_probeB.csv — Dim x Budget phase transitions & token lengths
  3. noise_crossover_probeC.csv  — Within-family optimizer crossovers under homoscedastic & hetero noise
  4. mixed_probeD.csv            — Mixed [UNI, INT, CAT] + real HPO reference rank comparison
  5. portfolio_vbs_sbs.csv       — VBS vs SBS frontier & leave-one-out marginal contribution per optimizer
  6. shortcut_audit.csv          — Balanced accuracy predicting winner at t=n_init vs t=20 vs t=35
  7. snapping_and_cost.csv       — Q=1000 snapping loss & Barnard CPU-hour corpus cost estimator
  8. summary_report.md           — Human-readable executive decision report
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from datagen.check_corpus import boot_ci


def load_probe_df(in_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(in_dir.glob("probe_*.jsonl")):
        with open(p) as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    if not rows:
        raise SystemExit(f"No probe_*.jsonl records found in {in_dir}")
    df = pd.DataFrame(rows)
    df["noise_label"] = df.apply(
        lambda r: "clean" if r["noise_mode"] == "none" or r["noise_sigma"] == 0 else f"{r['noise_mode']}:{r['noise_sigma']}",
        axis=1,
    )
    return df


def _dominance_rows(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    out = []
    for key, g in df.groupby(group_cols):
        if not isinstance(key, tuple):
            key = (key,)
        piv = g.pivot_table(index="fid", columns="opt", values="mean_lr", aggfunc="mean").dropna()
        if piv.empty or piv.shape[1] < 2:
            continue
        means = piv.mean(axis=0).sort_values()
        best_opt, second_opt = means.index[0], means.index[1]
        lead_vec = piv[second_opt] - piv[best_opt]
        lo, hi = boot_ci(lead_vec) if len(lead_vec) >= 2 else (float(lead_vec.mean()), float(lead_vec.mean()))
        rs_lead = float((piv["RS"] - piv[best_opt]).mean()) if "RS" in piv.columns else np.nan
        # Per-instance win share
        winners = piv.idxmin(axis=1).value_counts(normalize=True)
        row = dict(zip(group_cols, key))
        row.update({
            "n_funcs": len(piv),
            "winner": best_opt,
            "winner_mean_lr": round(float(means.iloc[0]), 4),
            "winner_win_share": round(float(winners.get(best_opt, 0.0)), 3),
            "runner_up": second_opt,
            "runner_up_mean_lr": round(float(means.iloc[1]), 4),
            "lead_vs_2nd": round(float(lead_vec.mean()), 4),
            "lead_ci_lo": round(float(lo), 4),
            "lead_ci_hi": round(float(hi), 4),
            "sig_winner": bool(lo > 0.0),
            "lead_vs_RS": round(rs_lead, 4) if np.isfinite(rs_lead) else np.nan,
            "approx_tokens": int(g["approx_tokens"].median()),
        })
        for opt in means.index:
            row[f"lr_{opt}"] = round(float(means[opt]), 4)
        out.append(row)
    return pd.DataFrame(out)


def compute_portfolio_vbs_sbs(df: pd.DataFrame, tag: str, max_k: int = 6) -> pd.DataFrame:
    """Compute VBS vs SBS frontier & leave-one-out marginal contribution across portfolio sizes K."""
    sub = df[df["opt"] != "RS"]
    piv = sub.pivot_table(index=["fid", "dim", "budget", "noise_label"], columns="opt", values="mean_lr", aggfunc="mean").dropna()
    if piv.empty or piv.shape[1] < 2:
        return pd.DataFrame()
    opts = list(piv.columns)
    all_means = piv.mean(axis=0)
    sbs_opt = str(all_means.idxmin())
    sbs_score = float(all_means.min())
    full_vbs = float(piv.min(axis=1).mean())

    # Greedy forward selection + exact search for small K <= 4 to find best portfolio of each size K
    rows = []
    for k in range(2, min(max_k, len(opts)) + 1):
        best_combo, best_vbs = None, float("inf")
        if math_comb(len(opts), k) <= 500:
            combos = itertools.combinations(opts, k)
        else:
            # Greedy build from best k-1
            prev = rows[-1]["portfolio"].split(",") if rows else [sbs_opt]
            combos = [tuple(prev + [o]) for o in opts if o not in prev]
        for combo in combos:
            v = float(piv[list(combo)].min(axis=1).mean())
            if v < best_vbs:
                best_vbs, best_combo = v, combo
        assert best_combo is not None
        sub_p = piv[list(best_combo)]
        shares = sub_p.idxmin(axis=1).value_counts(normalize=True)
        # Leave-one-out marginal contribution (how much VBS worsens if optimizer o is removed)
        loo = {}
        for o in best_combo:
            rem = [x for x in best_combo if x != o]
            loo[o] = round(float(piv[rem].min(axis=1).mean() - best_vbs), 4)
        ent = float(-sum(p * np.log2(p) for p in shares.values if p > 0))
        rows.append({
            "scope": tag,
            "K": k,
            "portfolio": ",".join(best_combo),
            "SBS_opt": sbs_opt,
            "SBS_mean_lr": round(sbs_score, 4),
            "VBS_mean_lr": round(best_vbs, 4),
            "VBS_gain_over_SBS": round(sbs_score - best_vbs, 4),
            "pct_of_full_VBS_gain": round(100.0 * (sbs_score - best_vbs) / max(sbs_score - full_vbs, 1e-9), 1),
            "winner_entropy_bits": round(ent, 3),
            "win_shares": json.dumps({o: round(float(shares.get(o, 0.0)), 3) for o in best_combo}),
            "loo_marginal_drop": json.dumps(loo),
        })
    return pd.DataFrame(rows)


def math_comb(n: int, k: int) -> int:
    import math
    return math.comb(n, k)


def compute_shortcut_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Predict per-instance winning optimizer at t=n_init vs t=20 vs t=35 via GroupKFold HistGradientBoosting."""
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.metrics import balanced_accuracy_score
        from sklearn.model_selection import GroupKFold
    except Exception:
        return pd.DataFrame()

    rows = []
    for probe_name, g in df[df["probe"].isin(["A", "B", "C", "D"]) & (df["opt"] != "RS")].groupby("probe"):
        # Per (fid, dim, budget, noise_label) winning optimizer (averaged across seeds)
        piv = g.pivot_table(index=["fid", "dim", "budget", "noise_label"], columns="opt", values="mean_lr", aggfunc="mean").dropna()
        if len(piv) < 12:
            continue
        winners = piv.idxmin(axis=1)
        # Keep classes with >= 5 instances for stable 5-fold CV
        vc = winners.value_counts()
        keep_classes = set(vc[vc >= 5].index)
        if len(keep_classes) < 2:
            continue
        valid_keys = winners[winners.isin(keep_classes)]

        # Use RS trajectory features for neutral exploration prefix (fallback to any opt if RS missing)
        rs_g = df[(df["probe"] == probe_name) & (df["opt"] == "RS")]
        if rs_g.empty:
            rs_g = g
        feat_df = rs_g.groupby(["fid", "dim", "budget", "noise_label"]).first()
        common = valid_keys.index.intersection(feat_df.index)
        if len(common) < 12:
            continue
        y = valid_keys.loc[common].to_numpy()
        groups = [idx[0] for idx in common]  # group by fid
        n_groups = len(set(groups))
        n_splits = min(5, n_groups)
        if n_splits < 2:
            continue

        row = {
            "probe": probe_name,
            "n_instances": len(common),
            "n_classes": len(set(y)),
            "classes": ",".join(sorted(set(y))),
        }
        gkf = GroupKFold(n_splits=n_splits)
        for col, label in [("init_feats", "bal_acc_init"), ("t20_feats", "bal_acc_t20"), ("t35_feats", "bal_acc_t35")]:
            X = np.vstack([np.asarray(v, float) for v in feat_df.loc[common, col]])
            preds = np.empty_like(y)
            for tr, te in gkf.split(X, y, groups):
                clf = HistGradientBoostingClassifier(max_depth=4, max_iter=60, random_state=0)
                clf.fit(X[tr], y[tr])
                preds[te] = clf.predict(X[te])
            row[label] = round(float(balanced_accuracy_score(y, preds)), 3)
        row["dynamic_gain_t20_minus_init"] = round(row["bal_acc_t20"] - row["bal_acc_init"], 3)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_snapping_and_cost(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(1) Paired snap - cont regret delta from Probe snap; (2) ms/traj & Barnard CPUh cost table."""
    snap_rows = []
    sg = df[df["probe"] == "snap"]
    if not sg.empty:
        for (dim, opt), g in sg.groupby(["dim", "opt"]):
            piv = g.pivot_table(index=["fid", "seed"], columns="snap_grid", values="mean_lr").dropna()
            if True in piv.columns and False in piv.columns:
                d = (piv[True] - piv[False]).groupby(level=0).mean()
                lo, hi = boot_ci(d) if len(d) >= 2 else (float(d.mean()), float(d.mean()))
                piv_f = g.pivot_table(index=["fid", "seed"], columns="snap_grid", values="final_lr").dropna()
                dfin = (piv_f[True] - piv_f[False]).groupby(level=0).mean()
                snap_rows.append({
                    "dim": int(dim), "opt": opt, "n_funcs": len(d),
                    "snap_minus_cont_mean_lr": round(float(d.mean()), 4),
                    "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
                    "snap_minus_cont_final_lr": round(float(dfin.mean()), 4),
                })

    cost_rows = []
    for (dim, budget, opt), g in df.groupby(["dim", "budget", "opt"]):
        ms_mean = float(g["elapsed_ms"].mean())
        ms_p95 = float(np.percentile(g["elapsed_ms"], 95.0))
        # Projected walltime on Barnard (39 tasks x 8 CPUs = 312 cores) for 150K functions x 2 seeds = 300K trajs
        barnard_wall_h = (300_000 * ms_mean / 1000.0) / 3600.0 / 312.0
        cost_rows.append({
            "dim": int(dim), "budget": int(budget), "opt": opt,
            "n_runs": len(g),
            "ms_per_traj_mean": round(ms_mean, 1),
            "ms_per_traj_p95": round(ms_p95, 1),
            "repeat_rate_mean": round(float(g["repeat_rate"].mean()), 3),
            "approx_tokens": int(g["approx_tokens"].median()),
            "est_barnard_312c_hours_for_300k": round(barnard_wall_h, 2),
        })
    return pd.DataFrame(snap_rows), pd.DataFrame(cost_rows)


def compute_noise_crossover(df: pd.DataFrame) -> pd.DataFrame:
    cg = df[df["probe"] == "C"]
    if cg.empty:
        return pd.DataFrame()
    return _dominance_rows(cg, ["dim", "family", "noise_label"])


def compute_mixed_comparison(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    dg = df[df["probe"] == "D"]
    if dg.empty:
        return pd.DataFrame(), ""
    dom = _dominance_rows(dg, ["suite", "family", "budget"])
    note = ""
    if "mixed_hpo" in set(dg["suite"]) and "real_hpo" in set(dg["suite"]):
        syn_r = dg[dg["suite"] == "mixed_hpo"].groupby("opt")["mean_lr"].mean()
        real_r = dg[dg["suite"] == "real_hpo"].groupby("opt")["mean_lr"].mean()
        common = sorted(set(syn_r.index) & set(real_r.index))
        if len(common) >= 3:
            rho, pval = spearmanr([syn_r[o] for o in common], [real_r[o] for o in common])
            note = f"Synthetic mixed_hpo vs. real_hpo optimizer mean_lr rank correlation: Spearman rho = {rho:.3f} (p = {pval:.3g}, n_opts={len(common)})"
    return dom, note


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in_dir", required=True, help="directory containing probe_*.jsonl")
    ap.add_argument("--out_dir", default=None, help="report output dir (default: <in_dir>/report)")
    a = ap.parse_args(argv)

    in_dir = Path(a.in_dir)
    out_dir = Path(a.out_dir) if a.out_dir else in_dir / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_probe_df(in_dir)

    md: list[str] = [
        "# Barnard Dataset-Expansion Probe Report",
        f"- **Source:** `{in_dir}`",
        f"- **Total trajectories analyzed:** `{len(df):,}` across probes `{sorted(df['probe'].unique().tolist())}`",
        f"- **Optimizers evaluated:** `{sorted(df['opt'].unique().tolist())}`",
        "",
    ]

    # Probe A
    df_a = df[df["probe"] == "A"]
    if not df_a.empty:
        dom_a = _dominance_rows(df_a, ["suite", "family", "group"])
        dom_a.to_csv(out_dir / "dominance_probeA.csv", index=False)
        win_counts = dom_a["winner"].value_counts().to_dict()
        sig_counts = dom_a[dom_a["sig_winner"]]["winner"].value_counts().to_dict()
        md.append("## 1. Probe A — 2D Wide Optimizer × Landscape Dominance Matrix")
        md.append(f"- **Family winners (all {len(dom_a)} families):** `{win_counts}`")
        md.append(f"- **Statistically significant (95% CI > 0) winners:** `{sig_counts}`")
        cols = ["suite", "family", "group", "winner", "winner_mean_lr", "runner_up", "lead_vs_2nd", "sig_winner", "lead_vs_RS"]
        md.append("\n```\n" + dom_a[cols].to_string(index=False) + "\n```\n")

    # Probe B
    df_b = df[df["probe"] == "B"]
    if not df_b.empty:
        dom_b = _dominance_rows(df_b, ["dim", "budget", "family"])
        dom_b.to_csv(out_dir / "phase_transitions_probeB.csv", index=False)
        md.append("## 2. Probe B — Dimensionality × Budget Phase Transitions")
        summary_b = dom_b.groupby(["dim", "budget"])["winner"].value_counts().unstack(fill_value=0)
        toks_b = dom_b.groupby(["dim", "budget"])["approx_tokens"].median().astype(int)
        summary_b.insert(0, "approx_tokens", toks_b)
        md.append("\nWinner family counts per `(dim, budget)`:\n```\n" + summary_b.to_string() + "\n```\n")

    # Probe C
    dom_c = compute_noise_crossover(df)
    if not dom_c.empty:
        dom_c.to_csv(out_dir / "noise_crossover_probeC.csv", index=False)
        md.append("## 3. Probe C — Observation Noise & Within-Family Optimizer Crossovers")
        piv_c = dom_c.pivot_table(index=["dim", "family"], columns="noise_label", values="winner", aggfunc="first")
        n_flips = int((piv_c.nunique(axis=1) > 1).sum())
        md.append(f"- **Within-family optimizer flips across noise levels:** `{n_flips} / {len(piv_c)}` `(dim, family)` pairs change winner with noise!")
        md.append("\n```\n" + piv_c.to_string() + "\n```\n")

    # Probe D
    dom_d, mix_note = compute_mixed_comparison(df)
    if not dom_d.empty:
        dom_d.to_csv(out_dir / "mixed_probeD.csv", index=False)
        md.append("## 4. Probe D — Mixed [UNI, INT, CAT] & Real HPO Bridge")
        if mix_note:
            md.append(f"- **{mix_note}**")
        cols_d = ["suite", "family", "budget", "winner", "winner_mean_lr", "runner_up", "lead_vs_2nd", "sig_winner", "lead_vs_RS"]
        md.append("\n```\n" + dom_d[cols_d].to_string(index=False) + "\n```\n")

    # Portfolio VBS-SBS
    vbs_frames = []
    for p_tag, sub_df in [("ProbeA_2D", df_a), ("ProbeB_MultiD", df_b), ("ProbeC_Noisy", df[df["probe"] == "C"]), ("ProbeD_Mixed", df[df["probe"] == "D"])]:
        if not sub_df.empty:
            vf = compute_portfolio_vbs_sbs(sub_df, p_tag, max_k=6)
            if not vf.empty:
                vbs_frames.append(vf)
    if vbs_frames:
        vbs_all = pd.concat(vbs_frames, ignore_index=True)
        vbs_all.to_csv(out_dir / "portfolio_vbs_sbs.csv", index=False)
        md.append("## 5. Portfolio VBS–SBS Frontier & Marginal Optimizer Value")
        cols_v = ["scope", "K", "portfolio", "SBS_opt", "VBS_gain_over_SBS", "pct_of_full_VBS_gain", "winner_entropy_bits"]
        md.append("\n```\n" + vbs_all[cols_v].to_string(index=False) + "\n```\n")

    # Shortcut audit
    sc_df = compute_shortcut_audit(df)
    if not sc_df.empty:
        sc_df.to_csv(out_dir / "shortcut_audit.csv", index=False)
        md.append("## 6. Shortcut vs. Dynamic In-Context Selection Audit")
        md.append("\n```\n" + sc_df.to_string(index=False) + "\n```\n")

    # Snapping & Cost
    snap_df, cost_df = compute_snapping_and_cost(df)
    if not snap_df.empty:
        snap_df.to_csv(out_dir / "snapping_audit.csv", index=False)
        md.append("## 7. Q=1000 Grid-Snapping Loss Audit (`snap - cont`)")
        md.append("\n```\n" + snap_df.to_string(index=False) + "\n```\n")
    if not cost_df.empty:
        cost_df.to_csv(out_dir / "cost_and_tokens.csv", index=False)
        md.append("## 8. Corpus Generation Cost (Barnard 312 cores) & Token Length")
        md.append("\n```\n" + cost_df.head(40).to_string(index=False) + "\n```\n")

    report_path = out_dir / "summary_report.md"
    report_path.write_text("\n".join(md) + "\n")
    print(f"Wrote analysis report to {report_path}")


if __name__ == "__main__":
    main()
