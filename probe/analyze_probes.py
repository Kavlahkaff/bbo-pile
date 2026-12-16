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
        if p.name.endswith("_ela_ref.jsonl"):
            continue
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
    if "below_lo" not in df.columns:
        df["below_lo"] = False
    if "incumbent_mismatch" not in df.columns:
        df["incumbent_mismatch"] = 0.0
    return df


def load_ela_ref_df(in_dir: Path, filename: str = "probe_P2_ela_ref.jsonl") -> pd.DataFrame:
    p = in_dir / filename
    if not p.exists():
        return pd.DataFrame()
    rows = []
    with open(p) as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return pd.DataFrame(rows)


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
            "below_lo_rate": round(float(g["below_lo"].mean()), 4) if "below_lo" in g.columns else 0.0,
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


# -------------------------------------------------------------------------------------- Probe v2 (P1-P6) Decision Engine
STRONG_GP_OPTS = ("GP_LOGEI", "GP_YJ_LOGEI", "GP_RANK_LOGEI")
LOCAL_SEARCH_OPTS = ("BOBYQA", "NM", "POWELL", "LBFGS_FD")


def analyze_p1_multimetric(df_p1: pd.DataFrame, by_subgroup: bool = False) -> pd.DataFrame:
    """Multi-metric Strong GP vs Local Search comparison across all 24 BBOB + custom families.

    When by_subgroup=False (default), aggregates strictly 1 row per (dim, suite, family) so families
    like `gp` (4 kernels) are NOT counted 4x in regime totals.
    """
    group_cols = ["dim", "suite", "family", "group"] if by_subgroup else ["dim", "suite", "family"]
    rows = []
    for key, g in df_p1.groupby(group_cols):
        if by_subgroup:
            dim, suite, family, group = key
        else:
            dim, suite, family = key
            uniq_g = sorted(g["group"].dropna().unique().tolist())
            group = uniq_g[0] if len(uniq_g) == 1 else "all"
        piv_m = g.pivot_table(index="fid", columns="opt", values="mean_lr", aggfunc="mean").dropna()
        piv_f = g.pivot_table(index="fid", columns="opt", values="final_lr", aggfunc="mean").dropna()
        piv_a = g.pivot_table(index="fid", columns="opt", values="auc_floor3", aggfunc="mean").dropna()
        if piv_m.empty or piv_m.shape[1] < 2:
            continue
        non_rs = [c for c in piv_m.columns if c != "RS"]
        # Per-function normalized rank in [0, 1] (0 = best, 1 = worst) across non-RS optimizers
        ranks = piv_m[non_rs].rank(axis=1, method="average")
        norm_ranks = (ranks - 1.0) / max(len(non_rs) - 1, 1)

        gp_cols = [c for c in STRONG_GP_OPTS if c in piv_m.columns]
        loc_cols = [c for c in LOCAL_SEARCH_OPTS if c in piv_m.columns]
        row = {
            "dim": int(dim), "suite": suite, "family": family, "group": group, "n_funcs": len(piv_m),
            "winner_mean_lr": str(piv_m[non_rs].mean().idxmin()),
            "winner_final_lr": str(piv_f[non_rs].mean().idxmin()) if not piv_f.empty else "",
            "winner_auc_floor3": str(piv_a[non_rs].mean().idxmin()) if not piv_a.empty else "",
            "winner_norm_rank": str(norm_ranks.mean().idxmin()),
        }
        if gp_cols and loc_cols:
            best_gp = str(piv_m[gp_cols].mean().idxmin())
            best_loc = str(piv_m[loc_cols].mean().idxmin())
            # Positive = local beats strong GP; negative = strong GP beats local
            diff = piv_m[best_gp] - piv_m[best_loc]
            lo, hi = boot_ci(diff) if len(diff) >= 2 else (float(diff.mean()), float(diff.mean()))
            wr_loc = float(((piv_m[best_loc] < piv_m[best_gp]) + 0.5 * (piv_m[best_loc] == piv_m[best_gp])).mean())
            row.update({
                "best_strong_gp": best_gp,
                "best_gp_mean_lr": round(float(piv_m[best_gp].mean()), 4),
                "best_local": best_loc,
                "best_local_mean_lr": round(float(piv_m[best_loc].mean()), 4),
                "local_lead_vs_strong_gp": round(float(diff.mean()), 4),
                "ci_lo": round(float(lo), 4),
                "ci_hi": round(float(hi), 4),
                "local_win_rate": round(wr_loc, 3),
                "sig_regime": "LOCAL" if lo > 0 else ("STRONG_GP" if hi < 0 else "TIE"),
            })
        if "GP_UCB" in piv_m.columns and gp_cols:
            best_gp = str(piv_m[gp_cols].mean().idxmin())
            row["strong_gp_gain_vs_ucb"] = round(float((piv_m["GP_UCB"] - piv_m[best_gp]).mean()), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def analyze_p2_ela_coverage(ela_df: pd.DataFrame) -> pd.DataFrame:
    """Measure standardized 20-D ELA distance from every official BBOB function to procedural training generators."""
    if ela_df.empty:
        return pd.DataFrame()
    rows = []
    for dim, g in ela_df.groupby("dim"):
        X_all = np.vstack([np.asarray(v, float) for v in g["ela"]])
        mu = X_all.mean(axis=0)
        sd = np.maximum(X_all.std(axis=0), 1e-6)
        Z_all = (X_all - mu) / sd
        g = g.reset_index(drop=True)
        bbob_mask = g["suite"] == "bbob"
        proc_mask = g["suite"] != "bbob"
        if not bbob_mask.any() or not proc_mask.any():
            continue
        Z_proc = Z_all[proc_mask.to_numpy()]
        proc_fams = g.loc[proc_mask, "family"].to_numpy()
        Z_bbob = Z_all[bbob_mask.to_numpy()]
        bbob_g = g.loc[bbob_mask].reset_index(drop=True)

        # Centroids per procedural family
        proc_centroids = {
            pf: Z_proc[proc_fams == pf].mean(axis=0)
            for pf in sorted(set(proc_fams))
        }
        for fam, fg in bbob_g.groupby("family"):
            idx = fg.index.to_numpy()
            Zf = Z_bbob[idx]
            # Distance from each BBOB instance to all procedural instances
            dists = np.linalg.norm(Zf[:, None, :] - Z_proc[None, :, :], axis=-1)
            nn_idx = np.argmin(dists, axis=1)
            nn_d = dists[np.arange(len(Zf)), nn_idx]
            nn_fams = pd.Series(proc_fams[nn_idx]).value_counts()
            top_proc = str(nn_fams.index[0])
            # Within-BBOB nearest-neighbor baseline (leave-one-out inside all BBOB)
            d_bbob = np.linalg.norm(Zf[:, None, :] - Z_bbob[None, :, :], axis=-1)
            # Exclude self
            for r_i, orig_i in enumerate(idx):
                d_bbob[r_i, orig_i] = np.inf
            within_nn = float(np.min(d_bbob, axis=1).mean())
            # Centroid distance to nearest procedural family
            c_bbob = Zf.mean(axis=0)
            c_dists = {pf: float(np.linalg.norm(c_bbob - c_p)) for pf, c_p in proc_centroids.items()}
            closest_c_fam = min(c_dists, key=c_dists.get)
            rows.append({
                "dim": int(dim),
                "bbob_family": fam,
                "group": str(fg["group"].iloc[0]),
                "n_instances": len(Zf),
                "nn_dist_to_proc_mean": round(float(nn_d.mean()), 3),
                "nn_dist_to_proc_min": round(float(nn_d.min()), 3),
                "nn_dist_within_bbob": round(within_nn, 3),
                "coverage_ratio": round(float(nn_d.mean() / max(within_nn, 1e-6)), 3),
                "nearest_proc_family": top_proc,
                "closest_centroid_proc": closest_c_fam,
                "closest_centroid_dist": round(c_dists[closest_c_fam], 3),
                "leakage_warning": bool(float(nn_d.min()) < 0.35 * within_nn or c_dists[closest_c_fam] < 0.50),
            })
    return pd.DataFrame(rows)


def analyze_p3_hvarfner(df_p3: pd.DataFrame) -> pd.DataFrame:
    """Paired ablation of Hvarfner sqrt(d) GP prior: GP_LOGEI - GP_LOGEI_FLAT (negative = prior helps)."""
    sub = df_p3[df_p3["opt"].isin(["GP_LOGEI", "GP_LOGEI_FLAT"])]
    if sub.empty:
        return pd.DataFrame()
    rows = []
    for (dim, budget), g in sub.groupby(["dim", "budget"]):
        piv = g.pivot_table(index="fid", columns="opt", values="mean_lr", aggfunc="mean").dropna()
        if "GP_LOGEI" not in piv.columns or "GP_LOGEI_FLAT" not in piv.columns or piv.empty:
            continue
        diff = piv["GP_LOGEI"] - piv["GP_LOGEI_FLAT"]
        lo, hi = boot_ci(diff) if len(diff) >= 2 else (float(diff.mean()), float(diff.mean()))
        wr = float(((piv["GP_LOGEI"] < piv["GP_LOGEI_FLAT"]) + 0.5 * (piv["GP_LOGEI"] == piv["GP_LOGEI_FLAT"])).mean())
        rows.append({
            "dim": int(dim), "budget": int(budget), "n_funcs": len(piv),
            "GP_LOGEI_mean_lr": round(float(piv["GP_LOGEI"].mean()), 4),
            "GP_LOGEI_FLAT_mean_lr": round(float(piv["GP_LOGEI_FLAT"].mean()), 4),
            "prior_diff_mean_lr": round(float(diff.mean()), 4),
            "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
            "prior_win_rate": round(wr, 3),
            "sig_helps": bool(hi < 0.0),
        })
    return pd.DataFrame(rows)


def _compute_xseed_vbs_sbs(P_sel: pd.DataFrame, P_eval: pd.DataFrame, tag: str, max_k: int = 6) -> pd.DataFrame:
    """Unbiased cross-seed VBS-SBS frontier: select portfolios & per-instance winners strictly on P_sel,
    and score ALL regrets, gains, and leave-one-out drops strictly on independent P_eval (zero Winner's Curse)."""
    common = P_sel.index.intersection(P_eval.index)
    opts = sorted(set(P_sel.columns) & set(P_eval.columns))
    if len(common) < 2 or len(opts) < 2:
        return pd.DataFrame()
    Ps = P_sel.loc[common, opts]
    Pe = P_eval.loc[common, opts]

    # Global SBS picked on sel_seeds, scored on eval_seeds
    global_sbs_opt = str(Ps.mean(axis=0).idxmin())
    global_sbs_eval = float(Pe[global_sbs_opt].mean())

    # Full-portfolio cross-seed VBS
    w_full = Ps.idxmin(axis=1)
    full_xseed_vbs = float(np.mean([Pe.loc[fid, opt] for fid, opt in w_full.items()]))

    rows = []
    for k in range(2, min(max_k, len(opts)) + 1):
        best_combo, best_sel_vbs = None, float("inf")
        if math_comb(len(opts), k) <= 500:
            combos = itertools.combinations(opts, k)
        else:
            prev = rows[-1]["portfolio"].split(",") if rows else [global_sbs_opt]
            combos = [tuple(prev + [o]) for o in opts if o not in prev]
        for combo in combos:
            v = float(Ps[list(combo)].min(axis=1).mean())
            if v < best_sel_vbs:
                best_sel_vbs, best_combo = v, combo
        assert best_combo is not None

        combo_list = list(best_combo)
        w_sel = Ps[combo_list].idxmin(axis=1)
        xseed_vbs = float(np.mean([Pe.loc[fid, opt] for fid, opt in w_sel.items()]))
        port_sbs_opt = str(Ps[combo_list].mean(axis=0).idxmin())
        port_sbs_eval = float(Pe[port_sbs_opt].mean())
        shares = w_sel.value_counts(normalize=True)

        # Unbiased cross-seed leave-one-out drop
        loo = {}
        for o in combo_list:
            rem = [x for x in combo_list if x != o]
            w_rem = Ps[rem].idxmin(axis=1)
            eval_rem = float(np.mean([Pe.loc[fid, opt] for fid, opt in w_rem.items()]))
            loo[o] = round(eval_rem - xseed_vbs, 4)

        ent = float(-sum(p * np.log2(p) for p in shares.values if p > 0))
        denom = global_sbs_eval - full_xseed_vbs
        pct_full = round(100.0 * (global_sbs_eval - xseed_vbs) / denom, 1) if denom > 1e-4 else np.nan
        rows.append({
            "scope": tag,
            "K": k,
            "portfolio": ",".join(combo_list),
            "SBS_opt": global_sbs_opt,
            "SBS_mean_lr": round(global_sbs_eval, 4),
            "portfolio_SBS_opt": port_sbs_opt,
            "portfolio_SBS_mean_lr": round(port_sbs_eval, 4),
            "VBS_mean_lr": round(xseed_vbs, 4),
            "insample_VBS_mean_lr": round(best_sel_vbs, 4),
            "VBS_gain_over_SBS": round(global_sbs_eval - xseed_vbs, 4),
            "pct_of_full_VBS_gain": pct_full,
            "winner_entropy_bits": round(ent, 3),
            "win_shares": json.dumps({o: round(float(shares.get(o, 0.0)), 3) for o in combo_list}),
            "loo_marginal_drop": json.dumps(loo),
        })
    return pd.DataFrame(rows)


def compute_portfolio_vbs_sbs_multimetric(df_p5: pd.DataFrame, max_k: int = 6, prefix: str = "P5") -> pd.DataFrame:
    """Unbiased cross-seed VBS-SBS frontier under BOTH raw mean_lr and per-function [0, 1] normalized regret."""
    frames = []
    sub = df_p5[df_p5["opt"] != "RS"]
    for dim, gd in sub.groupby("dim"):
        seeds = sorted(gd["seed"].unique().tolist())
        if len(seeds) >= 2:
            half = len(seeds) // 2
            sel_seeds, eval_seeds = seeds[:half], seeds[half:]
            P_sel = gd[gd["seed"].isin(sel_seeds)].pivot_table(index="fid", columns="opt", values="mean_lr", aggfunc="mean").dropna()
            P_eval = gd[gd["seed"].isin(eval_seeds)].pivot_table(index="fid", columns="opt", values="mean_lr", aggfunc="mean").dropna()
            f_raw = _compute_xseed_vbs_sbs(P_sel, P_eval, f"{prefix}_d{int(dim)}_raw_mean_lr", max_k=max_k)
            if not f_raw.empty:
                frames.append(f_raw)
            # Normalize per function strictly within each split (0 = best opt, 1 = worst non-RS opt)
            common = P_sel.index.intersection(P_eval.index)
            if len(common) >= 2 and P_sel.shape[1] >= 2:
                Ps = P_sel.loc[common]
                Pe = P_eval.loc[common]
                ns = Ps.sub(Ps.min(axis=1), axis=0).div(np.maximum(Ps.max(axis=1) - Ps.min(axis=1), 1e-6), axis=0)
                ne = Pe.sub(Pe.min(axis=1), axis=0).div(np.maximum(Pe.max(axis=1) - Pe.min(axis=1), 1e-6), axis=0)
                f_norm = _compute_xseed_vbs_sbs(ns, ne, f"{prefix}_d{int(dim)}_norm_01", max_k=max_k)
                if not f_norm.empty:
                    frames.append(f_norm)
        else:
            f_raw = compute_portfolio_vbs_sbs(gd, f"{prefix}_d{int(dim)}_raw_mean_lr", max_k=max_k)
            if not f_raw.empty:
                frames.append(f_raw)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def analyze_p5_label_stability(
    df_p5: pd.DataFrame,
    vbs_df: pd.DataFrame,
    prefix: str = "P5",
    deltas: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20),
) -> pd.DataFrame:
    """Split-half seed agreement & margin-filtering curve for instance-level BEST labels."""
    if df_p5.empty or vbs_df.empty:
        return pd.DataFrame()
    rows = []
    for dim, gd in df_p5[df_p5["opt"] != "RS"].groupby("dim"):
        seeds = sorted(gd["seed"].unique().tolist())
        if len(seeds) < 4:
            continue
        half = len(seeds) // 2
        eval_seeds = seeds[half:]
        max_tr = half

        scope_df = vbs_df[vbs_df["scope"] == f"{prefix}_d{int(dim)}_raw_mean_lr"]
        for k in (2, 3, 4):
            k_rows = scope_df[scope_df["K"] == k]
            if k_rows.empty:
                continue
            portfolio = k_rows.iloc[0]["portfolio"].split(",")
            sub = gd[gd["opt"].isin(portfolio)]
            piv_eval = sub[sub["seed"].isin(eval_seeds)].pivot_table(index="fid", columns="opt", values="mean_lr", aggfunc="mean").dropna()
            if piv_eval.empty:
                continue
            true_winner = piv_eval.idxmin(axis=1)
            true_vbs = piv_eval.min(axis=1)

            for n_tr_seeds in range(1, max_tr + 1):
                tr_seeds = seeds[:n_tr_seeds]
                piv_tr = sub[sub["seed"].isin(tr_seeds)].pivot_table(index="fid", columns="opt", values="mean_lr", aggfunc="mean").dropna()
                common = piv_tr.index.intersection(piv_eval.index)
                if len(common) < 5:
                    continue
                P_tr = piv_tr.loc[common]
                P_ev = piv_eval.loc[common]
                tr_vals = np.sort(P_tr.to_numpy(float), axis=1)
                margins = tr_vals[:, 1] - tr_vals[:, 0]
                tr_win = P_tr.idxmin(axis=1)
                ev_win = true_winner.loc[common]
                ev_vbs = true_vbs.loc[common]
                # Eval regret when executing tr_win on held-out eval_seeds
                chosen_lr = pd.Series([P_ev.loc[fid, opt] for fid, opt in tr_win.items()], index=common)

                for delta in deltas:
                    keep = margins >= delta
                    n_keep = int(keep.sum())
                    if n_keep < 3:
                        continue
                    agree = float((tr_win[keep] == ev_win[keep]).mean())
                    gap = float((chosen_lr[keep] - ev_vbs[keep]).mean())
                    rows.append({
                        "dim": int(dim),
                        "K": k,
                        "portfolio": ",".join(portfolio),
                        "train_seeds": n_tr_seeds,
                        "eval_seeds": len(eval_seeds),
                        "margin_delta": delta,
                        "n_kept": n_keep,
                        "pct_kept": round(100.0 * n_keep / len(common), 1),
                        "split_half_agreement": round(agree, 3),
                        "eval_regret_gap_to_oracle": round(gap, 4),
                    })
    return pd.DataFrame(rows)


def analyze_p5_rf_selector_baseline(df_p5: pd.DataFrame, vbs_df: pd.DataFrame, prefix: str = "P5") -> pd.DataFrame:
    """Reviewer #2 Baseline: honest closed-loop regret of ELA + RF/GBDT meta-selector STRICTLY at t=n_init
    (zero free evaluations!), cross-seed unbiased (trained on sel_seeds, evaluated on held-out eval_seeds),
    using consistent global SBS and portfolio SBS.

    t=15/25/35 neutral-prefix balanced accuracy is reported ONLY as separate diagnostic columns (NOT closed-loop regret).
    """
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
        from sklearn.metrics import balanced_accuracy_score
        from sklearn.model_selection import GroupKFold
    except Exception:
        return pd.DataFrame()
    if df_p5.empty or vbs_df.empty:
        return pd.DataFrame()

    rows = []
    for dim, gd in df_p5.groupby("dim"):
        seeds = sorted(gd["seed"].unique().tolist())
        if len(seeds) < 2:
            continue
        half = len(seeds) // 2
        sel_seeds, eval_seeds = seeds[:half], seeds[half:]

        scope_df = vbs_df[vbs_df["scope"] == f"{prefix}_d{int(dim)}_raw_mean_lr"]
        if scope_df.empty:
            continue

        # Cross-seed full non-RS tables for consistent global SBS
        non_rs = gd[gd["opt"] != "RS"]
        P_all_sel = non_rs[non_rs["seed"].isin(sel_seeds)].pivot_table(index="fid", columns="opt", values="mean_lr", aggfunc="mean").dropna()
        P_all_eval = non_rs[non_rs["seed"].isin(eval_seeds)].pivot_table(index="fid", columns="opt", values="mean_lr", aggfunc="mean").dropna()

        # Neutral-prefix features per seed split (RS if available, else first opt)
        rs_g = gd[gd["opt"] == "RS"]
        feat_src = rs_g if not rs_g.empty else gd
        feat_sel = feat_src[feat_src["seed"] == sel_seeds[0]].groupby("fid").first()
        feat_eval = feat_src[feat_src["seed"] == eval_seeds[0]].groupby("fid").first()

        for k in (2, 3, 4):
            k_rows = scope_df[scope_df["K"] == k]
            if k_rows.empty:
                continue
            portfolio = k_rows.iloc[0]["portfolio"].split(",")
            common = P_all_sel.index.intersection(P_all_eval.index).intersection(feat_sel.index).intersection(feat_eval.index)
            if len(common) < 10:
                continue

            Ps_all = P_all_sel.loc[common]
            Pe_all = P_all_eval.loc[common]
            Ps = Ps_all[portfolio]
            Pe = Pe_all[portfolio]
            Fs = feat_sel.loc[common]
            Fe = feat_eval.loc[common]

            y_sel = Ps.idxmin(axis=1).to_numpy()
            y_eval = Pe.idxmin(axis=1).to_numpy()
            if len(set(y_sel)) < 2:
                continue
            fids = np.asarray(common)
            fams = Fs["family"].to_numpy()
            n_splits = min(5, len(common))
            gkf = GroupKFold(n_splits=n_splits)

            # Consistent cross-seed benchmarks on the exact same instances & eval_seeds
            global_sbs_opt = str(Ps_all.mean(axis=0).idxmin())
            global_sbs_lr = float(Pe_all[global_sbs_opt].mean())
            port_sbs_opt = str(Ps.mean(axis=0).idxmin())
            port_sbs_lr = float(Pe[port_sbs_opt].mean())
            xseed_vbs_lr = float(np.mean([Pe.iloc[i][y_sel[i]] for i in range(len(Pe))]))

            # Out-of-fold Family-Oracle (fit family winner on train fold sel_seeds, score on test fold eval_seeds)
            fam_preds = np.empty_like(y_sel)
            for tr, te in gkf.split(fids, y_sel, fids):
                tr_p = Ps.iloc[tr].copy()
                tr_p["_fam"] = fams[tr]
                fam_best = tr_p.groupby("_fam")[portfolio].mean().idxmin(axis=1).to_dict()
                fallback_o = str(Ps.iloc[tr].mean(axis=0).idxmin())
                fam_preds[te] = [fam_best.get(fm, fallback_o) for fm in fams[te]]
            fam_lr = float(np.mean([Pe.iloc[i][fam_preds[i]] for i in range(len(Pe))]))
            fam_bal = float(balanced_accuracy_score(y_eval, fam_preds))

            # Closed-loop tabular selector STRICTLY at t = n_init (trained on sel_seeds, evaluated on eval_seeds)
            X_tr_init = np.vstack([np.asarray(v, float) for v in Fs["init_feats"]])
            X_te_init = np.vstack([np.asarray(v, float) for v in Fe["init_feats"]])

            for clf_name, clf_factory in [
                ("RF", lambda: RandomForestClassifier(n_estimators=100, max_depth=6, random_state=0)),
                ("GBDT", lambda: HistGradientBoostingClassifier(max_depth=4, max_iter=80, random_state=0)),
            ]:
                preds = np.empty_like(y_sel)
                for tr, te in gkf.split(X_tr_init, y_sel, fids):
                    if len(set(y_sel[tr])) < 2:
                        preds[te] = y_sel[tr][0]
                        continue
                    clf = clf_factory()
                    clf.fit(X_tr_init[tr], y_sel[tr])
                    preds[te] = clf.predict(X_te_init[te])
                sel_lr = float(np.mean([Pe.iloc[i][preds[i]] for i in range(len(Pe))]))
                bal_init = float(balanced_accuracy_score(y_eval, preds))

                # Diagnostic-only neutral-prefix classification accuracy at t=15/25/35 (NOT closed-loop regret!)
                diag_accs = {}
                for fcol, dkey in [("t15_feats", "diag_bal_acc_t15"), ("t25_feats", "diag_bal_acc_t25"), ("t35_feats", "diag_bal_acc_t35")]:
                    if fcol not in Fs.columns or fcol not in Fe.columns:
                        diag_accs[dkey] = np.nan
                        continue
                    X_d_tr = np.vstack([np.asarray(v, float) for v in Fs[fcol]])
                    X_d_te = np.vstack([np.asarray(v, float) for v in Fe[fcol]])
                    dp = np.empty_like(y_sel)
                    for tr, te in gkf.split(X_d_tr, y_sel, fids):
                        if len(set(y_sel[tr])) < 2:
                            dp[te] = y_sel[tr][0]
                            continue
                        clf = clf_factory()
                        clf.fit(X_d_tr[tr], y_sel[tr])
                        dp[te] = clf.predict(X_d_te[te])
                    diag_accs[dkey] = round(float(balanced_accuracy_score(y_eval, dp)), 3)

                gain_denom = global_sbs_lr - xseed_vbs_lr
                pct_sel = round(100.0 * (global_sbs_lr - sel_lr) / gain_denom, 1) if gain_denom > 1e-4 else np.nan
                pct_fam = round(100.0 * (global_sbs_lr - fam_lr) / gain_denom, 1) if gain_denom > 1e-4 else np.nan
                rows.append({
                    "dim": int(dim),
                    "K": k,
                    "portfolio": ",".join(portfolio),
                    "n_funcs": len(Pe),
                    "stage": "t=n_init",
                    "model": clf_name,
                    "bal_acc": round(bal_init, 3),
                    "selector_mean_lr": round(sel_lr, 4),
                    "global_SBS_opt": global_sbs_opt,
                    "global_SBS_mean_lr": round(global_sbs_lr, 4),
                    "portfolio_SBS_opt": port_sbs_opt,
                    "portfolio_SBS_mean_lr": round(port_sbs_lr, 4),
                    "family_oracle_mean_lr": round(fam_lr, 4),
                    "family_oracle_bal_acc": round(fam_bal, 3),
                    "xseed_VBS_mean_lr": round(xseed_vbs_lr, 4),
                    "pct_xseed_VBS_gain_captured": pct_sel,
                    "family_oracle_pct_VBS_gain": pct_fam,
                    "gap_to_xseed_VBS": round(sel_lr - xseed_vbs_lr, 4),
                    **diag_accs,
                })
    return pd.DataFrame(rows)


def analyze_p6_snap_and_cost(df_p6: pd.DataFrame) -> pd.DataFrame:
    """Paired Q=1000 snapping loss (snap - cont) + Barnard 312-core Stage-1 cost projections."""
    if df_p6.empty:
        return pd.DataFrame()
    rows = []
    for (dim, budget, opt), g in df_p6.groupby(["dim", "budget", "opt"]):
        piv = g.pivot_table(index=["fid", "seed"], columns="snap_grid", values="mean_lr").dropna()
        if True not in piv.columns or False not in piv.columns:
            continue
        d = (piv[True] - piv[False]).groupby(level=0).mean()
        lo, hi = boot_ci(d) if len(d) >= 2 else (float(d.mean()), float(d.mean()))
        snap_g = g[g["snap_grid"] == True]  # noqa: E712
        ms_mean = float(snap_g["elapsed_ms"].mean())
        # Stage 1 (120K funcs x 2 seeds = 240K trajs; x 3 seeds = 360K trajs) on Barnard 312 cores
        wall_240k = (240_000 * ms_mean / 1000.0) / 3600.0 / 312.0
        wall_360k = (360_000 * ms_mean / 1000.0) / 3600.0 / 312.0
        rows.append({
            "dim": int(dim), "budget": int(budget), "opt": opt, "n_funcs": len(d),
            "snap_minus_cont_mean_lr": round(float(d.mean()), 4),
            "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
            "sig_snap_loss": bool(float(d.mean()) > 0.05 and float(lo) > 0.0),
            "ms_per_traj_mean": round(ms_mean, 1),
            "repeat_rate": round(float(snap_g["repeat_rate"].mean()), 4),
            "below_lo_rate": round(float(snap_g["below_lo"].mean()), 4),
            "barnard_312c_h_240k": round(wall_240k, 2),
            "barnard_312c_h_360k": round(wall_360k, 2),
        })
    return pd.DataFrame(rows)


def analyze_p7_gen_dominance(df_p7g: pd.DataFrame) -> pd.DataFrame:
    """P7_gen dominance table with paired bootstrap CIs for BOBYQA & NM vs GP_YJ_LOGEI and TURBO."""
    if df_p7g.empty:
        return pd.DataFrame()
    # Exclude BOBYQA_1E4 control from primary winner selection so BOBYQA (2e-3) is evaluated cleanly against GP/TURBO/NM
    core = df_p7g[df_p7g["opt"] != "BOBYQA_1E4"]
    dom = _dominance_rows(core, ["dim", "suite", "family"])
    if dom.empty:
        return dom

    extra_rows = []
    for (dim, suite, family), g in df_p7g.groupby(["dim", "suite", "family"]):
        piv = g.pivot_table(index="fid", columns="opt", values="mean_lr", aggfunc="mean").dropna()
        rec = {"dim": int(dim), "suite": suite, "family": family}
        bo_cols = [c for c in ("GP_YJ_LOGEI", "GP_LOGEI", "TURBO") if c in piv.columns]
        loc_cols = [c for c in ("BOBYQA", "NM") if c in piv.columns]
        if "BOBYQA" in piv.columns and "GP_YJ_LOGEI" in piv.columns and len(piv) >= 2:
            d_bg = piv["GP_YJ_LOGEI"] - piv["BOBYQA"]
            lo, hi = boot_ci(d_bg)
            rec.update({"bobyqa_vs_gp_yj": round(float(d_bg.mean()), 4), "bobyqa_ci_lo": round(float(lo), 4), "bobyqa_ci_hi": round(float(hi), 4)})
        if "NM" in piv.columns and "GP_YJ_LOGEI" in piv.columns and len(piv) >= 2:
            d_ng = piv["GP_YJ_LOGEI"] - piv["NM"]
            lo, hi = boot_ci(d_ng)
            rec.update({"nm_vs_gp_yj": round(float(d_ng.mean()), 4), "nm_ci_lo": round(float(lo), 4), "nm_ci_hi": round(float(hi), 4)})
        if "BOBYQA" in piv.columns and "NM" in piv.columns and len(piv) >= 2:
            d_bn = piv["NM"] - piv["BOBYQA"]  # >0 = BOBYQA beats NM; <0 = NM beats BOBYQA
            rec["bobyqa_vs_nm"] = round(float(d_bn.mean()), 4)
        if bo_cols and loc_cols and len(piv) >= 2:
            best_bo = str(piv[bo_cols].mean().idxmin())
            best_loc = str(piv[loc_cols].mean().idxmin())
            d_lb = piv[best_bo] - piv[best_loc]
            lo, hi = boot_ci(d_lb)
            rec.update({
                "best_bo": best_bo,
                "best_local": best_loc,
                "local_vs_bo_lead": round(float(d_lb.mean()), 4),
                "local_vs_bo_ci_lo": round(float(lo), 4),
                "local_vs_bo_ci_hi": round(float(hi), 4),
                "sig_regime": "LOCAL" if lo > 0 else ("BO" if hi < 0 else "TIE"),
            })
        if "BOBYQA_1E4" in piv.columns:
            rec["lr_BOBYQA_1E4"] = round(float(piv["BOBYQA_1E4"].mean()), 4)
        extra_rows.append(rec)
    extra_df = pd.DataFrame(extra_rows)
    return dom.merge(extra_df, on=["dim", "suite", "family"], how="left")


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

    # ------------------------------------------------------------------------------ Probe v2 (P1 - P6) Sections
    ela_df = load_ela_ref_df(in_dir)
    md_v2: list[str] = []
    df_p1 = df[df["probe"] == "P1"]
    if not df_p1.empty:
        dom_p1 = _dominance_rows(df_p1, ["dim", "suite", "family"])
        dom_p1.to_csv(out_dir / "dominance_P1_bbob24.csv", index=False)
        mm_p1 = analyze_p1_multimetric(df_p1, by_subgroup=False)
        mm_p1.to_csv(out_dir / "P1_gp_vs_local_metrics.csv", index=False)
        sub_p1 = analyze_p1_multimetric(df_p1, by_subgroup=True)
        sub_p1.to_csv(out_dir / "P1_subgroups.csv", index=False)
        md_v2.append("## P1 — Strong GP vs. Strong Local Search (All 24 Official BBOB + Custom, 1 Row per Family)")
        if not mm_p1.empty and "sig_regime" in mm_p1.columns:
            for d_val, dg in mm_p1.groupby("dim"):
                reg_cnt = dg["sig_regime"].value_counts().to_dict()
                md_v2.append(f"- **d={int(d_val)} Significant Regimes (1 per family, 95% CI):** `{reg_cnt}`")
            cols = [c for c in ["dim", "suite", "family", "winner_mean_lr", "winner_final_lr", "winner_auc_floor3",
                                "winner_norm_rank", "best_strong_gp", "best_local", "local_lead_vs_strong_gp",
                                "ci_lo", "ci_hi", "sig_regime"] if c in mm_p1.columns]
            md_v2.append("\n```\n" + mm_p1[cols].to_string(index=False) + "\n```\n")

    df_p2 = df[df["probe"] == "P2"]
    if not df_p2.empty:
        dom_p2 = _dominance_rows(df_p2, ["dim", "suite", "family"])
        dom_p2.to_csv(out_dir / "generators_P2_dominance.csv", index=False)
        cov_p2 = analyze_p2_ela_coverage(ela_df)
        if not cov_p2.empty:
            cov_p2.to_csv(out_dir / "generators_P2_ela_coverage.csv", index=False)
        md_v2.append("## P2 — BBOB-Disjoint Procedural Generators & BBOB ELA Coverage Audit")
        cols = ["dim", "suite", "family", "winner", "winner_mean_lr", "runner_up", "lead_vs_2nd", "sig_winner", "lead_vs_RS", "below_lo_rate"]
        md_v2.append("\n```\n" + dom_p2[cols].to_string(index=False) + "\n```\n")
        if not cov_p2.empty:
            n_warn = int(cov_p2["leakage_warning"].sum()) if "leakage_warning" in cov_p2.columns else 0
            md_v2.append(f"- **ELA near-clone leakage warnings:** `{n_warn} / {len(cov_p2)}`")
            md_v2.append("### BBOB-24 Ground-Truth ELA Feature-Space Coverage\n```\n" + cov_p2.to_string(index=False) + "\n```\n")

    df_p3 = df[df["probe"] == "P3"]
    if not df_p3.empty:
        dom_p3 = _dominance_rows(df_p3, ["dim", "budget", "family"])
        dom_p3.to_csv(out_dir / "scaling_P3.csv", index=False)
        hv_p3 = analyze_p3_hvarfner(df_p3)
        if not hv_p3.empty:
            hv_p3.to_csv(out_dir / "hvarfner_ablation_P3.csv", index=False)
        md_v2.append("## P3 — Dimensionality × Budget Scaling & Hvarfner GP Prior Ablation")
        summ3 = dom_p3.groupby(["dim", "budget"]).agg(
            median_lead_vs_RS=("lead_vs_RS", "median"),
            max_below_lo=("below_lo_rate", "max"),
            approx_tokens=("approx_tokens", "median"),
        )
        md_v2.append("\n```\n" + summ3.round(3).to_string() + "\n```\n")
        if not hv_p3.empty:
            md_v2.append("### Hvarfner sqrt(d) Prior Ablation (`GP_LOGEI - GP_LOGEI_FLAT`)\n```\n" + hv_p3.to_string(index=False) + "\n```\n")

    df_p4 = df[df["probe"] == "P4"]
    if not df_p4.empty:
        dom_p4 = _dominance_rows(df_p4, ["dim", "family", "noise_label"])
        mis = df_p4.groupby(["dim", "family", "noise_label"])["incumbent_mismatch"].mean().reset_index()
        dom_p4 = dom_p4.merge(mis, on=["dim", "family", "noise_label"], how="left")
        dom_p4.to_csv(out_dir / "noise_P4.csv", index=False)
        md_v2.append("## P4 — Fine-Grained Noise Crossovers & `log_tokens` Incumbent-Jitter Audit")
        piv_p4 = dom_p4.pivot_table(index=["dim", "family"], columns="noise_label", values="winner", aggfunc="first")
        md_v2.append("\n```\n" + piv_p4.to_string() + "\n```\n")
        mis_piv = dom_p4.pivot_table(index="dim", columns="noise_label", values="incumbent_mismatch", aggfunc="mean").round(3)
        md_v2.append("### Mean `incumbent_mismatch` Rate by Noise Level\n```\n" + mis_piv.to_string() + "\n```\n")

    df_p5 = df[df["probe"] == "P5"]
    if not df_p5.empty:
        vbs_p5 = compute_portfolio_vbs_sbs_multimetric(df_p5, max_k=6)
        if not vbs_p5.empty:
            vbs_p5.to_csv(out_dir / "portfolio_P5_vbs_sbs.csv", index=False)
        stab_p5 = analyze_p5_label_stability(df_p5, vbs_p5)
        if not stab_p5.empty:
            stab_p5.to_csv(out_dir / "label_stability_P5.csv", index=False)
        rf_p5 = analyze_p5_rf_selector_baseline(df_p5, vbs_p5)
        if not rf_p5.empty:
            rf_p5.to_csv(out_dir / "rf_selector_baseline_P5.csv", index=False)
        md_v2.append("## P5 — Multi-Metric Portfolio Pruning, Instance Label Stability & Tabular RF/GBDT Baseline")
        if not vbs_p5.empty:
            cols_v = ["scope", "K", "portfolio", "SBS_opt", "VBS_gain_over_SBS", "pct_of_full_VBS_gain", "winner_entropy_bits"]
            md_v2.append("\n### VBS-SBS Frontier\n```\n" + vbs_p5[cols_v].to_string(index=False) + "\n```\n")
        if not stab_p5.empty:
            md_v2.append("\n### Instance-Level `BEST` Seed-Split Stability\n```\n" + stab_p5.to_string(index=False) + "\n```\n")
        if not rf_p5.empty:
            md_v2.append("\n### Reviewer #2 Tabular Meta-Selector Regret Baseline\n```\n" + rf_p5.to_string(index=False) + "\n```\n")

    df_p6 = df[df["probe"] == "P6"]
    if not df_p6.empty:
        snap_p6 = analyze_p6_snap_and_cost(df_p6)
        if not snap_p6.empty:
            snap_p6.to_csv(out_dir / "cost_snap_P6.csv", index=False)
            md_v2.append("## P6 — Q=1000 Snapping Loss & Stage-1 Barnard Cost Projections")
            md_v2.append("\n```\n" + snap_p6.to_string(index=False) + "\n```\n")

    if md_v2:
        header_v2 = [
            "# Probe v2 Decision Report (`P1–P6`)",
            f"- **Source:** `{in_dir}`",
            f"- **Total trajectories analyzed:** `{len(df):,}` across probes `{sorted(df['probe'].unique().tolist())}`",
            "",
        ]
        (out_dir / "summary_report_v2.md").write_text("\n".join(header_v2 + md_v2) + "\n")
        md.extend(["---", ""] + md_v2)

    # ------------------------------------------------------------------------------ Probe P7 Sections
    md_p7: list[str] = []
    df_p7g = df[df["probe"] == "P7_gen"]
    ela_p7_df = load_ela_ref_df(in_dir, filename="probe_P7_ela_ref.jsonl")
    if not df_p7g.empty:
        dom_p7 = analyze_p7_gen_dominance(df_p7g)
        dom_p7.to_csv(out_dir / "dominance_P7_gen.csv", index=False)
        md_p7.append("## P7_gen — New BOBYQA/NM Generators & High-D GP Lengthscale Fix")
        show_cols = [c for c in [
            "dim", "family", "n_funcs", "winner", "winner_mean_lr", "runner_up", "lead_vs_2nd", "sig_winner",
            "lead_vs_RS", "below_lo_rate", "best_local", "best_bo", "local_vs_bo_lead", "sig_regime",
        ] if c in dom_p7.columns]
        md_p7.append("\n```\n" + dom_p7[show_cols].to_string(index=False) + "\n```\n")
        if not ela_p7_df.empty:
            cov_p7 = analyze_p2_ela_coverage(ela_p7_df)
            if not cov_p7.empty:
                cov_p7.to_csv(out_dir / "ela_coverage_P7.csv", index=False)
                n_warn = int(cov_p7["leakage_warning"].sum()) if "leakage_warning" in cov_p7.columns else 0
                md_p7.append(f"### P7 BBOB-24 ELA Coverage & Leakage Audit\n- **ELA near-clone leakage warnings:** `{n_warn} / {len(cov_p7)}`")
                md_p7.append("\n```\n" + cov_p7.to_string(index=False) + "\n```\n")

    df_p7s = df[df["probe"] == "P7_snap"]
    if not df_p7s.empty:
        snap_p7 = analyze_p6_snap_and_cost(df_p7s)
        if not snap_p7.empty:
            snap_p7.to_csv(out_dir / "bobyqa_snap_P7.csv", index=False)
            md_p7.append("## P7_snap — BOBYQA `rhoend=2e-3` vs `BOBYQA_1E4` (`1e-4`) Grid-Snapping Audit")
            md_p7.append("\n```\n" + snap_p7.to_string(index=False) + "\n```\n")

    df_p7b = df[df["probe"] == "P7_bal"]
    if not df_p7b.empty:
        vbs_p7 = compute_portfolio_vbs_sbs_multimetric(df_p7b, max_k=4, prefix="P7")
        if not vbs_p7.empty:
            vbs_p7.to_csv(out_dir / "portfolio_P7_vbs_sbs.csv", index=False)
        stab_p7 = analyze_p5_label_stability(df_p7b, vbs_p7, prefix="P7", deltas=(0.0, 0.05, 0.10, 0.15, 0.20))
        if not stab_p7.empty:
            stab_p7.to_csv(out_dir / "label_stability_P7.csv", index=False)
        rf_p7 = analyze_p5_rf_selector_baseline(df_p7b, vbs_p7, prefix="P7")
        if not rf_p7.empty:
            rf_p7.to_csv(out_dir / "rf_selector_baseline_P7.csv", index=False)
        md_p7.append("## P7_bal — Rebalanced Stage-1 Corpus Dry-Run (Cross-Seed VBS-SBS, Stability & RF/GBDT)")
        if not vbs_p7.empty:
            cols_v = ["scope", "K", "portfolio", "SBS_opt", "VBS_gain_over_SBS", "pct_of_full_VBS_gain", "winner_entropy_bits", "loo_marginal_drop"]
            md_p7.append("\n### Cross-Seed VBS-SBS Frontier\n```\n" + vbs_p7[cols_v].to_string(index=False) + "\n```\n")
        if not stab_p7.empty:
            md_p7.append("\n### Instance-Level `BEST` Seed-Split Stability\n```\n" + stab_p7.to_string(index=False) + "\n```\n")
        if not rf_p7.empty:
            md_p7.append("\n### Reviewer #2 Tabular Meta-Selector Baseline (`t=n_init`)\n```\n" + rf_p7.to_string(index=False) + "\n```\n")

    if md_p7:
        header_p7 = [
            "# Probe P7 Decision Report (New BOBYQA/NM Generators & Rebalanced Stage-1 Pool)",
            f"- **Source:** `{in_dir}`",
            f"- **Total trajectories analyzed:** `{len(df):,}` across probes `{sorted(df['probe'].unique().tolist())}`",
            "",
        ]
        (out_dir / "summary_report_P7.md").write_text("\n".join(header_p7 + md_p7) + "\n")
        md.extend(["---", ""] + md_p7)

    report_path = out_dir / "summary_report.md"
    report_path.write_text("\n".join(md) + "\n")
    print(f"Wrote analysis report to {report_path}")


if __name__ == "__main__":
    main()
