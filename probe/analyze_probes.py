"""Decision Engine for Probe P7 (Stage-1 generator dominance, BBOB-24 ELA leakage, snapping, VBS-SBS & RF/GBDT audit)."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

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
    if "below_lo" not in df.columns:
        df["below_lo"] = False
    return df


def load_ela_ref_df(in_dir: Path, filename: str = "probe_P7_ela_ref.jsonl") -> pd.DataFrame:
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
            "below_lo_rate": round(float(g["below_lo"].mean()), 4),
            "approx_tokens": int(g["approx_tokens"].median()),
        })
        for opt in means.index:
            row[f"lr_{opt}"] = round(float(means[opt]), 4)
        out.append(row)
    return pd.DataFrame(out)


def compute_cost_table(df: pd.DataFrame) -> pd.DataFrame:
    cost_rows = []
    for (dim, budget, opt), g in df.groupby(["dim", "budget", "opt"]):
        ms_mean = float(g["elapsed_ms"].mean())
        ms_p95 = float(np.percentile(g["elapsed_ms"], 95.0))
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
    return pd.DataFrame(cost_rows)


def analyze_ela_coverage(ela_df: pd.DataFrame) -> pd.DataFrame:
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

        proc_centroids = {pf: Z_proc[proc_fams == pf].mean(axis=0) for pf in sorted(set(proc_fams))}
        for fam, fg in bbob_g.groupby("family"):
            idx = fg.index.to_numpy()
            Zf = Z_bbob[idx]
            dists = np.linalg.norm(Zf[:, None, :] - Z_proc[None, :, :], axis=-1)
            nn_idx = np.argmin(dists, axis=1)
            nn_d = dists[np.arange(len(Zf)), nn_idx]
            top_proc = str(pd.Series(proc_fams[nn_idx]).value_counts().index[0])
            d_bbob = np.linalg.norm(Zf[:, None, :] - Z_bbob[None, :, :], axis=-1)
            for r_i, orig_i in enumerate(idx):
                d_bbob[r_i, orig_i] = np.inf
            within_nn = float(np.min(d_bbob, axis=1).mean())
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


def _compute_xseed_vbs_sbs(P_sel: pd.DataFrame, P_eval: pd.DataFrame, tag: str, max_k: int = 4) -> pd.DataFrame:
    """Unbiased cross-seed VBS-SBS frontier: select on P_sel, score regrets and LOO drops on independent P_eval."""
    common = P_sel.index.intersection(P_eval.index)
    opts = sorted(set(P_sel.columns) & set(P_eval.columns))
    if len(common) < 2 or len(opts) < 2:
        return pd.DataFrame()
    Ps = P_sel.loc[common, opts]
    Pe = P_eval.loc[common, opts]

    global_sbs_opt = str(Ps.mean(axis=0).idxmin())
    global_sbs_eval = float(Pe[global_sbs_opt].mean())
    w_full = Ps.idxmin(axis=1)
    full_xseed_vbs = float(np.mean([Pe.loc[fid, opt] for fid, opt in w_full.items()]))

    rows = []
    for k in range(2, min(max_k, len(opts)) + 1):
        best_combo, best_sel_vbs = None, float("inf")
        if math.comb(len(opts), k) <= 500:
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


def compute_portfolio_vbs_sbs_multimetric(df_bal: pd.DataFrame, max_k: int = 4, prefix: str = "P7") -> pd.DataFrame:
    """Unbiased cross-seed VBS-SBS frontier under BOTH raw mean_lr and per-function [0, 1] normalized regret."""
    frames = []
    sub = df_bal[df_bal["opt"] != "RS"]
    for dim, gd in sub.groupby("dim"):
        seeds = sorted(gd["seed"].unique().tolist())
        if len(seeds) < 2:
            continue
        half = len(seeds) // 2
        sel_seeds, eval_seeds = seeds[:half], seeds[half:]
        P_sel = gd[gd["seed"].isin(sel_seeds)].pivot_table(index="fid", columns="opt", values="mean_lr", aggfunc="mean").dropna()
        P_eval = gd[gd["seed"].isin(eval_seeds)].pivot_table(index="fid", columns="opt", values="mean_lr", aggfunc="mean").dropna()
        f_raw = _compute_xseed_vbs_sbs(P_sel, P_eval, f"{prefix}_d{int(dim)}_raw_mean_lr", max_k=max_k)
        if not f_raw.empty:
            frames.append(f_raw)
        common = P_sel.index.intersection(P_eval.index)
        if len(common) >= 2 and P_sel.shape[1] >= 2:
            Ps = P_sel.loc[common]
            Pe = P_eval.loc[common]
            ns = Ps.sub(Ps.min(axis=1), axis=0).div(np.maximum(Ps.max(axis=1) - Ps.min(axis=1), 1e-6), axis=0)
            ne = Pe.sub(Pe.min(axis=1), axis=0).div(np.maximum(Pe.max(axis=1) - Pe.min(axis=1), 1e-6), axis=0)
            f_norm = _compute_xseed_vbs_sbs(ns, ne, f"{prefix}_d{int(dim)}_norm_01", max_k=max_k)
            if not f_norm.empty:
                frames.append(f_norm)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def analyze_label_stability(
    df_bal: pd.DataFrame,
    vbs_df: pd.DataFrame,
    prefix: str = "P7",
    deltas: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20),
) -> pd.DataFrame:
    """Split-half seed agreement & margin-filtering curve for instance-level BEST labels."""
    if df_bal.empty or vbs_df.empty:
        return pd.DataFrame()
    rows = []
    for dim, gd in df_bal[df_bal["opt"] != "RS"].groupby("dim"):
        seeds = sorted(gd["seed"].unique().tolist())
        if len(seeds) < 4:
            continue
        half = len(seeds) // 2
        eval_seeds = seeds[half:]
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
            for n_tr_seeds in range(1, half + 1):
                piv_tr = sub[sub["seed"].isin(seeds[:n_tr_seeds])].pivot_table(index="fid", columns="opt", values="mean_lr", aggfunc="mean").dropna()
                common = piv_tr.index.intersection(piv_eval.index)
                if len(common) < 5:
                    continue
                P_tr, P_ev = piv_tr.loc[common], piv_eval.loc[common]
                tr_vals = np.sort(P_tr.to_numpy(float), axis=1)
                margins = tr_vals[:, 1] - tr_vals[:, 0]
                tr_win = P_tr.idxmin(axis=1)
                ev_win = true_winner.loc[common]
                ev_vbs = true_vbs.loc[common]
                chosen_lr = pd.Series([P_ev.loc[fid, opt] for fid, opt in tr_win.items()], index=common)
                for delta in deltas:
                    keep = margins >= delta
                    n_keep = int(keep.sum())
                    if n_keep < 3:
                        continue
                    rows.append({
                        "dim": int(dim),
                        "K": k,
                        "portfolio": ",".join(portfolio),
                        "train_seeds": n_tr_seeds,
                        "eval_seeds": len(eval_seeds),
                        "margin_delta": delta,
                        "n_kept": n_keep,
                        "pct_kept": round(100.0 * n_keep / len(common), 1),
                        "split_half_agreement": round(float((tr_win[keep] == ev_win[keep]).mean()), 3),
                        "eval_regret_gap_to_oracle": round(float((chosen_lr[keep] - ev_vbs[keep]).mean()), 4),
                    })
    return pd.DataFrame(rows)


def analyze_rf_selector_baseline(df_bal: pd.DataFrame, vbs_df: pd.DataFrame, prefix: str = "P7") -> pd.DataFrame:
    """Honest closed-loop regret of ELA + RF/GBDT meta-selector strictly at t=n_init (cross-seed unbiased)."""
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
        from sklearn.metrics import balanced_accuracy_score
        from sklearn.model_selection import GroupKFold
    except Exception:
        return pd.DataFrame()
    if df_bal.empty or vbs_df.empty:
        return pd.DataFrame()

    rows = []
    for dim, gd in df_bal.groupby("dim"):
        seeds = sorted(gd["seed"].unique().tolist())
        if len(seeds) < 2:
            continue
        half = len(seeds) // 2
        sel_seeds, eval_seeds = seeds[:half], seeds[half:]
        scope_df = vbs_df[vbs_df["scope"] == f"{prefix}_d{int(dim)}_raw_mean_lr"]
        if scope_df.empty:
            continue

        non_rs = gd[gd["opt"] != "RS"]
        P_all_sel = non_rs[non_rs["seed"].isin(sel_seeds)].pivot_table(index="fid", columns="opt", values="mean_lr", aggfunc="mean").dropna()
        P_all_eval = non_rs[non_rs["seed"].isin(eval_seeds)].pivot_table(index="fid", columns="opt", values="mean_lr", aggfunc="mean").dropna()
        feat_src = gd[gd["opt"] == "RS"]
        if feat_src.empty:
            feat_src = gd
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

            Ps_all, Pe_all = P_all_sel.loc[common], P_all_eval.loc[common]
            Ps, Pe = Ps_all[portfolio], Pe_all[portfolio]
            Fs, Fe = feat_sel.loc[common], feat_eval.loc[common]
            y_sel, y_eval = Ps.idxmin(axis=1).to_numpy(), Pe.idxmin(axis=1).to_numpy()
            if len(set(y_sel)) < 2:
                continue
            fids = np.asarray(common)
            fams = Fs["family"].to_numpy()
            gkf = GroupKFold(n_splits=min(5, len(common)))

            global_sbs_opt = str(Ps_all.mean(axis=0).idxmin())
            global_sbs_lr = float(Pe_all[global_sbs_opt].mean())
            port_sbs_opt = str(Ps.mean(axis=0).idxmin())
            port_sbs_lr = float(Pe[port_sbs_opt].mean())
            xseed_vbs_lr = float(np.mean([Pe.iloc[i][y_sel[i]] for i in range(len(Pe))]))

            fam_preds = np.empty_like(y_sel)
            for tr, te in gkf.split(fids, y_sel, fids):
                tr_p = Ps.iloc[tr].copy()
                tr_p["_fam"] = fams[tr]
                fam_best = tr_p.groupby("_fam")[portfolio].mean().idxmin(axis=1).to_dict()
                fallback_o = str(Ps.iloc[tr].mean(axis=0).idxmin())
                fam_preds[te] = [fam_best.get(fm, fallback_o) for fm in fams[te]]
            fam_lr = float(np.mean([Pe.iloc[i][fam_preds[i]] for i in range(len(Pe))]))
            fam_bal = float(balanced_accuracy_score(y_eval, fam_preds))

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
                    "dim": int(dim), "K": k, "portfolio": ",".join(portfolio),
                    "n_funcs": len(Pe), "stage": "t=n_init", "model": clf_name,
                    "bal_acc": round(bal_init, 3), "selector_mean_lr": round(sel_lr, 4),
                    "global_SBS_opt": global_sbs_opt, "global_SBS_mean_lr": round(global_sbs_lr, 4),
                    "portfolio_SBS_opt": port_sbs_opt, "portfolio_SBS_mean_lr": round(port_sbs_lr, 4),
                    "family_oracle_mean_lr": round(fam_lr, 4), "family_oracle_bal_acc": round(fam_bal, 3),
                    "xseed_VBS_mean_lr": round(xseed_vbs_lr, 4),
                    "pct_xseed_VBS_gain_captured": pct_sel, "family_oracle_pct_VBS_gain": pct_fam,
                    "gap_to_xseed_VBS": round(sel_lr - xseed_vbs_lr, 4),
                    **diag_accs,
                })
    return pd.DataFrame(rows)


def analyze_snap_and_cost(df_snap: pd.DataFrame) -> pd.DataFrame:
    """Paired Q=1000 snapping loss (snap - cont) + Barnard 312-core Stage-1 cost projections."""
    if df_snap.empty:
        return pd.DataFrame()
    rows = []
    for (dim, budget, opt), g in df_snap.groupby(["dim", "budget", "opt"]):
        piv = g.pivot_table(index=["fid", "seed"], columns="snap_grid", values="mean_lr").dropna()
        if True not in piv.columns or False not in piv.columns:
            continue
        d = (piv[True] - piv[False]).groupby(level=0).mean()
        lo, hi = boot_ci(d) if len(d) >= 2 else (float(d.mean()), float(d.mean()))
        snap_g = g[g["snap_grid"] == True]  # noqa: E712
        ms_mean = float(snap_g["elapsed_ms"].mean())
        rows.append({
            "dim": int(dim), "budget": int(budget), "opt": opt, "n_funcs": len(d),
            "snap_minus_cont_mean_lr": round(float(d.mean()), 4),
            "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
            "sig_snap_loss": bool(float(d.mean()) > 0.05 and float(lo) > 0.0),
            "ms_per_traj_mean": round(ms_mean, 1),
            "repeat_rate": round(float(snap_g["repeat_rate"].mean()), 4),
            "below_lo_rate": round(float(snap_g["below_lo"].mean()), 4),
            "barnard_312c_h_240k": round((240_000 * ms_mean / 1000.0) / 3600.0 / 312.0, 2),
            "barnard_312c_h_360k": round((360_000 * ms_mean / 1000.0) / 3600.0 / 312.0, 2),
        })
    return pd.DataFrame(rows)


def analyze_p7_gen_dominance(df_p7g: pd.DataFrame) -> pd.DataFrame:
    """P7_gen dominance table with paired bootstrap CIs for BOBYQA & NM vs GP_YJ_LOGEI and TURBO."""
    if df_p7g.empty:
        return pd.DataFrame()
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
            rec["bobyqa_vs_nm"] = round(float((piv["NM"] - piv["BOBYQA"]).mean()), 4)
        if bo_cols and loc_cols and len(piv) >= 2:
            best_bo = str(piv[bo_cols].mean().idxmin())
            best_loc = str(piv[loc_cols].mean().idxmin())
            d_lb = piv[best_bo] - piv[best_loc]
            lo, hi = boot_ci(d_lb)
            rec.update({
                "best_bo": best_bo, "best_local": best_loc,
                "local_vs_bo_lead": round(float(d_lb.mean()), 4),
                "local_vs_bo_ci_lo": round(float(lo), 4), "local_vs_bo_ci_hi": round(float(hi), 4),
                "sig_regime": "LOCAL" if lo > 0 else ("BO" if hi < 0 else "TIE"),
            })
        if "BOBYQA_1E4" in piv.columns:
            rec["lr_BOBYQA_1E4"] = round(float(piv["BOBYQA_1E4"].mean()), 4)
        extra_rows.append(rec)
    return dom.merge(pd.DataFrame(extra_rows), on=["dim", "suite", "family"], how="left")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in_dir", required=True, help="directory containing probe_*.jsonl")
    ap.add_argument("--out_dir", default=None, help="report output dir (default: <in_dir>/report)")
    a = ap.parse_args(argv)

    in_dir = Path(a.in_dir)
    out_dir = Path(a.out_dir) if a.out_dir else in_dir / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_probe_df(in_dir)

    cost_df = compute_cost_table(df)
    if not cost_df.empty:
        cost_df.to_csv(out_dir / "cost_and_tokens.csv", index=False)

    md: list[str] = [
        "# Probe P7 Decision Report (Stage-1 Generators & Rebalanced Portfolio)",
        f"- **Source:** `{in_dir}`",
        f"- **Total trajectories analyzed:** `{len(df):,}` across probes `{sorted(df['probe'].unique().tolist())}`",
        f"- **Optimizers evaluated:** `{sorted(df['opt'].unique().tolist())}`",
        "",
    ]

    df_p7g = df[df["probe"] == "P7_gen"]
    ela_p7_df = load_ela_ref_df(in_dir, filename="probe_P7_ela_ref.jsonl")
    if not df_p7g.empty:
        dom_p7 = analyze_p7_gen_dominance(df_p7g)
        dom_p7.to_csv(out_dir / "dominance_P7_gen.csv", index=False)
        md.append("## P7_gen — New BOBYQA/NM Generators & High-D GP Lengthscale Fix")
        show_cols = [c for c in [
            "dim", "family", "n_funcs", "winner", "winner_mean_lr", "runner_up", "lead_vs_2nd", "sig_winner",
            "lead_vs_RS", "below_lo_rate", "best_local", "best_bo", "local_vs_bo_lead", "sig_regime",
        ] if c in dom_p7.columns]
        md.append("\n```\n" + dom_p7[show_cols].to_string(index=False) + "\n```\n")
        if not ela_p7_df.empty:
            cov_p7 = analyze_ela_coverage(ela_p7_df)
            if not cov_p7.empty:
                cov_p7.to_csv(out_dir / "ela_coverage_P7.csv", index=False)
                n_warn = int(cov_p7["leakage_warning"].sum())
                md.append(f"### P7 BBOB-24 ELA Coverage & Leakage Audit\n- **ELA near-clone leakage warnings:** `{n_warn} / {len(cov_p7)}`")
                md.append("\n```\n" + cov_p7.to_string(index=False) + "\n```\n")

    df_p7s = df[df["probe"] == "P7_snap"]
    if not df_p7s.empty:
        snap_p7 = analyze_snap_and_cost(df_p7s)
        if not snap_p7.empty:
            snap_p7.to_csv(out_dir / "bobyqa_snap_P7.csv", index=False)
            md.append("## P7_snap — BOBYQA `rhoend=2e-3` vs `BOBYQA_1E4` (`1e-4`) Grid-Snapping Audit")
            md.append("\n```\n" + snap_p7.to_string(index=False) + "\n```\n")

    df_p7b = df[df["probe"] == "P7_bal"]
    if not df_p7b.empty:
        vbs_p7 = compute_portfolio_vbs_sbs_multimetric(df_p7b, max_k=4, prefix="P7")
        if not vbs_p7.empty:
            vbs_p7.to_csv(out_dir / "portfolio_P7_vbs_sbs.csv", index=False)
        stab_p7 = analyze_label_stability(df_p7b, vbs_p7, prefix="P7")
        if not stab_p7.empty:
            stab_p7.to_csv(out_dir / "label_stability_P7.csv", index=False)
        rf_p7 = analyze_rf_selector_baseline(df_p7b, vbs_p7, prefix="P7")
        if not rf_p7.empty:
            rf_p7.to_csv(out_dir / "rf_selector_baseline_P7.csv", index=False)
        md.append("## P7_bal — Rebalanced Stage-1 Corpus Dry-Run (Cross-Seed VBS-SBS, Stability & RF/GBDT)")
        if not vbs_p7.empty:
            cols_v = ["scope", "K", "portfolio", "SBS_opt", "VBS_gain_over_SBS", "pct_of_full_VBS_gain", "winner_entropy_bits", "loo_marginal_drop"]
            md.append("\n### Cross-Seed VBS-SBS Frontier\n```\n" + vbs_p7[cols_v].to_string(index=False) + "\n```\n")
        if not stab_p7.empty:
            md.append("\n### Instance-Level `BEST` Seed-Split Stability\n```\n" + stab_p7.to_string(index=False) + "\n```\n")
        if not rf_p7.empty:
            md.append("\n### Reviewer #2 Tabular Meta-Selector Baseline (`t=n_init`)\n```\n" + rf_p7.to_string(index=False) + "\n```\n")

    report_path = out_dir / "summary_report_P7.md"
    report_path.write_text("\n".join(md) + "\n")
    print(f"Wrote analysis report to {report_path}")


if __name__ == "__main__":
    main()
