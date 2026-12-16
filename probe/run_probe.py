"""Parallel resumable Barnard CPU runner for dataset-expansion probes (A, B, C, D, snap).

Usage:
    python -m probe.run_probe --probe A --out $WORK/probes/run1 --task 0 --n_tasks 16 --workers 8
    python -m probe.run_probe --probe A --out /tmp/probe_smoke --smoke --workers 2
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from datagen.functions import seed_of
from probe import DEFAULT_Q
from probe.landscapes import (
    BBOB_FAMILIES,
    MIXED_FAMILIES,
    PROBE_A_FAMILIES,
    PROBE_B_FAMILIES,
    PROBE_C_FAMILIES,
    PROBE_P1_FAMILIES,
    PROBE_P2_FAMILIES,
    PROBE_P3_FAMILIES,
    PROBE_P4_FAMILIES,
    PROBE_P5_FAMILIES,
    PROBE_P6_FAMILIES,
    PROBE_P7_BAL_FAMILIES,
    PROBE_P7_GEN_FAMILIES,
    ProbeFunction,
    discover_real_hpo_tasks,
    extract_ela_features,
)
from probe.optimizers import (
    PROBE_A_OPTS,
    PROBE_B_OPTS,
    PROBE_C_OPTS,
    PROBE_D_OPTS,
    PROBE_P1_OPTS,
    PROBE_P2_OPTS,
    PROBE_P3_OPTS,
    PROBE_P4_OPTS,
    PROBE_P5_OPTS,
    PROBE_P6_OPTS,
    PROBE_P7_BAL_OPTS,
    PROBE_P7_GEN_OPTS,
    SNAP_AUDIT_OPTS,
    get_backend_info,
    has_bobyqa,
    initial_design,
    run_optimizer,
    warmup_imports,
)

PROBE_BASE_IDX = 200_000  # strictly disjoint from v3/v4 corpus indices (BASE = 100_000)


def _has_ioh() -> bool:
    try:
        import ioh  # noqa: F401
        return True
    except Exception:
        return False


def extract_landscape_features(X: np.ndarray, y: np.ndarray, t: int) -> list[float]:
    """20 scale-invariant ELA landscape meta-features extracted from the first t evaluations."""
    return extract_ela_features(X, y, t=t)


def check_required_deps(probe: str, strict: bool = False) -> dict[str, str]:
    """Inspect active probe backends; fail loudly when strict=True and a required package is missing or downgraded."""
    info = get_backend_info()
    needed_bbob = probe in ("A", "B", "C", "snap", "P1", "P2", "P3", "P4", "P6", "P7_gen")
    needed_bobyqa = probe in ("P1", "P2", "P3", "P4", "P5", "P6", "P7_gen", "P7_bal")
    needed_cma = probe in ("A", "B", "C", "D", "snap", "P1", "P2", "P3", "P4", "P5", "P6")
    needed_tpe = probe in ("A", "B", "C", "D", "snap", "P1", "P2", "P3", "P4", "P5", "P6")

    missing: list[str] = []
    if needed_bbob and info["ioh"] == "missing":
        missing.append("ioh (needed for official BBOB f1..f24)")
    if needed_bobyqa and info["bobyqa"] == "missing":
        missing.append("Py-BOBYQA (needed for BOBYQA optimizer)")
    if needed_cma and info["cma"] == "numpy_fallback":
        missing.append("cma (pycma missing; would silently fall back to pure-NumPy CMA)")
    if needed_tpe and info["tpe"] == "numpy_fallback":
        missing.append("optuna (missing; would silently fall back to pure-NumPy TPE)")

    if missing:
        msg = f"Missing required probe dependencies for probe={probe}: " + "; ".join(missing)
        if strict:
            raise RuntimeError(msg + ". Install with: pip install -r requirements-probe.txt")
        print(f"[WARN] {msg}", flush=True)
    return info


def _filter_opts(opts: list[str], bobyqa_ok: bool) -> list[str]:
    return [o for o in opts if bobyqa_ok or o not in ("BOBYQA", "BOBYQA_1E4")]


def build_jobs(probe: str, smoke: bool = False) -> list[dict[str, Any]]:
    """Build deterministic list of unit jobs (one function x dim x budget x noise x snap -> all seeds x opts)."""
    has_ioh = _has_ioh()
    bobyqa_ok = has_bobyqa()
    jobs: list[dict[str, Any]] = []

    if probe == "A":
        fams = ["bbob_f15", "gp", "rosen", "tree_surrogate"] if smoke else list(PROBE_A_FAMILIES)
        if not has_ioh:
            fams = [f for f in fams if not f.startswith("bbob_f")]
        n_fn = 2 if smoke else 30
        seeds = 1 if smoke else 3
        for fam in fams:
            for j in range(n_fn):
                jobs.append({
                    "job_id": f"A|{fam}|d2|{j}",
                    "probe": "A", "family": fam, "i": PROBE_BASE_IDX + j,
                    "dim": 2, "budget": 50, "noise_mode": "none", "noise_sigma": 0.0,
                    "snap_grid": True, "seeds": seeds, "opts": list(PROBE_A_OPTS),
                })

    elif probe == "B":
        if smoke:
            fams = ["gp_rff", "rastrigin_rot"]
            grid = [(2, 50), (4, 50)]
            n_fn, seeds = 2, 1
        else:
            fams = list(PROBE_B_FAMILIES)
            if not has_ioh:
                fams = [f for f in fams if not f.startswith("bbob_f")]
            grid = [(d, b) for d in (2, 4, 6, 8, 12) for b in (50, 100)]
            n_fn, seeds = 20, 2
        for dim, budget in grid:
            for fam in fams:
                for j in range(n_fn):
                    jobs.append({
                        "job_id": f"B|{fam}|d{dim}|b{budget}|{j}",
                        "probe": "B", "family": fam, "i": PROBE_BASE_IDX + 10_000 + j,
                        "dim": dim, "budget": budget, "noise_mode": "none", "noise_sigma": 0.0,
                        "snap_grid": True, "seeds": seeds, "opts": list(PROBE_B_OPTS),
                    })
        # Extra T=200 slice on 6 core families across d in {2, 4, 8} to test BBO-Pile Limitation #3 (CMA/DE at higher T)
        if not smoke:
            t200_fams = ["gp_rff", "rosen", "ellipsoid", "rastrigin_rot", "gallagher_param", "tree_surrogate"]
            t200_opts = ["GP_WARP", "TURBO", "NM", "POWELL", "CMA", "DE", "CQR", "RF_BO", "TPE", "RS"]
            for dim in (2, 4, 8):
                for fam in t200_fams:
                    for j in range(12):
                        jobs.append({
                            "job_id": f"B|{fam}|d{dim}|b200|{j}",
                            "probe": "B", "family": fam, "i": PROBE_BASE_IDX + 20_000 + j,
                            "dim": dim, "budget": 200, "noise_mode": "none", "noise_sigma": 0.0,
                            "snap_grid": True, "seeds": 2, "opts": t200_opts,
                        })

    elif probe == "C":
        if smoke:
            fams = ["rosen", "gp_rff"]
            dims = [2]
            noises = [("none", 0.0), ("homoscedastic", 0.10)]
            n_fn, seeds = 2, 1
        else:
            fams = list(PROBE_C_FAMILIES)
            if not has_ioh:
                fams = [f for f in fams if not f.startswith("bbob_f")]
            dims = [2, 4]
            noises = [
                ("none", 0.0),
                ("homoscedastic", 0.01),
                ("homoscedastic", 0.05),
                ("homoscedastic", 0.15),
                ("hetero", 0.08),
            ]
            n_fn, seeds = 25, 3
        for dim in dims:
            for n_mode, n_sig in noises:
                for fam in fams:
                    for j in range(n_fn):
                        jobs.append({
                            "job_id": f"C|{fam}|d{dim}|{n_mode}:{n_sig}|{j}",
                            "probe": "C", "family": fam, "i": PROBE_BASE_IDX + 30_000 + j,
                            "dim": dim, "budget": 50, "noise_mode": n_mode, "noise_sigma": n_sig,
                            "snap_grid": True, "seeds": seeds, "opts": list(PROBE_C_OPTS),
                        })

    elif probe == "D":
        if smoke:
            fams = ["mixed_hpo_smooth", "mixed_hpo_tree"]
            budgets, n_fn, seeds = [50], 2, 1
        else:
            fams = list(MIXED_FAMILIES)
            budgets, n_fn, seeds = [50, 100], 30, 3
        for budget in budgets:
            for fam in fams:
                for j in range(n_fn):
                    jobs.append({
                        "job_id": f"D|{fam}|b{budget}|{j}",
                        "probe": "D", "family": fam, "i": PROBE_BASE_IDX + 40_000 + j,
                        "dim": 0, "budget": budget, "noise_mode": "none", "noise_sigma": 0.0,
                        "snap_grid": True, "seeds": seeds, "opts": list(PROBE_D_OPTS),
                    })

    elif probe == "snap":
        if smoke:
            fams, dims, n_fn, seeds = ["rosen", "rastrigin_rot"], [2], 2, 1
        else:
            fams = ["gp_rff", "rosen", "ellipsoid", "rastrigin_rot", "gallagher_param", "tree_surrogate", "bbob_f10", "bbob_f15"]
            if not has_ioh:
                fams = [f for f in fams if not f.startswith("bbob_f")]
            dims, n_fn, seeds = [2, 6], 20, 2
        for dim in dims:
            for snap_grid in (True, False):
                for fam in fams:
                    for j in range(n_fn):
                        jobs.append({
                            "job_id": f"snap|{fam}|d{dim}|s{int(snap_grid)}|{j}",
                            "probe": "snap", "family": fam, "i": PROBE_BASE_IDX + 50_000 + j,
                            "dim": dim, "budget": 50, "noise_mode": "none", "noise_sigma": 0.0,
                            "snap_grid": snap_grid, "seeds": seeds, "opts": list(SNAP_AUDIT_OPTS),
                        })

    # ---------------------------------------------------------------------------------- Probe v2 (P1 - P6)
    elif probe == "P1":
        # Strong GP (LogEI / YJ-LogEI / Rank-LogEI) vs Strong Local Search (BOBYQA / NM / POWELL / LBFGS_FD)
        # across ALL 24 official BBOB functions + 6 v4 custom families at 2D (T=50) & 4D (T=100)
        opts = _filter_opts(list(PROBE_P1_OPTS), bobyqa_ok)
        if smoke:
            fams_2d = ["bbob_f06", "bbob_f10", "bbob_f15", "gp", "rosen"]
            fams_4d = ["bbob_f10", "bbob_f15", "gp"]
            slices = [(2, 25, fams_2d, 2, 1), (4, 25, fams_4d, 2, 1)]
        else:
            fams = list(PROBE_P1_FAMILIES)
            if not has_ioh:
                fams = [f for f in fams if not f.startswith("bbob_f")]
            slices = [(2, 50, fams, 50, 3), (4, 100, fams, 30, 3)]
        for dim, budget, fams, n_fn, seeds in slices:
            if not has_ioh:
                fams = [f for f in fams if not f.startswith("bbob_f")]
            for fam in fams:
                for j in range(n_fn):
                    jobs.append({
                        "job_id": f"P1|{fam}|d{dim}|b{budget}|{j}",
                        "probe": "P1", "family": fam, "i": PROBE_BASE_IDX + 100_000 + j,
                        "dim": dim, "budget": budget, "noise_mode": "none", "noise_sigma": 0.0,
                        "snap_grid": True, "seeds": seeds, "opts": opts,
                    })

    elif probe == "P2":
        # BBOB-disjoint procedural generator diversity + like-for-like 2D RFF fidelity (gp_circ_med vs gp_rff / gp_rff_512)
        opts = _filter_opts(list(PROBE_P2_OPTS), bobyqa_ok)
        if smoke:
            fams_2d = ["gp_circ_med", "gp_rff", "mlp_prior", "valley_gen", "multibasin_gen"]
            fams_4d = ["gp_rff", "mlp_prior", "valley_gen"]
            slices = [(2, 25, fams_2d, 2, 1), (4, 25, fams_4d, 2, 1)]
        else:
            fams_2d = list(PROBE_P2_FAMILIES)
            fams_4d = [f for f in PROBE_P2_FAMILIES if f not in ("gp", "gp_circ_med", "gp_rff_512")]
            slices = [(2, 50, fams_2d, 40, 3), (4, 100, fams_4d, 25, 3)]
        for dim, budget, fams, n_fn, seeds in slices:
            for fam in fams:
                for j in range(n_fn):
                    jobs.append({
                        "job_id": f"P2|{fam}|d{dim}|b{budget}|{j}",
                        "probe": "P2", "family": fam, "i": PROBE_BASE_IDX + 110_000 + j,
                        "dim": dim, "budget": budget, "noise_mode": "none", "noise_sigma": 0.0,
                        "snap_grid": True, "seeds": seeds, "opts": opts,
                    })

    elif probe == "P3":
        # Dimensionality x Budget scaling + Hvarfner sqrt(d) GP lengthscale prior ablation
        opts = _filter_opts(list(PROBE_P3_OPTS), bobyqa_ok)
        if smoke:
            fams = ["gp_rff", "valley_gen", "bbob_f12"]
            grid = [(2, 25), (4, 25)]
            n_fn, seeds = 2, 1
        else:
            fams = list(PROBE_P3_FAMILIES)
            grid = [(2, 50), (4, 50), (4, 100), (6, 75), (6, 100), (8, 100), (8, 150)]
            n_fn, seeds = 25, 2
        if not has_ioh:
            fams = [f for f in fams if not f.startswith("bbob_f")]
        for dim, budget in grid:
            for fam in fams:
                for j in range(n_fn):
                    jobs.append({
                        "job_id": f"P3|{fam}|d{dim}|b{budget}|{j}",
                        "probe": "P3", "family": fam, "i": PROBE_BASE_IDX + 120_000 + j,
                        "dim": dim, "budget": budget, "noise_mode": "none", "noise_sigma": 0.0,
                        "snap_grid": True, "seeds": seeds, "opts": opts,
                    })

    elif probe == "P4":
        # Fine-grained noise crossovers & log_tokens noisy-incumbent stability audit
        opts = _filter_opts(list(PROBE_P4_OPTS), bobyqa_ok)
        if smoke:
            fams = ["gp_rff", "valley_gen"]
            dims = [2]
            noises = [("none", 0.0), ("homoscedastic", 0.01), ("homoscedastic", 0.15)]
            n_fn, seeds, budget = 2, 1, 25
        else:
            fams = list(PROBE_P4_FAMILIES)
            dims = [2, 4]
            noises = [
                ("none", 0.0),
                ("homoscedastic", 0.002),
                ("homoscedastic", 0.01),
                ("homoscedastic", 0.05),
                ("homoscedastic", 0.15),
                ("hetero", 0.08),
            ]
            n_fn, seeds, budget = 30, 3, 50
        if not has_ioh:
            fams = [f for f in fams if not f.startswith("bbob_f")]
        for dim in dims:
            for n_mode, n_sig in noises:
                for fam in fams:
                    for j in range(n_fn):
                        jobs.append({
                            "job_id": f"P4|{fam}|d{dim}|{n_mode}:{n_sig}|{j}",
                            "probe": "P4", "family": fam, "i": PROBE_BASE_IDX + 130_000 + j,
                            "dim": dim, "budget": budget, "noise_mode": n_mode, "noise_sigma": n_sig,
                            "snap_grid": True, "seeds": seeds, "opts": opts,
                        })

    elif probe == "P5":
        # Portfolio pruning (multi-metric VBS-SBS), 6-seed instance label stability & Reviewer-#2 ELA+RF/GBDT regret baseline
        opts = _filter_opts(list(PROBE_P5_OPTS), bobyqa_ok)
        if smoke:
            slices = [
                (2, 25, ["gp_rff", "valley_gen", "multibasin_gen"], 4, 4),
            ]
        else:
            slices = [
                (2, 50, list(PROBE_P5_FAMILIES), 200, 6),
                (4, 75, list(PROBE_P5_FAMILIES[:8]), 100, 6),
            ]
        for dim, budget, fams, n_fn, seeds in slices:
            for fam in fams:
                for j in range(n_fn):
                    jobs.append({
                        "job_id": f"P5|{fam}|d{dim}|b{budget}|{j}",
                        "probe": "P5", "family": fam, "i": PROBE_BASE_IDX + 140_000 + j,
                        "dim": dim, "budget": budget, "noise_mode": "none", "noise_sigma": 0.0,
                        "snap_grid": True, "seeds": seeds, "opts": opts,
                    })

    elif probe == "P6":
        # Q=1000 snapping loss audit (especially BOBYQA & LBFGS_FD) + teacher cost & imitability
        opts = _filter_opts(list(PROBE_P6_OPTS), bobyqa_ok)
        if smoke:
            fams = ["gp_rff", "valley_gen"]
            grid = [(2, 25)]
            n_fn, seeds = 2, 1
        else:
            fams = list(PROBE_P6_FAMILIES)
            grid = [(2, 50), (6, 100)]
            n_fn, seeds = 25, 2
        if not has_ioh:
            fams = [f for f in fams if not f.startswith("bbob_f")]
        for dim, budget in grid:
            for snap_grid in (True, False):
                for fam in fams:
                    for j in range(n_fn):
                        jobs.append({
                            "job_id": f"P6|{fam}|d{dim}|b{budget}|s{int(snap_grid)}|{j}",
                            "probe": "P6", "family": fam, "i": PROBE_BASE_IDX + 150_000 + j,
                            "dim": dim, "budget": budget, "noise_mode": "none", "noise_sigma": 0.0,
                            "snap_grid": snap_grid, "seeds": seeds, "opts": opts,
                        })

    # ---------------------------------------------------------------------------------- Probe P7 (New BOBYQA/NM Gens & Rebalanced Stage-1 Pool)
    elif probe == "P7_gen":
        # Validate 4 new BOBYQA/NM procedural generators + fixed high-d GP lengthscales + BOBYQA rhoend=2e-3 snapping
        opts = _filter_opts(list(PROBE_P7_GEN_OPTS), bobyqa_ok)
        if smoke:
            slices = [
                (2, 25, ["curved_tube_gen", "aniso_smooth_basin_gen", "polyhedral_ridge_gen", "asym_cusp_funnel_gen", "gp_rff"], 2, 1),
                (4, 25, ["curved_tube_gen", "polyhedral_ridge_gen", "gp_rff"], 2, 1),
            ]
            snap_fams = ["curved_tube_gen", "valley_gen"]
            snap_grid_cfg = [(2, 25)]
            snap_n_fn, snap_seeds = 2, 1
        else:
            slices = [
                (2, 50, list(PROBE_P7_GEN_FAMILIES), 50, 3),
                (4, 100, list(PROBE_P7_GEN_FAMILIES), 30, 3),
                (6, 100, list(PROBE_P7_GEN_FAMILIES), 25, 2),
            ]
            snap_fams = ["curved_tube_gen", "aniso_smooth_basin_gen", "valley_gen", "gp_rff", "bbob_f10", "bbob_f12"]
            if not has_ioh:
                snap_fams = [f for f in snap_fams if not f.startswith("bbob_f")]
            snap_grid_cfg = [(2, 50), (6, 100)]
            snap_n_fn, snap_seeds = 25, 2
        for dim, budget, fams, n_fn, seeds in slices:
            for fam in fams:
                for j in range(n_fn):
                    jobs.append({
                        "job_id": f"P7_gen|{fam}|d{dim}|b{budget}|{j}",
                        "probe": "P7_gen", "family": fam, "i": PROBE_BASE_IDX + 160_000 + j,
                        "dim": dim, "budget": budget, "noise_mode": "none", "noise_sigma": 0.0,
                        "snap_grid": True, "seeds": seeds, "opts": opts,
                    })
        snap_opts = _filter_opts(["BOBYQA", "BOBYQA_1E4"], bobyqa_ok)
        if snap_opts:
            for dim, budget in snap_grid_cfg:
                for snap_grid in (True, False):
                    for fam in snap_fams:
                        for j in range(snap_n_fn):
                            jobs.append({
                                "job_id": f"P7_snap|{fam}|d{dim}|b{budget}|s{int(snap_grid)}|{j}",
                                "probe": "P7_snap", "family": fam, "i": PROBE_BASE_IDX + 165_000 + j,
                                "dim": dim, "budget": budget, "noise_mode": "none", "noise_sigma": 0.0,
                                "snap_grid": snap_grid, "seeds": snap_seeds, "opts": snap_opts,
                            })

    elif probe == "P7_bal":
        # Rebalanced Stage-1 candidate corpus dry-run: cross-seed VBS-SBS, 6-seed BEST stability, RF/GBDT audit across d={2,4,6}
        opts = _filter_opts(list(PROBE_P7_BAL_OPTS), bobyqa_ok)
        if smoke:
            slices = [
                (2, 25, ["gp_rff", "curved_tube_gen", "polyhedral_ridge_gen", "multibasin_gen"], 4, 4),
            ]
        else:
            slices = [
                (2, 50, list(PROBE_P7_BAL_FAMILIES), 60, 6),
                (4, 75, list(PROBE_P7_BAL_FAMILIES), 40, 6),
                (6, 100, list(PROBE_P7_BAL_FAMILIES), 30, 6),
            ]
        for dim, budget, fams, n_fn, seeds in slices:
            for fam in fams:
                for j in range(n_fn):
                    jobs.append({
                        "job_id": f"P7_bal|{fam}|d{dim}|b{budget}|{j}",
                        "probe": "P7_bal", "family": fam, "i": PROBE_BASE_IDX + 170_000 + j,
                        "dim": dim, "budget": budget, "noise_mode": "none", "noise_sigma": 0.0,
                        "snap_grid": True, "seeds": seeds, "opts": opts,
                    })
    else:
        raise ValueError(f"Unknown probe: {probe!r}")
    return jobs


def _run_unit(job: dict[str, Any]) -> tuple[str, list[str]]:
    fn = ProbeFunction(
        job["family"], job["i"], dim=max(job["dim"], 2),
        noise_mode=job["noise_mode"], noise_sigma=job["noise_sigma"],
    )
    lines = _evaluate_fn(fn, job)
    return job["job_id"], lines


def _evaluate_fn(fn: ProbeFunction, job: dict[str, Any]) -> list[str]:
    budget = int(job["budget"])
    snap_grid = bool(job["snap_grid"])
    approx_tokens = 15 * fn.dim + 10 + budget * (2 * fn.dim + 2)
    lines: list[str] = []
    for sd in range(int(job["seeds"])):
        X0 = initial_design(fn, sd, snap_grid=snap_grid)
        n_init = len(X0)
        for opt in job["opts"]:
            X, y_obs, y_clean, elapsed_ms = run_optimizer(opt, fn, X0, budget, sd, snap_grid=snap_grid)
            # Honest recommended-point scoring: at step t, the optimizer recommends argmin_{j<=t} y_obs[j],
            # scored by its true clean value y_clean[best_obs_idx[t]] (identical to oracle min when noise=0).
            best_obs_idx = np.empty(len(y_obs), dtype=int)
            cur = 0
            for t_i in range(len(y_obs)):
                if y_obs[t_i] < y_obs[cur]:
                    cur = t_i
                best_obs_idx[t_i] = cur
            rec_clean = y_clean[best_obs_idx]
            lr = fn.log_regret_raw(rec_clean)
            lr_oracle = fn.log_regret(y_clean)

            q_pts = [tuple(np.rint(np.clip(p, 0.0, 1.0) * (DEFAULT_Q - 1)).astype(int).tolist()) for p in X]
            rep = float(np.mean([q_pts[t] in set(q_pts[:t]) for t in range(n_init, len(q_pts))])) if len(q_pts) > n_init else 0.0
            below_lo = bool(float(y_clean.min()) < fn.lo - 1e-12)
            # Tie-safe incumbent mismatch: compares clean values (not raw indices), so ties on tree/step are NOT mismatches
            cln_best_val = np.minimum.accumulate(y_clean)
            tol = 1e-9 * max(fn.iqr, 1e-9)
            inc_mismatch = float(np.mean(rec_clean[n_init:] > cln_best_val[n_init:] + tol)) if len(y_obs) > n_init else 0.0
            rec = {
                "job_id": job["job_id"],
                "probe": job["probe"],
                "suite": fn.suite,
                "family": fn.family,
                "group": fn.group,
                "fid": fn.fid,
                "i": fn.i,
                "dim": fn.dim,
                "budget": budget,
                "noise_mode": fn.noise_mode,
                "noise_sigma": fn.noise_sigma,
                "snap_grid": snap_grid,
                "seed": sd,
                "opt": opt,
                "n_init": n_init,
                "mean_lr": round(float(lr.mean()), 5),
                "final_lr": round(float(lr[-1]), 5),
                "auc_floor3": round(float(np.maximum(lr, -3.0).mean()), 5),
                "oracle_mean_lr": round(float(lr_oracle.mean()), 5),
                "oracle_final_lr": round(float(lr_oracle[-1]), 5),
                "repeat_rate": round(rep, 4),
                "below_lo": below_lo,
                # Raw values, so regret can be recomputed if lo / hi ever turn out wrong: rec_steps lists (t, clean value
                # of the recommended point) at every change, i.e. mean_lr / final_lr follow from it with any lo / hi
                "lo": float(fn.lo),
                "hi": float(fn.hi),
                "y_clean_min": float(y_clean.min()),
                "rec_steps": [[t, float(rec_clean[t])] for t in range(len(rec_clean)) if t == 0 or rec_clean[t] != rec_clean[t - 1]],
                "incumbent_mismatch": round(inc_mismatch, 4),
                "elapsed_ms": round(elapsed_ms, 2),
                "approx_tokens": approx_tokens,
                "init_feats": extract_landscape_features(X, y_obs, n_init),
                "t15_feats": extract_landscape_features(X, y_obs, 15),
                "t20_feats": extract_landscape_features(X, y_obs, 20),
                "t25_feats": extract_landscape_features(X, y_obs, 25),
                "t35_feats": extract_landscape_features(X, y_obs, 35),
            }
            lines.append(json.dumps(rec))
    return lines


def repair_shard(path: Path, expected_per_job: dict[str, int]) -> set[str]:
    """Drop truncated lines and incomplete job_ids on resume; return finished job_ids."""
    if not path.exists():
        return set()
    by: dict[str, list[str]] = {}
    with open(path) as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            by.setdefault(d["job_id"], []).append(line)
    ok = {jid: lines for jid, lines in by.items() if len(lines) == expected_per_job.get(jid, -1)}
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as fh:
        for lines in ok.values():
            fh.writelines(lines)
    os.replace(tmp, path)
    return set(ok)


def run_real_hpo_slice(out: Path, smoke: bool, max_tasks: int):
    """Run optional real HPO reference slice (FC-Net, LC-Bench, NAS-201, BBOmix) on task 0 of Probe D."""
    tasks = discover_real_hpo_tasks(max_tasks=2 if smoke else max_tasks)
    if not tasks:
        print("[INFO] No cached Syne-Tune blackboxes found locally; skipping real HPO reference slice.", flush=True)
        return
    path = out / "probe_D_real_hpo.jsonl"
    budget = 50 if smoke else 100
    seeds = 1 if smoke else 5
    exp = {f"D_real|{t.fid}|b{budget}": seeds * len(PROBE_D_OPTS) for t in tasks}
    done = repair_shard(path, exp)
    print(f"[INFO] Real HPO reference slice: {len(tasks)} tasks ({len(done)} done)", flush=True)
    with open(path, "a") as fh:
        for fn in tasks:
            jid = f"D_real|{fn.fid}|b{budget}"
            if jid in done:
                continue
            job = {
                "job_id": jid, "probe": "D", "budget": budget,
                "snap_grid": True, "seeds": seeds, "opts": list(PROBE_D_OPTS),
            }
            lines = _evaluate_fn(fn, job)
            fh.write("\n".join(lines) + "\n")
            fh.flush()
            print(f"  done real HPO task {fn.fid} (dim={fn.dim})", flush=True)


def run_p2_ela_reference(out: Path, smoke: bool):
    """Compute ground-truth 256-Sobol 20-D ELA features for all 24 official BBOB + P2 procedural generators (task 0)."""
    from scipy.stats import qmc

    path = out / "probe_P2_ela_ref.jsonl"
    has_ioh = _has_ioh()
    bbob_fams = list(BBOB_FAMILIES) if has_ioh else []
    proc_fams = list(PROBE_P2_FAMILIES)
    if smoke:
        bbob_fams = bbob_fams[:4]
        proc_fams = ["gp_circ_med", "gp_rff", "mlp_prior", "valley_gen", "multibasin_gen"]
        slices = [(2, 3), (4, 2)]
    else:
        slices = [(2, 40), (4, 25)]

    all_fams = bbob_fams + proc_fams
    rows = []
    for dim, n_fn in slices:
        for fam in all_fams:
            if dim > 2 and fam in ("gp", "gp_circ_med", "gp_rff_512"):
                continue
            for j in range(n_fn):
                fn = ProbeFunction(fam, PROBE_BASE_IDX + 115_000 + j, dim=dim)
                rng = np.random.default_rng(seed_of("ela-ref", fn.fid))
                X = qmc.Sobol(dim, scramble=True, seed=rng).random_base2(8)  # 256 points
                y = fn.eval_clean(X)
                rows.append(json.dumps({
                    "probe": "P2_ela",
                    "suite": fn.suite,
                    "family": fn.family,
                    "group": fn.group,
                    "fid": fn.fid,
                    "dim": dim,
                    "ela": extract_ela_features(X, y),
                }))
    path.write_text("\n".join(rows) + "\n")
    print(f"[INFO] Wrote {len(rows)} ground-truth 256-Sobol ELA reference vectors to {path}", flush=True)


def run_p7_ela_reference(out: Path, smoke: bool):
    """Compute ground-truth 256-Sobol 20-D ELA features for all 24 BBOB + P7 balanced procedural generators (task 0)."""
    from scipy.stats import qmc

    path = out / "probe_P7_ela_ref.jsonl"
    has_ioh = _has_ioh()
    bbob_fams = list(BBOB_FAMILIES) if has_ioh else []
    proc_fams = list(PROBE_P7_BAL_FAMILIES)
    if smoke:
        bbob_fams = bbob_fams[:4]
        proc_fams = ["gp_rff", "curved_tube_gen", "aniso_smooth_basin_gen", "polyhedral_ridge_gen", "asym_cusp_funnel_gen"]
        slices = [(2, 3), (4, 2)]
    else:
        slices = [(2, 40), (4, 25), (6, 20)]

    all_fams = bbob_fams + proc_fams
    rows = []
    for dim, n_fn in slices:
        for fam in all_fams:
            for j in range(n_fn):
                fn = ProbeFunction(fam, PROBE_BASE_IDX + 175_000 + j, dim=dim)
                rng = np.random.default_rng(seed_of("ela-ref-p7", fn.fid))
                X = qmc.Sobol(dim, scramble=True, seed=rng).random_base2(8)  # 256 points
                y = fn.eval_clean(X)
                rows.append(json.dumps({
                    "probe": "P7_ela",
                    "suite": fn.suite,
                    "family": fn.family,
                    "group": fn.group,
                    "fid": fn.fid,
                    "dim": dim,
                    "ela": extract_ela_features(X, y),
                }))
    path.write_text("\n".join(rows) + "\n")
    print(f"[INFO] Wrote {len(rows)} ground-truth 256-Sobol P7 ELA reference vectors to {path}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--probe", required=True,
        choices=["A", "B", "C", "D", "snap", "P1", "P2", "P3", "P4", "P5", "P6", "P7_gen", "P7_bal"],
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--n_tasks", type=int, default=1)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--smoke", action="store_true", help="fast 1-2 minute smoke slice")
    ap.add_argument("--strict_deps", action="store_true",
                    help="fail loudly if ioh / Py-BOBYQA / cma / optuna are missing instead of skipping or falling back")
    ap.add_argument("--real_hpo_max", type=int, default=12, help="max cached real HPO tasks in Probe D")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    backend_info = check_required_deps(a.probe, strict=a.strict_deps)
    if a.task == 0:
        print(f"[INFO] probe={a.probe} backends: {backend_info}", flush=True)
        (out / f"probe_env_{a.probe}.json").write_text(json.dumps({"probe": a.probe, "backends": backend_info}, indent=2) + "\n")
    all_jobs = build_jobs(a.probe, smoke=a.smoke)
    shard_jobs = all_jobs[a.task :: a.n_tasks]
    expected = {j["job_id"]: int(j["seeds"]) * len(j["opts"]) for j in shard_jobs}
    path = out / f"probe_{a.probe}_{a.task:05d}.jsonl"
    done = repair_shard(path, expected)
    todo = [j for j in shard_jobs if j["job_id"] not in done]
    print(f"probe={a.probe} task={a.task}/{a.n_tasks}: {len(todo)} jobs to run ({len(done)} done)", flush=True)

    t0 = time.time()
    if todo:
        if a.workers <= 1:
            warmup_imports()
            with open(path, "a") as fh:
                for idx, j in enumerate(todo, 1):
                    _, lines = _run_unit(j)
                    fh.write("\n".join(lines) + "\n")
                    fh.flush()
                    if idx % max(1, len(todo) // 10) == 0:
                        print(f"  {idx}/{len(todo)} jobs ({(time.time() - t0) / 60:.1f} min)", flush=True)
        else:
            with get_context("spawn").Pool(a.workers, initializer=warmup_imports) as pool, open(path, "a") as fh:
                for idx, (_, lines) in enumerate(pool.imap_unordered(_run_unit, todo, chunksize=1), 1):
                    fh.write("\n".join(lines) + "\n")
                    fh.flush()
                    if idx % max(1, len(todo) // 10) == 0:
                        print(f"  {idx}/{len(todo)} jobs ({(time.time() - t0) / 60:.1f} min)", flush=True)

    if a.probe == "D" and a.task == 0:
        run_real_hpo_slice(out, smoke=a.smoke, max_tasks=a.real_hpo_max)
    if a.probe == "P2" and a.task == 0:
        run_p2_ela_reference(out, smoke=a.smoke)
    if a.probe == "P7_gen" and a.task == 0:
        run_p7_ela_reference(out, smoke=a.smoke)

    print(f"probe={a.probe} task={a.task} complete in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    main()
