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
    MIXED_FAMILIES,
    PROBE_A_FAMILIES,
    PROBE_B_FAMILIES,
    PROBE_C_FAMILIES,
    ProbeFunction,
    discover_real_hpo_tasks,
)
from probe.optimizers import (
    PROBE_A_OPTS,
    PROBE_B_OPTS,
    PROBE_C_OPTS,
    PROBE_D_OPTS,
    SNAP_AUDIT_OPTS,
    initial_design,
    run_optimizer,
)

PROBE_BASE_IDX = 200_000  # strictly disjoint from v3/v4 corpus indices (BASE = 100_000)


def _has_ioh() -> bool:
    try:
        import ioh  # noqa: F401
        return True
    except Exception:
        return False


def extract_landscape_features(X: np.ndarray, y: np.ndarray, t: int) -> list[float]:
    """Compact scale-invariant landscape meta-features extracted from the first t evaluations (for shortcut audit)."""
    t = min(int(t), len(y))
    Xt = np.asarray(X[:t], float)
    yt = np.asarray(y[:t], float)
    if t < 3:
        return [0.0] * 10
    y_min, y_max = float(yt.min()), float(yt.max())
    y_span = max(y_max - y_min, 1e-12)
    yn = (yt - y_min) / y_span
    med = float(np.median(yn))
    q10, q25, q75, q90 = [float(v) for v in np.percentile(yn, [10.0, 25.0, 75.0, 90.0])]
    iqr = max(q75 - q25, 1e-9)
    skew_proxy = (q90 + q10 - 2.0 * med) / max(q90 - q10, 1e-9)
    tail_ratio = (q90 - q10) / iqr
    # Fraction of exact/near ties (captures tree/step plateaus)
    ysort = np.sort(yn)
    tie_frac = float(np.mean(np.diff(ysort) < 1e-4))
    # Nearest-neighbor slope |dy|/dx (captures local ruggedness / Lipschitz constant)
    diff_x = Xt[:, None, :] - Xt[None, :, :]
    dist = np.linalg.norm(diff_x, axis=-1)
    np.fill_diagonal(dist, np.inf)
    nn_idx = np.argmin(dist, axis=1)
    nn_dist = np.maximum(dist[np.arange(t), nn_idx], 1e-6)
    nn_slope = np.abs(yn - yn[nn_idx]) / nn_dist
    slope_med = float(np.log1p(np.median(nn_slope)))
    slope_p90 = float(np.log1p(np.percentile(nn_slope, 90.0)))
    # Boundary proximity of incumbent (detects linear_slope / corner_logscale)
    x_best = Xt[int(np.argmin(yt))]
    bnd_dist = float(np.min(np.minimum(x_best, 1.0 - x_best)))
    # Improvement progress in second half of prefix
    half = max(1, t // 2)
    imp_ratio = float(min(yn[:half]) - min(yn))
    # Spatial spread of evaluated points
    x_spread = float(np.mean(np.std(Xt, axis=0)))
    return [
        round(med, 5), round(iqr, 5), round(skew_proxy, 5), round(min(tail_ratio, 20.0), 5),
        round(tie_frac, 5), round(min(slope_med, 20.0), 5), round(min(slope_p90, 20.0), 5),
        round(bnd_dist, 5), round(imp_ratio, 5), round(x_spread, 5),
    ]


def build_jobs(probe: str, smoke: bool = False) -> list[dict[str, Any]]:
    """Build deterministic list of unit jobs (one function x dim x budget x noise x snap -> all seeds x opts)."""
    has_ioh = _has_ioh()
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
            lr = fn.log_regret(y_clean)
            q_pts = [tuple(np.rint(np.clip(p, 0.0, 1.0) * (DEFAULT_Q - 1)).astype(int).tolist()) for p in X]
            rep = float(np.mean([q_pts[t] in set(q_pts[:t]) for t in range(n_init, len(q_pts))])) if len(q_pts) > n_init else 0.0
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
                "repeat_rate": round(rep, 4),
                "elapsed_ms": round(elapsed_ms, 2),
                "approx_tokens": approx_tokens,
                "init_feats": extract_landscape_features(X, y_obs, n_init),
                "t20_feats": extract_landscape_features(X, y_obs, 20),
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", required=True, choices=["A", "B", "C", "D", "snap"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--n_tasks", type=int, default=1)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--smoke", action="store_true", help="fast 1-2 minute smoke slice")
    ap.add_argument("--real_hpo_max", type=int, default=12, help="max cached real HPO tasks in Probe D")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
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
            with open(path, "a") as fh:
                for idx, j in enumerate(todo, 1):
                    _, lines = _run_unit(j)
                    fh.write("\n".join(lines) + "\n")
                    fh.flush()
                    if idx % max(1, len(todo) // 10) == 0:
                        print(f"  {idx}/{len(todo)} jobs ({(time.time() - t0) / 60:.1f} min)", flush=True)
        else:
            with get_context("spawn").Pool(a.workers) as pool, open(path, "a") as fh:
                for idx, (_, lines) in enumerate(pool.imap_unordered(_run_unit, todo, chunksize=1), 1):
                    fh.write("\n".join(lines) + "\n")
                    fh.flush()
                    if idx % max(1, len(todo) // 10) == 0:
                        print(f"  {idx}/{len(todo)} jobs ({(time.time() - t0) / 60:.1f} min)", flush=True)

    if a.probe == "D" and a.task == 0:
        run_real_hpo_slice(out, smoke=a.smoke, max_tasks=a.real_hpo_max)

    print(f"probe={a.probe} task={a.task} complete in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    main()
