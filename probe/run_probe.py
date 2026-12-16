"""Parallel resumable Barnard CPU runner for Probe P7 (Stage-1 generator & portfolio validation).

Usage:
    python -m probe.run_probe --probe P7_gen --out $WORK/probes/run1 --task 0 --n_tasks 16 --workers 8
    python -m probe.run_probe --probe P7_bal --out /tmp/probe_smoke --smoke --workers 2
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
    PROBE_P7_BAL_FAMILIES,
    PROBE_P7_GEN_FAMILIES,
    ProbeFunction,
    extract_ela_features,
)
from probe.optimizers import (
    PROBE_P7_BAL_OPTS,
    PROBE_P7_GEN_OPTS,
    get_backend_info,
    has_bobyqa,
    initial_design,
    run_optimizer,
    warmup_imports,
)

PROBE_BASE_IDX = 200_000  # strictly disjoint from v3/v4 corpus indices


def _has_ioh() -> bool:
    try:
        import ioh  # noqa: F401
        return True
    except Exception:
        return False


def check_required_deps(probe: str, strict: bool = False) -> dict[str, str]:
    """Inspect active probe backends; fail loudly when strict=True and a required package is missing."""
    info = get_backend_info()
    missing: list[str] = []
    if probe == "P7_gen" and info["ioh"] == "missing":
        missing.append("ioh (needed for official BBOB f1..f24)")
    if probe in ("P7_gen", "P7_bal") and info["bobyqa"] == "missing":
        missing.append("Py-BOBYQA (needed for BOBYQA optimizer)")
    if missing:
        msg = f"Missing required probe dependencies for probe={probe}: " + "; ".join(missing)
        if strict:
            raise RuntimeError(msg + ". Install with: pip install -r requirements-probe.txt")
        print(f"[WARN] {msg}", flush=True)
    return info


def _filter_opts(opts: list[str], bobyqa_ok: bool) -> list[str]:
    return [o for o in opts if bobyqa_ok or o not in ("BOBYQA", "BOBYQA_1E4")]


def build_jobs(probe: str, smoke: bool = False) -> list[dict[str, Any]]:
    """Build deterministic list of unit jobs for P7_gen (dominance + BOBYQA snap) or P7_bal."""
    has_ioh = _has_ioh()
    bobyqa_ok = has_bobyqa()
    jobs: list[dict[str, Any]] = []

    if probe == "P7_gen":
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
        opts = _filter_opts(list(PROBE_P7_BAL_OPTS), bobyqa_ok)
        if smoke:
            slices = [(2, 25, ["gp_rff", "curved_tube_gen", "polyhedral_ridge_gen", "multibasin_gen"], 4, 4)]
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
    return job["job_id"], _evaluate_fn(fn, job)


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
                "lo": float(fn.lo),
                "hi": float(fn.hi),
                "y_clean_min": float(y_clean.min()),
                "rec_steps": [[t, float(rec_clean[t])] for t in range(len(rec_clean)) if t == 0 or rec_clean[t] != rec_clean[t - 1]],
                "incumbent_mismatch": round(inc_mismatch, 4),
                "elapsed_ms": round(elapsed_ms, 2),
                "approx_tokens": approx_tokens,
                "init_feats": extract_ela_features(X, y_obs, n_init),
                "t15_feats": extract_ela_features(X, y_obs, 15),
                "t25_feats": extract_ela_features(X, y_obs, 25),
                "t35_feats": extract_ela_features(X, y_obs, 35),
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


def run_p7_ela_reference(out: Path, smoke: bool):
    """Compute ground-truth 256-Sobol 20-D ELA features for all 24 BBOB + Stage-1 procedural generators (task 0)."""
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

    rows = []
    for dim, n_fn in slices:
        for fam in bbob_fams + proc_fams:
            for j in range(n_fn):
                fn = ProbeFunction(fam, PROBE_BASE_IDX + 175_000 + j, dim=dim)
                rng = np.random.default_rng(seed_of("ela-ref-p7", fn.fid))
                X = qmc.Sobol(dim, scramble=True, seed=rng).random_base2(8)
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
    ap.add_argument("--probe", required=True, choices=["P7_gen", "P7_bal"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--n_tasks", type=int, default=1)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--smoke", action="store_true", help="fast 1-2 minute smoke slice")
    ap.add_argument("--strict_deps", action="store_true", help="fail loudly if ioh / Py-BOBYQA are missing")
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

    if a.probe == "P7_gen" and a.task == 0:
        run_p7_ela_reference(out, smoke=a.smoke)

    print(f"probe={a.probe} task={a.task} complete in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    main()
