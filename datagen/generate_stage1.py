"""Generate the Stage-1 multi-dimensional BBO trajectory corpus.

Usage:
    python -m datagen.generate_stage1 --out $WORK/corpus --task 0 --n_tasks 39 --workers 8 --strict_deps
    python -m datagen.generate_stage1 --out /tmp/stage1_smoke --smoke --workers 4

Disjoint index ranges (STAGE1_BASE = 500_000, disjoint from v3/v4 100_000 and probes 200_000):
  - test_bbob : 500_000 + [0, n_eval)     24 held-out BBOB functions at (2,50), (4,75), (4,100)*, (6,100)
  - test_id   : 510_000 + [0, n_eval)     14 procedural Stage-1 families at (2,50), (4,75), (6,100)
  - val       : 520_000 + [0, n_eval)     14 procedural Stage-1 families at (2,50), (4,75), (6,100)
  - train     : 530_000 + [0, n_train(d)) 14 procedural Stage-1 families at (2,50), (4,75), (6,100)
  * test_bbob (4, 100) shares the same 50 instances as (4, 75) and is reported separately as budget extrapolation.

Resumable at function-job level via probe.run_probe.repair_shard.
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

from probe import DEFAULT_Q
from probe.landscapes import BBOB_FAMILIES, STAGE1_FAMILIES, ProbeFunction
from probe.optimizers import (
    STAGE1_OPTS,
    get_backend_info,
    has_bobyqa,
    initial_design,
    run_optimizer,
    warmup_imports,
)
from probe.run_probe import repair_shard

STAGE1_BASE = 500_000
SPLIT_OFFSETS = {
    "test_bbob": 0,
    "test_id": 10_000,
    "val": 20_000,
    "train": 30_000,
}

# Validated Stage-1 defaults: 252K unique train functions x 2 seeds (504K runs/opt across d in {2, 4, 6})
TRAIN_SLICES: list[tuple[int, int, int]] = [
    (2, 50, 8000),
    (4, 75, 6000),
    (6, 100, 4000),
]
EVAL_SLICES: list[tuple[int, int]] = [(2, 50), (4, 75), (6, 100)]
BBOB_SLICES: list[tuple[int, int]] = [(2, 50), (4, 75), (4, 100), (6, 100)]
BBOB_EXTRAP_SLICES: set[tuple[int, int]] = {(4, 100)}
EVAL_FUNCS_PER_FAM = 50

SMOKE_STAGE1_FAMILIES = [
    "gp_rff",
    "curved_tube_gen",
    "polyhedral_ridge_gen",
    "multibasin_gen",
]
SMOKE_BBOB_FAMILIES = ["bbob_f01", "bbob_f08", "bbob_f10", "bbob_f15"]

TAG_OF: dict[str, str] = {
    "GP_YJ_LOGEI": "GP",
    "BOBYQA": "BOBYQA",
    "TURBO": "TURBO",
    "NM": "NM",
    "RS": "RS",
}
STAGE1_TAGS: list[str] = [TAG_OF[o] for o in STAGE1_OPTS]
STAGE1_COMPETING_TAGS: list[str] = [t for t in STAGE1_TAGS if t != "RS"]


def _has_ioh() -> bool:
    try:
        import ioh  # noqa: F401
        return True
    except Exception:
        return False


def check_stage1_deps(strict: bool = False) -> dict[str, str]:
    """Inspect required Stage-1 backends (ioh, Py-BOBYQA); raise if strict=True and any is missing."""
    info = get_backend_info()
    missing: list[str] = []
    if info["ioh"] == "missing":
        missing.append("ioh (needed for held-out BBOB f1..f24)")
    if info["bobyqa"] == "missing":
        missing.append("Py-BOBYQA (needed for BOBYQA teacher)")
    if missing:
        msg = "Missing Stage-1 dependencies: " + "; ".join(missing)
        if strict:
            raise RuntimeError(msg + ". Install with: pip install -r requirements-probe.txt")
        print(f"[WARN] {msg}", flush=True)
    return info


def stage1_spec(
    *,
    smoke: bool = False,
    seeds_train: int = 2,
    seeds_eval: int = 3,
    include_bbob: bool = True,
    opts: list[str] | None = None,
    dims: list[int] | None = None,
    n_train_scale: dict[int, int] | None = None,
    n_eval: int | None = None,
    budget_override: dict[int, int] | None = None,
    gp_search: str = "long",
) -> dict[str, Any]:
    """Return canonical Stage-1 corpus specification shared by generate_stage1 and check_stage1."""
    use_opts = list(STAGE1_OPTS if opts is None else opts)
    if not has_bobyqa():
        use_opts = [o for o in use_opts if o != "BOBYQA"]

    if smoke:
        proc_fams = list(SMOKE_STAGE1_FAMILIES)
        bbob_fams = list(SMOKE_BBOB_FAMILIES) if (include_bbob and _has_ioh()) else []
        s_tr = min(seeds_train, 2)
        s_ev = min(seeds_eval, 2)
        tr_counts = {2: 2, 4: 2, 6: 2}
        ev_count = 1
    else:
        proc_fams = list(STAGE1_FAMILIES)
        bbob_fams = list(BBOB_FAMILIES) if (include_bbob and _has_ioh()) else []
        s_tr = int(seeds_train)
        s_ev = int(seeds_eval)
        tr_counts = {d: n for d, _, n in TRAIN_SLICES}
        ev_count = EVAL_FUNCS_PER_FAM

    if dims is not None:
        keep_dims = {int(d) for d in dims}
        tr_counts = {d: n for d, n in tr_counts.items() if d in keep_dims}
    if n_train_scale is not None:
        tr_counts = {int(d): int(n) for d, n in n_train_scale.items() if (dims is None or int(d) in {int(x) for x in dims})}
    if n_eval is not None:
        ev_count = int(n_eval)

    def _b(d: int, default_b: int) -> int:
        return int(budget_override[d]) if (budget_override and d in budget_override) else default_b

    train_slices = [(d, _b(d, b), tr_counts[d]) for d, b, _ in TRAIN_SLICES if d in tr_counts]
    eval_slices = [(d, _b(d, b)) for d, b in EVAL_SLICES if d in tr_counts]
    if budget_override:
        bbob_slices = [(d, _b(d, b)) for d, b in EVAL_SLICES if d in tr_counts]
        if 4 in tr_counts:
            bbob_slices.append((4, _b(4, 75) + 5))
    else:
        bbob_slices = [(d, b) for d, b in BBOB_SLICES if d in tr_counts]

    extrap = [
        [d, b] for d, b in bbob_slices
        if (d, b) not in set(eval_slices)
    ]

    return {
        "stage1_base": STAGE1_BASE,
        "split_offsets": dict(SPLIT_OFFSETS),
        "smoke": bool(smoke),
        "seeds_train": s_tr,
        "seeds_eval": s_ev,
        "opts": use_opts,
        "tags": [TAG_OF[o] for o in use_opts],
        "proc_families": proc_fams,
        "bbob_families": bbob_fams,
        "train_slices": [list(x) for x in train_slices],
        "eval_slices": [list(x) for x in eval_slices],
        "bbob_slices": [list(x) for x in bbob_slices],
        "bbob_extrap_slices": extrap,
        "n_eval": ev_count,
        "gp_search": str(gp_search),
    }


def build_jobs(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Build deterministic list of per-function jobs ordered for even strided sharding."""
    jobs: list[dict[str, Any]] = []
    base = int(spec["stage1_base"])
    offsets = spec["split_offsets"]
    opts = list(spec["opts"])
    s_tr = int(spec["seeds_train"])
    s_ev = int(spec["seeds_eval"])
    n_eval = int(spec["n_eval"])
    gp_search = str(spec.get("gp_search", "long"))

    # 1. Held-out BBOB-24 functions
    for j in range(n_eval):
        for dim, budget in spec["bbob_slices"]:
            for fam in spec["bbob_families"]:
                idx = base + offsets["test_bbob"] + j
                jobs.append({
                    "job_id": f"test_bbob|{fam}|d{dim}|b{budget}|{idx}",
                    "split": "test_bbob",
                    "family": fam,
                    "i": idx,
                    "dim": int(dim),
                    "budget": int(budget),
                    "seeds": s_ev,
                    "opts": opts,
                    "gp_search": gp_search,
                })

    # 2. In-distribution test and validation splits
    for split in ("test_id", "val"):
        for j in range(n_eval):
            for dim, budget in spec["eval_slices"]:
                for fam in spec["proc_families"]:
                    idx = base + offsets[split] + j
                    jobs.append({
                        "job_id": f"{split}|{fam}|d{dim}|b{budget}|{idx}",
                        "split": split,
                        "family": fam,
                        "i": idx,
                        "dim": int(dim),
                        "budget": int(budget),
                        "seeds": s_ev,
                        "opts": opts,
                        "gp_search": gp_search,
                    })

    # 3. Training split (interleaved by j, dim, family so jobs[task::n_tasks] balances runtime uniformly)
    max_n = max((int(n) for _, _, n in spec["train_slices"]), default=0)
    for j in range(max_n):
        for dim, budget, n_fn in spec["train_slices"]:
            if j >= int(n_fn):
                continue
            for fam in spec["proc_families"]:
                idx = base + offsets["train"] + j
                jobs.append({
                    "job_id": f"train|{fam}|d{dim}|b{budget}|{idx}",
                    "split": "train",
                    "family": fam,
                    "i": idx,
                    "dim": int(dim),
                    "budget": int(budget),
                    "seeds": s_tr,
                    "opts": opts,
                    "gp_search": gp_search,
                })

    return jobs


def _run_unit(job: dict[str, Any]) -> tuple[str, list[str]]:
    """Run all seeds x Stage-1 teachers on one function instance; return (job_id, jsonl_lines)."""
    fn = ProbeFunction(
        job["family"],
        int(job["i"]),
        dim=int(job["dim"]),
        noise_mode="none",
        noise_sigma=0.0,
    )
    budget = int(job["budget"])
    lines: list[str] = []
    for sd in range(int(job["seeds"])):
        X0 = initial_design(fn, sd, snap_grid=True)
        n_init = int(len(X0))
        for opt_name in job["opts"]:
            trace: dict[str, Any] = {}
            X, _y_obs, y_clean, _elapsed_ms = run_optimizer(
                opt_name, fn, X0, budget, sd, snap_grid=True,
                gp_search=str(job.get("gp_search", "long")),
                trace=trace,
            )
            k = np.rint(np.clip(X, 0.0, 1.0) * (DEFAULT_Q - 1)).astype(int).tolist()
            lr = fn.log_regret(y_clean)
            below_lo = bool(float(y_clean.min()) < fn.lo - 1e-12)
            rec = {
                "job_id": job["job_id"],
                "fid": fn.fid,
                "suite": fn.suite,
                "family": fn.family,
                "group": fn.group,
                "i": fn.i,
                "dim": fn.dim,
                "budget": budget,
                "split": job["split"],
                "seed": sd,
                "opt": TAG_OF[opt_name],
                "n_init": n_init,
                "k": k,
                "y": [float(v) for v in y_clean],
                "lr": np.round(lr, 5).tolist(),
                "mean_lr": round(float(lr.mean()), 5),
                "final_lr": round(float(lr[-1]), 5),
                "auc_floor3": round(float(np.maximum(lr, -3.0).mean()), 5),
                "below_lo": below_lo,
            }
            if trace:
                rec["state"] = trace
            lines.append(json.dumps(rec))
    return job["job_id"], lines


def _parse_n_train(raw: str | None) -> dict[int, int] | None:
    """Parse '2:4000,4:3000,6:2250' -> {2: 4000, 4: 3000, 6: 2250}."""
    if not raw:
        return None
    out: dict[int, int] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        d_s, n_s = item.split(":", 1)
        out[int(d_s.strip())] = int(n_s.strip())
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="Output corpus directory")
    ap.add_argument("--task", type=int, default=0, help="Shard index (0..n_tasks-1)")
    ap.add_argument("--n_tasks", type=int, default=1, help="Total number of shards")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="Worker processes per shard")
    ap.add_argument("--seeds_train", type=int, default=2, help="Seeds per training function (default: 2)")
    ap.add_argument("--seeds_eval", type=int, default=3, help="Seeds per val/test function (default: 3)")
    ap.add_argument("--dims", default=None, help="Comma-separated dimensions to generate (e.g. '2,4,6' or '2')")
    ap.add_argument("--opts", default=None, help="Comma-separated optimizer names (default: STAGE1_OPTS)")
    ap.add_argument("--n_train", default=None, help="Per-dim train functions/family override, e.g. '2:4000,4:3000,6:2250'")
    ap.add_argument("--gp_search", choices=["long", "short"], default="long", help="GP acquisition search budget")
    ap.add_argument("--smoke", action="store_true", help="Compact smoke corpus for fast end-to-end verification")
    ap.add_argument("--no_bbob", action="store_true", help="Skip held-out BBOB-24 functions")
    ap.add_argument("--strict_deps", action="store_true", help="Fail loudly if ioh or Py-BOBYQA is missing")
    ap.add_argument("--limit", type=int, default=None, help="Debug: cap jobs in this shard")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    backend_info = check_stage1_deps(strict=a.strict_deps)

    dims_list = [int(x.strip()) for x in a.dims.split(",") if x.strip()] if a.dims else None
    opts_list = [x.strip() for x in a.opts.split(",") if x.strip()] if a.opts else None
    spec = stage1_spec(
        smoke=a.smoke,
        seeds_train=a.seeds_train,
        seeds_eval=a.seeds_eval,
        include_bbob=not a.no_bbob,
        opts=opts_list,
        dims=dims_list,
        n_train_scale=_parse_n_train(a.n_train),
        gp_search=a.gp_search,
    )
    if a.task == 0:
        meta = {"spec": spec, "backends": backend_info, "n_tasks": a.n_tasks}
        (out / "corpus_spec.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"[INFO] Stage-1 backends: {backend_info}", flush=True)

    all_jobs = build_jobs(spec)
    shard_jobs = all_jobs[a.task :: a.n_tasks]
    if a.limit is not None:
        shard_jobs = shard_jobs[: a.limit]

    expected = {j["job_id"]: int(j["seeds"]) * len(j["opts"]) for j in shard_jobs}
    path = out / f"traj_{a.task:05d}.jsonl"
    done = repair_shard(path, expected)
    todo = [j for j in shard_jobs if j["job_id"] not in done]
    print(f"stage1 task={a.task}/{a.n_tasks}: {len(todo)} jobs to run ({len(done)} done)", flush=True)

    t0 = time.time()
    if todo:
        if a.workers <= 1:
            warmup_imports()
            with open(path, "a") as fh:
                for idx, j in enumerate(todo, 1):
                    _, lines = _run_unit(j)
                    fh.write("\n".join(lines) + "\n")
                    fh.flush()
                    if idx % max(1, len(todo) // 20) == 0:
                        print(f"  {idx}/{len(todo)} jobs ({(time.time() - t0) / 60:.1f} min)", flush=True)
        else:
            with get_context("spawn").Pool(a.workers, initializer=warmup_imports) as pool, open(path, "a") as fh:
                for idx, (_, lines) in enumerate(pool.imap_unordered(_run_unit, todo, chunksize=1), 1):
                    fh.write("\n".join(lines) + "\n")
                    fh.flush()
                    if idx % max(1, len(todo) // 20) == 0:
                        print(f"  {idx}/{len(todo)} jobs ({(time.time() - t0) / 60:.1f} min)", flush=True)
    else:
        path.touch(exist_ok=True)

    print(f"stage1 task={a.task} complete in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_v, "1")
    main()
