"""Compare raw GP-UCB, rank-Gaussian output-warped GP-UCB, Nelder-Mead, deduplicated Nelder-Mead, and RS.
    python -m evaluation.compare_warped_gp --functions 200 --seeds 5 --workers 16 --output reports/warped_gp.txt
Paired per (function, seed) on test functions across all families (including held-out ellipsoid and fourier).
All differences: negative = first optimizer is better."""
import argparse
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from datagen.check_corpus import boot_ci
from datagen.functions import FAMILIES, HELD_OUT, Function
from datagen.generate import BASE, N_TEST, SEEDS
from datagen.optimizers import Q, gp_ucb, gp_ucb_warped, initial_design, nelder_mead, random_search

ARMS = ("GP", "GP_WARP", "NM", "NM_DEDUP", "RS")


def run_one(job):
    family, i, n_seeds = job
    fn = Function(family, i)
    rows = []
    for seed in range(n_seeds):
        X0 = initial_design(fn.i, seed)
        n0 = len(X0)
        key_base = f"{fn.fid}|{seed}"
        trajs = {
            "GP": gp_ucb(f"{key_base}|m32", fn, X0),
            "GP_WARP": gp_ucb_warped(f"{key_base}|m32_warp", fn, X0),
            "NM": nelder_mead(f"{key_base}|nm", fn, X0, dedup=False),
            "NM_DEDUP": nelder_mead(f"{key_base}|nm", fn, X0, dedup=True),
            "RS": random_search(f"{key_base}|rs", fn, X0),
        }
        for arm, X in trajs.items():
            lr = fn.log_regret(fn(X))
            q = [tuple(p) for p in np.rint(X * (Q - 1)).astype(int).tolist()]
            rep = float(np.mean([q[t] in set(q[:t]) for t in range(n0, len(q))]))
            rows.append({
                "family": family, "fid": fn.fid, "i": i, "seed": seed, "arm": arm,
                "mean_lr": float(lr.mean()), "final": float(lr[-1]), "repeat": rep,
            })
    return rows


def paired_diff(df, a, b):
    P = df[df.arm.isin([a, b])].pivot_table(index=["fid", "seed"], columns="arm", values="mean_lr").dropna()
    d = (P[a] - P[b]).groupby(level=0).mean()
    lo, hi = boot_ci(d)
    F = df[df.arm.isin([a, b])].pivot_table(index=["fid", "seed"], columns="arm", values="final").dropna()
    wr = ((F[a] < F[b]) + 0.5 * (F[a] == F[b])).mean()
    return f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  final win rate {wr:.3f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--functions", type=int, default=200, help="test functions per family")
    ap.add_argument("--seeds", type=int, default=SEEDS["test"])
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=FAMILIES)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--output", default=None)
    a = ap.parse_args(argv)
    assert a.functions <= N_TEST
    jobs = [(fam, BASE + j, a.seeds) for j in range(a.functions) for fam in a.families]
    t0 = time.time()
    with get_context("spawn").Pool(a.workers) as pool:
        rows = [r for batch in pool.imap_unordered(run_one, jobs, chunksize=2) for r in batch]
    df = pd.DataFrame(rows)
    out = [
        f"{a.functions} test functions x {a.seeds} seeds per family ({(time.time() - t0) / 60:.1f} min)",
        df.groupby(["family", "arm"])[["mean_lr", "final", "repeat"]].mean().round(3).to_string(),
    ]
    comps = [
        ("GP_WARP", "GP"),
        ("NM_DEDUP", "NM"),
        ("NM_DEDUP", "GP"),
        ("NM_DEDUP", "GP_WARP"),
    ]
    for fam in a.families:
        Q_df = df[df.family == fam]
        out.append(f"\n== {fam}{' (HELD OUT)' if fam in HELD_OUT else ''}")
        for x, y in comps:
            out.append(f"  {x:8s} - {y:8s}: {paired_diff(Q_df, x, y)}")
    text = "\n".join(out)
    print(text)
    if a.output:
        p = Path(a.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n")


if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    main()
