"""Extra teacher data for the GP imitation experiments, read from an existing corpus (EXPERIMENT_gp_imitation.md).
    python -m datagen.augment_gp --corpus CORPUS --out EXTRAS [--task i --n_tasks n] [--workers w]

For every GP run of the train split ("alts" records):
  ls        the length scales of the teacher's fit before each of its proposals t = n_init .. 49 (the fit it proposed k[t] with),
            log-quantised like the coordinates (evaluation.prompt.quantize_ls); LS_DEFAULT where it could not fit
  steps     at the steps m where generate_training_data/compile_traces.py cuts a prefix line or a shuffled prefix line:
            K - 1 further proposals of the teacher on the history k[:m] (the same fit, other random starts of its search):
            the teacher's next point is a draw from a distribution, and these are more draws of it
  shuffled  for every shuffled prefix line: the length scales before each proposal of the shuffled history
  bad       steps where the refit does not reproduce the teacher's own next point (should be none)
For every GP run of seed 0, one run with injected mistakes ("dart" records). At every proposal, with probability
--p_mistake, the point that is evaluated is a mistake instead of the teacher's point: near it (4-30 grid steps away in the
larger axis) or stuck at the best point so far (at most 3 steps away), half and half. The teacher continues from there.
noloss lists the mistakes; ls and steps are as above (steps: the prefix steps of compile_traces.py that are no mistake).

EXTRAS/config.json records the prefix settings, which compile_traces.py must use too. One output file per corpus file:
EXTRAS/extras_NNNNN.jsonl for CORPUS/traj_NNNNN.jsonl; a finished file is skipped."""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from datagen import gp_np
from datagen.functions import Function, seed_of
from datagen.optimizers import BETA, LS_BOUNDS, OS_BOUNDS, Q, SEARCH, TRIALS, snap

CONFIG_KEYS = ("include_init_prefix", "n_prefixes", "seed", "shuffle_prefixes", "k_samples")


def fit(X, y):
    """The teacher's fit (datagen.optimizers.gp_ucb, not warped) -> GP and length scales; raises if it cannot be fitted."""
    z = -np.asarray(y, float)
    z = (z - z.mean()) / max(z.std(ddof=1), 1e-9)
    ls, var, _ = gp_np.fit_mle(X, z, "m32", LS_BOUNDS, OS_BOUNDS, noise=1e-6)
    return gp_np.GP(X, z, "m32", ls, var, 1e-6), ls


FAILED = (np.linalg.LinAlgError, ValueError, FloatingPointError)


def propose(gp, search, seed):
    x, _ = gp_np.propose_ucb(gp, BETA, *SEARCH[search], np.random.default_rng(seed))
    return snap(x)


def to_grid(X):
    return np.rint(np.asarray(X) * (Q - 1)).astype(int).tolist()


def key_of(t):
    return f"{t['family']}-{t['i']}|{t['seed']}|m32"                # as datagen.optimizers.run


def ls_code(X, y):
    from evaluation.prompt import LS_DEFAULT, quantize_ls
    try:
        return quantize_ls(fit(X, y)[1])
    except FAILED:
        return quantize_ls(LS_DEFAULT)


def ls_codes(k, y, n0, stop=None):
    """Length-scale codes before each proposal t = n0 .. stop - 1 of the history (k on the grid), fitted on the points before t."""
    X, y = np.asarray(k, float) / (Q - 1), np.asarray(y, float)
    return [ls_code(X[:t], y[:t]) for t in range(n0, len(y) if stop is None else stop)]


def draws(X, y, m, key, k_samples, search):
    """Further draws of the teacher at step m, and whether the refit reproduces its own point."""
    try:
        gp, _ = fit(X[:m], y[:m])
    except FAILED:
        return None                                        # the teacher played randomly here: nothing to imitate
    own = propose(gp, search, seed_of(key, m))
    alts = [propose(gp, search, seed_of(key, m, "alt", j)) for j in range(k_samples - 1)]
    return {"alts": to_grid(alts), "check": bool(m >= len(X) or np.allclose(own, X[m]))}


def alts_of(t, c, search):
    from evaluation.prompt import LS_DEFAULT, quantize_ls
    from generate_training_data.compile_traces import prefix_steps, shuffle_steps, shuffled_order
    X, y, key, n0 = np.array(t["k"]) / (Q - 1), np.array(t["y"]), key_of(t), t["n_init"]
    ls, bad = [], []
    for m in range(n0, len(y)):                            # every step: the length scales, and the check of the refit
        try:
            gp, l = fit(X[:m], y[:m])
            ls.append(quantize_ls(l))
            if not np.allclose(propose(gp, search, seed_of(key, m)), X[m]):
                bad.append(m)
        except FAILED:
            ls.append(quantize_ls(LS_DEFAULT))
    steps = {}
    ms = prefix_steps(t, c["include_init_prefix"], c["n_prefixes"], c["seed"])
    sh = shuffle_steps(t, c["shuffle_prefixes"], c["seed"])
    for m in sorted(set(ms) | set(sh)):
        x = draws(X, y, m, key, c["k_samples"], search)
        if x is not None:
            steps[str(m)] = x
    shuffled = {}
    for m in sh:
        order = shuffled_order(t, m, c["seed"])
        shuffled[str(m)] = ls_codes([t["k"][i] for i in order], [t["y"][i] for i in order], n0)
    return {"kind": "alts", "fid": t["fid"], "seed": t["seed"], "ls": ls, "steps": steps, "shuffled": shuffled, "bad": bad}


def mistake(r, x, X, y):
    """A point the student might have chosen instead of the teacher's x."""
    if r.random() < 0.5:                                   # near the teacher's point
        while True:
            d = r.integers(-30, 31, 2)
            if np.abs(d).max() >= 4:
                break
        p = np.rint(x * (Q - 1)).astype(int) + d
    else:                                                  # stuck at the best point so far
        p = np.rint(X[int(np.argmin(y))] * (Q - 1)).astype(int) + r.integers(-3, 4, 2)
    return np.clip(p, 0, Q - 1) / (Q - 1)


def dart_run(t, c, p_mistake, search):
    """The teacher from the initial design of run t, with injected mistakes."""
    from evaluation.prompt import LS_DEFAULT, quantize_ls
    from generate_training_data.compile_traces import prefix_steps
    fn = Function(t["family"], t["i"])
    key = key_of(t) + "|dart"
    X = np.array(t["k"][:t["n_init"]]) / (Q - 1)
    y = list(fn(X))
    r, fallback = np.random.default_rng(seed_of(key, "mistakes")), np.random.default_rng(seed_of("fallback", key))
    noloss, ls = [], []
    while len(X) < TRIALS:
        try:
            gp, l = fit(X, y)
            x = propose(gp, search, seed_of(key, len(X)))
            ls.append(quantize_ls(l))
        except FAILED:
            x = snap(fallback.uniform(size=2))
            ls.append(quantize_ls(LS_DEFAULT))
        if r.random() < p_mistake:
            x = mistake(r, x, X, np.array(y))
            noloss.append(len(X))
        X = np.vstack([X, x])
        y.append(float(fn(x[None])[0]))
    y = np.array(y)
    d = {"kind": "dart", "fid": t["fid"], "family": t["family"], "group": t.get("group"), "i": t["i"], "split": t["split"],
         "seed": t["seed"], "opt": "GP", "n_init": t["n_init"], "k": to_grid(X), "y": y.tolist(),
         "lr": np.round(fn.log_regret(y), 5).tolist(), "noloss": noloss, "ls": ls}
    steps = {}
    for m in prefix_steps(d, c["include_init_prefix"], c["n_prefixes"], c["seed"], exclude=set(noloss)):
        x = draws(X, y, m, key, c["k_samples"], search)
        if x is not None:
            steps[str(m)] = x
    d["steps"] = steps
    return d


def work(job):
    t, a = job
    out = [alts_of(t, a["config"], a["search"])]
    if t["seed"] == 0 and a["p_mistake"] > 0:
        out.append(dart_run(t, a["config"], a["p_mistake"], a["search"]))
    return [json.dumps(x) for x in out]


def write_config(out, config, task=0):
    """config.json, or check that an existing one says the same."""
    f = out / "config.json"
    if f.exists():
        old = json.loads(f.read_text())
        if old != config:
            sys.exit(f"[FATAL] {f} says {old}, this run {config}: use another --out")
    else:
        tmp = f.with_suffix(f".{task}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(config, indent=1))
        os.replace(tmp, f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k_samples", type=int, default=8, help="draws of the teacher per step, its own included")
    ap.add_argument("--p_mistake", type=float, default=0.25, help="share of mistakes in the dart runs (0: none)")
    ap.add_argument("--no_init_prefix", dest="include_init_prefix", action="store_false", help="as compile_traces.py")
    ap.add_argument("--n_prefixes", type=int, default=2, help="as compile_traces.py")
    ap.add_argument("--shuffle_prefixes", type=int, default=3, help="as compile_traces.py")
    ap.add_argument("--seed", type=int, default=0, help="as compile_traces.py")
    ap.add_argument("--gp_search", choices=list(SEARCH), default="short", help="the teacher's search, as in the corpus")
    ap.add_argument("--limit", type=int, default=None, help="debug: only the first N runs per file")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--n_tasks", type=int, default=1)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    config = {k: getattr(a, k) for k in CONFIG_KEYS} | {"p_mistake": a.p_mistake, "gp_search": a.gp_search}
    write_config(out, config, a.task)
    files = sorted(Path(a.corpus).glob("traj_*.jsonl"))[a.task::a.n_tasks]
    if not files:
        sys.exit(f"no traj_*.jsonl for task {a.task} in {a.corpus}")
    opts = {"config": config, "p_mistake": a.p_mistake, "search": a.gp_search}
    with get_context("spawn").Pool(a.workers) as pool:
        for f in files:
            dst = out / f.name.replace("traj_", "extras_")
            if dst.exists():
                print(f"done before: {dst}", flush=True)
                continue
            runs = [t for t in map(json.loads, open(f)) if t["opt"] == "GP" and t["split"] == "train"][:a.limit]
            t0, bad, steps = time.time(), 0, 0
            tmp = dst.with_suffix(".tmp")
            with open(tmp, "w") as fh:
                for lines in pool.imap(work, [(t, opts) for t in runs], chunksize=8):
                    fh.write("\n".join(lines) + "\n")
                    r = json.loads(lines[0])
                    steps += len(r["ls"])
                    bad += len(r["bad"])
            print(f"{dst.name}: {len(runs)} GP runs, {steps} steps, {bad} where the refit differs from the corpus, "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
            if bad > 0.01 * max(steps, 1):                 # before publishing: a resubmission must not take it as done
                tmp.unlink()
                sys.exit(f"[FATAL] the refit does not reproduce the teacher in {bad} of {steps} steps: different code or corpus?")
            os.replace(tmp, dst)


if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    main()
