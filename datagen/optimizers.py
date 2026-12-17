"""The optimizers (teachers). All minimise f on the 1000-level token grid: the shared initial design and every proposal
are k / 999, so a model that emits number tokens can express every point. 50 trials including the initial design."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtri
from scipy.stats import rankdata

from datagen import gp_np
from datagen.functions import seed_of

TRIALS, N_INIT, Q = 50, (5, 10), 1000
OPTIMIZERS = {"GP": "m32", "NM": "nm", "RS": "rs"}                # tag -> label used in the random seeds
WINNER = {"gp": "GP", "rosen": "NM", "sector": "NM", "powers": "NM", "ellipsoid": "NM", "fourier": "GP"}   # checked by datagen.check_corpus
BETA, LS_BOUNDS, OS_BOUNDS = 4.0, (0.02, 2.0), (0.05, 20.0)
# Search for the GP's next point: (restarts, raw samples). Two runs on the same history agree (within 10 grid steps) in 58% of the
# cases at proposal 10 with "short" and in 95% with "long". The v3 and v4 corpora use "short", v5 uses "long".
SEARCH = {"short": (8, 256), "long": (32, 8192)}


def snap(x):
    return np.round(np.clip(x, 0, 1) * (Q - 1)) / (Q - 1)


def initial_design(i, seed):
    """Uniform points, 5-10 of them, shared by all optimizers of (function, seed)."""
    r = np.random.default_rng(seed_of("init", i, seed))
    return snap(r.uniform(size=(int(r.integers(N_INIT[0], N_INIT[1] + 1)), 2)))


def random_search(key, f, X):
    r = np.random.default_rng(seed_of("rs", key))
    return snap(np.vstack([X, r.uniform(size=(TRIALS - len(X), 2))]))


def gp_ucb(key, f, X, stop=TRIALS, warped=False, search="short"):
    """GP-UCB (Matern-3/2, beta 4), hyperparameters refitted by maximum likelihood at every step, until `stop` points.
    With warped=True, applies monotone rank-Gaussian (quantile probit) output warping before fitting."""
    fallback = np.random.default_rng(seed_of("fallback", key))
    while len(X) < stop:
        raw_z = -f(X)
        if warped:
            u = (rankdata(raw_z) - 0.5) / len(raw_z)
            z = ndtri(u)
        else:
            z = raw_z
        z = (z - z.mean()) / max(z.std(ddof=1), 1e-9)
        try:
            ls, var, _ = gp_np.fit_mle(X, z, "m32", LS_BOUNDS, OS_BOUNDS, noise=1e-6)
            x, _ = gp_np.propose_ucb(gp_np.GP(X, z, "m32", ls, var, 1e-6), BETA, *SEARCH[search],
                                     np.random.default_rng(seed_of(key, len(X))))
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            x = fallback.uniform(size=2)
        X = np.vstack([X, snap(x)])
    return X


def gp_ucb_warped(key, f, X, stop=TRIALS):
    """Rank-Gaussian output-warped GP-UCB (tames heavy-tailed functions like BBOB polynomials)."""
    return gp_ucb(key, f, X, stop=stop, warped=True)


class _Budget(Exception):
    pass


class _Stuck(Exception):
    pass


def nelder_mead(key, f, X, size=0.1, signs=None, dedup=False):
    """Nelder-Mead from the best initial point (simplex edge `size`); on convergence restarted from the incumbent with
    half the size (at least 1e-3) until the budget is spent. `signs(n)` replaces the random simplex directions (n = points
    so far). With dedup=True, already-evaluated grid points (notably x0 at each start/restart) return their cached value
    without consuming evaluation budget."""
    r = np.random.default_rng(seed_of("nm", key.rsplit("|", 1)[0]))
    pts, ys = list(X), list(f(X))
    seen = {tuple(np.rint(p * (Q - 1)).astype(int)): float(v) for p, v in zip(pts, ys)} if dedup else None

    while len(pts) < TRIALS:
        x0 = pts[int(np.argmin(ys))]
        sgn = r.choice([-1.0, 1.0], 2) if signs is None else signs(len(pts))
        sgn = np.where(x0 + sgn * size > 1, -1.0, np.where(x0 + sgn * size < 0, 1.0, sgn))   # stay inside [0,1]^2
        calls = [0]

        def obj(x):
            if dedup:
                calls[0] += 1
                if calls[0] > 300:
                    raise _Stuck
            x = snap(x)
            if dedup:
                k = tuple(np.rint(x * (Q - 1)).astype(int))
                if k in seen:
                    return seen[k]
            if len(pts) >= TRIALS:
                raise _Budget
            v = float(f(x[None])[0])
            pts.append(x)
            ys.append(v)
            if dedup:
                seen[tuple(np.rint(x * (Q - 1)).astype(int))] = v
            return v

        before = len(pts)
        try:
            minimize(obj, x0, method="Nelder-Mead", bounds=[(0, 1), (0, 1)],
                     options={"initial_simplex": np.vstack([x0, x0 + np.diag(sgn * size)]), "xatol": 1e-4,
                              "fatol": 1e-10, "maxfev": 300 if dedup else TRIALS})
        except _Budget:
            break
        except _Stuck:
            pass
        if dedup and len(pts) == before and len(pts) < TRIALS:
            for _ in range(32):
                p = snap(r.uniform(size=2))
                k = tuple(np.rint(p * (Q - 1)).astype(int))
                if k not in seen:
                    v = float(f(p[None])[0])
                    pts.append(p)
                    ys.append(v)
                    seen[k] = v
                    break
            else:
                p = snap(r.uniform(size=2))
                pts.append(p)
                ys.append(float(f(p[None])[0]))
        size = max(size / 2, 1e-3)
    return np.vstack(pts)[:TRIALS]


def run(tag, fn, seed, nm_dedup=False, gp_warped=False, gp_search="short"):
    """Points (TRIALS x 2) of optimizer `tag` on function fn."""
    key = f"{fn.family}-{fn.i}|{seed}|{OPTIMIZERS[tag]}"
    X0 = initial_design(fn.i, seed)
    if tag == "GP":
        X = gp_ucb(key, fn, X0, warped=gp_warped, search=gp_search)
    elif tag == "NM":
        X = nelder_mead(key, fn, X0, dedup=nm_dedup)
    elif tag == "RS":
        X = random_search(key, fn, X0)
    else:
        raise ValueError(tag)
    assert X.shape == (TRIALS, 2), key
    return X
