"""Candidate optimizer portfolio for Barnard dataset-expansion probes.

All optimizers share identical initial designs X0, observe potentially noisy y_obs, and return
(X, y_obs, y_clean, elapsed_ms) of exact length `budget`.

Portfolio (15 teachers across 5 BBO + HPO paradigms):
  Model-based BO:        GP_UCB, GP_WARP, GP_EI, GP_NOISY
  Trust-Region BO:       TURBO
  Direct Local Search:   NM, POWELL, LBFGS_FD
  Evolutionary:          CMA, DE
  HPO-Native Surrogates: CQR, RF_BO, TPE, REA
  Floor Baseline:        RS
"""
from __future__ import annotations

import math
import time
import warnings
from typing import Optional

import numpy as np
from scipy.linalg import cho_solve
from scipy.optimize import minimize
from scipy.special import expit, ndtr, ndtri
from scipy.stats import qmc, rankdata

from datagen import gp_np
from datagen.functions import seed_of
from probe import DEFAULT_Q
from probe.landscapes import ProbeFunction

PROBE_A_OPTS = [
    "GP_UCB", "GP_WARP", "GP_EI", "TURBO",
    "NM", "POWELL", "LBFGS_FD",
    "CMA", "DE",
    "CQR", "RF_BO", "TPE",
    "RS",
]

PROBE_B_OPTS = [
    "GP_UCB", "GP_WARP", "GP_EI", "TURBO",
    "NM", "POWELL", "LBFGS_FD",
    "CMA", "DE", "CQR", "RF_BO", "TPE", "RS",
]

PROBE_C_OPTS = [
    "GP_UCB", "GP_WARP", "GP_NOISY", "TURBO",
    "NM", "POWELL", "CMA", "CQR", "RF_BO", "TPE", "RS",
]

PROBE_D_OPTS = [
    "CQR", "RF_BO", "TPE", "REA", "GP_WARP", "TURBO", "CMA", "RS",
]

SNAP_AUDIT_OPTS = [
    "GP_WARP", "GP_EI", "TURBO", "NM", "POWELL", "LBFGS_FD", "CMA", "DE", "CQR", "TPE",
]

# Probe v2 portfolios (P1-P6): strong analytic LogEI GP teachers, joint-Cholesky TuRBO, BOBYQA, zero CQR bottleneck
PROBE_P1_OPTS = [
    "GP_LOGEI", "GP_YJ_LOGEI", "GP_RANK_LOGEI", "GP_UCB", "GP_WARP", "TURBO",
    "BOBYQA", "NM", "POWELL", "LBFGS_FD",
    "CMA", "DE", "RF_BO", "TPE", "RS",
]
# P2, P3, P4 and P6 must cover every P5 candidate (P6 needs no RS), so whatever P5 picks also has scaling / noise / cost data
PROBE_P2_OPTS = [
    "GP_LOGEI", "GP_YJ_LOGEI", "GP_RANK_LOGEI", "GP_UCB", "TURBO",
    "BOBYQA", "NM", "POWELL", "LBFGS_FD", "CMA", "DE", "RF_BO", "TPE", "RS",
]
PROBE_P3_OPTS = [
    "GP_LOGEI", "GP_YJ_LOGEI", "GP_RANK_LOGEI", "GP_LOGEI_FLAT", "TURBO",
    "BOBYQA", "NM", "POWELL", "LBFGS_FD", "CMA", "DE", "RF_BO", "TPE", "RS",
]
PROBE_P4_OPTS = [
    "GP_NOISY_LOGEI", "GP_LOGEI", "GP_YJ_LOGEI", "GP_RANK_LOGEI", "GP_UCB", "TURBO",
    "BOBYQA", "NM", "POWELL", "LBFGS_FD", "CMA", "DE", "RF_BO", "TPE", "RS",
]
PROBE_P5_OPTS = [
    "GP_LOGEI", "GP_YJ_LOGEI", "GP_RANK_LOGEI", "TURBO",
    "BOBYQA", "NM", "POWELL", "LBFGS_FD", "CMA", "DE", "RF_BO", "TPE", "RS",
]
PROBE_P6_OPTS = [
    "GP_LOGEI", "GP_YJ_LOGEI", "GP_RANK_LOGEI", "TURBO",
    "BOBYQA", "NM", "POWELL", "LBFGS_FD", "CMA", "DE", "RF_BO", "TPE",
]
# Probe P7 focused Stage-1 candidate portfolios (BOBYQA uses rhoend=2e-3; BOBYQA_1E4 is legacy control)
PROBE_P7_GEN_OPTS = [
    "GP_YJ_LOGEI", "GP_LOGEI", "TURBO", "BOBYQA", "BOBYQA_1E4", "NM", "RS",
]
PROBE_P7_BAL_OPTS = [
    "GP_YJ_LOGEI", "BOBYQA", "TURBO", "NM", "RS",
]


def has_bobyqa() -> bool:
    try:
        import pybobyqa  # noqa: F401
        return True
    except Exception:
        return False


_WARMED_UP = False


def warmup_imports() -> None:
    """Pre-import optional optimizer & benchmark packages once per worker process BEFORE timing starts,
    so shared-filesystem cold-import latency never contaminates `elapsed_ms` or Stage-1 cost projections."""
    global _WARMED_UP
    if _WARMED_UP:
        return
    for mod in ("ioh", "pybobyqa", "cma", "optuna", "sklearn.ensemble"):
        try:
            __import__(mod)
        except Exception:
            pass
    _WARMED_UP = True


def get_backend_info() -> dict[str, str]:
    """Report exact active optimizer & benchmark backends so silent fallbacks are impossible to miss."""
    info: dict[str, str] = {}
    for mod, key, fb in [
        ("ioh", "ioh", "missing"),
        ("pybobyqa", "bobyqa", "missing"),
        ("cma", "cma", "numpy_fallback"),
        ("optuna", "tpe", "numpy_fallback"),
    ]:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "installed")
            info[key] = f"{mod}=={ver}"
        except Exception:
            info[key] = fb
    return info


def snap_point(x: np.ndarray, fn: ProbeFunction, snap_grid: bool = True, q: int = DEFAULT_Q) -> np.ndarray:
    """Clip to [0,1]^d and optionally snap continuous coords to token grid k/(q-1) and INT/CAT to bin centers."""
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    if not fn.is_mixed:
        if snap_grid:
            return np.round(x * (q - 1)) / (q - 1)
        return x
    out = x.copy()
    for j, vs in enumerate(fn.var_specs):
        if vs.vtype == "CAT":
            idx = np.minimum((out[..., j] * vs.n_categories).astype(int), vs.n_categories - 1)
            out[..., j] = (idx + 0.5) / vs.n_categories
        elif vs.vtype == "INT":
            n_vals = int(vs.upper - vs.lower) + 1
            idx = np.minimum((out[..., j] * n_vals).astype(int), n_vals - 1)
            out[..., j] = (idx + 0.5) / n_vals
        elif snap_grid:
            out[..., j] = np.round(out[..., j] * (q - 1)) / (q - 1)
    return out


def initial_design(fn: ProbeFunction, seed: int, snap_grid: bool = True) -> np.ndarray:
    """Shared initial design per (fn, seed). Matches v3/v4 [5..10] identically at d=2."""
    d = fn.dim
    r = np.random.default_rng(seed_of("probe-init", fn.fid, seed))
    n_lo, n_hi = d + 3, min(2 * d + 6, 20)
    n0 = int(r.integers(n_lo, n_hi + 1))
    X0 = fn.sample_uniform(n0, r)
    return snap_point(X0, fn, snap_grid=snap_grid)


def _featurize(X: np.ndarray, fn: ProbeFunction) -> np.ndarray:
    """Convert [0,1]^d vectors into surrogate features (one-hot expanding CAT columns for mixed spaces)."""
    X = np.atleast_2d(np.asarray(X, float))
    if not fn.is_mixed:
        return X
    cols = []
    for j, vs in enumerate(fn.var_specs):
        if vs.vtype == "CAT":
            idx = np.minimum((X[:, j] * vs.n_categories).astype(int), vs.n_categories - 1)
            oh = np.zeros((len(X), vs.n_categories), dtype=float)
            oh[np.arange(len(X)), idx] = 1.0
            cols.append(oh)
        else:
            cols.append(X[:, j : j + 1])
    return np.hstack(cols)


def _warp_y(y_obs: np.ndarray, warped: str | bool = True) -> np.ndarray:
    """Standardize maximization target (-y_obs) with warped in {'none'/False, 'rank'/True, 'yj'}."""
    warp = "rank" if warped is True else "none" if warped is False else warped
    if warp == "yj":
        return gp_np.yeo_johnson_standardize(y_obs)
    raw = -np.asarray(y_obs, float)
    if warp == "rank" and len(raw) >= 3:
        u = (rankdata(raw) - 0.5) / len(raw)
        z = ndtri(np.clip(u, 1e-6, 1.0 - 1e-6))
    else:
        z = raw
    std = float(np.std(z, ddof=1)) if len(z) > 1 else 1.0
    return (z - float(np.mean(z))) / max(std, 1e-9)


def _key_of(x: np.ndarray, q: int = DEFAULT_Q) -> tuple[int, ...]:
    return tuple(np.rint(np.clip(x, 0.0, 1.0) * (q - 1)).astype(int).tolist())


class _Evaluator:
    """Tracks budget, clean vs noisy evaluations, and optional grid-point cache."""

    def __init__(self, fn: ProbeFunction, X0: np.ndarray, budget: int, seed: int, snap_grid: bool, dedup: bool = True):
        self.fn = fn
        self.budget = int(budget)
        self.snap_grid = bool(snap_grid)
        self.dedup = bool(dedup) and (fn.noise_mode == "none" or fn.noise_sigma <= 0.0)
        self.noise_rng = np.random.default_rng(seed_of("probe-noise", fn.fid, seed))
        self.pts: list[np.ndarray] = []
        self.y_obs: list[float] = []
        self.y_clean: list[float] = []
        self.seen: dict[tuple[int, ...], float] = {}
        for x in X0[:budget]:
            self.eval_one(x, force_record=True)

    @property
    def n(self) -> int:
        return len(self.pts)

    @property
    def X_arr(self) -> np.ndarray:
        return np.vstack(self.pts)

    @property
    def y_obs_arr(self) -> np.ndarray:
        return np.asarray(self.y_obs, float)

    def eval_one(self, x: np.ndarray, force_record: bool = False) -> float:
        x = snap_point(x, self.fn, snap_grid=self.snap_grid)
        k = _key_of(x)
        if self.dedup and not force_record and k in self.seen:
            return self.seen[k]
        if len(self.pts) >= self.budget:
            raise _BudgetDone
        yo, yc = self.fn.eval_noisy(x[None], self.noise_rng)
        vo, vc = float(yo[0]), float(yc[0])
        self.pts.append(x)
        self.y_obs.append(vo)
        self.y_clean.append(vc)
        if self.dedup:
            self.seen[k] = vo
        return vo


class _BudgetDone(Exception):
    pass


class _Stuck(Exception):
    pass


# -------------------------------------------------------------------------------------- GP-based Optimizers
def _fit_mle_noisy(X: np.ndarray, z: np.ndarray, kind: str = "m32",
                   ls_bounds=(0.02, 2.0), var_bounds=(0.05, 20.0), noise_bounds=(1e-6, 2.0)):
    """Joint MLE over (ls_1..d, var, noise) using gp_np.kernel + analytic gradients."""
    n, d = X.shape
    lo = np.array([ls_bounds[0]] * d + [var_bounds[0], noise_bounds[0]], float)
    hi = np.array([ls_bounds[1]] * d + [var_bounds[1], noise_bounds[1]], float)
    v0 = np.array([0.25] * d + [1.0, 0.05], float)
    p0 = np.clip((v0 - lo) / (hi - lo), 1e-12, 1 - 1e-12)
    raw0 = np.log(p0) - np.log1p(-p0)

    def value(raw):
        sig = expit(raw)
        return lo + (hi - lo) * sig, (hi - lo) * sig * (1.0 - sig)

    def obj(raw):
        v, dv = value(raw)
        ls, var, noise = v[:d], float(v[d]), float(v[d + 1])
        K, g, D = gp_np.kernel(X, X, kind, ls, var)
        L, _ = gp_np.chol(K + noise * np.eye(n))
        alpha = cho_solve((L, True), z)
        val = 0.5 * float(z @ alpha) + float(np.log(np.diag(L)).sum()) + 0.5 * n * math.log(2.0 * math.pi)
        A = np.outer(alpha, alpha) - cho_solve((L, True), np.eye(n))
        grad_log = np.empty(d + 2)
        for j in range(d):
            dK = var * g * (-2.0 * D[..., j] ** 2)
            grad_log[j] = -0.5 * float((A * dK).sum())
        grad_log[d] = -0.5 * float((A * K).sum())
        grad_log[d + 1] = -0.5 * float(np.trace(A)) * noise
        return val / n, (grad_log / v) * dv / n

    try:
        res = minimize(obj, raw0, jac=True, method="L-BFGS-B", options={"maxiter": 80})
        v = value(res.x)[0]
        if res.status in (0, 1) and np.isfinite(res.fun) and np.isfinite(v).all():
            return v[:d].copy(), float(v[d]), float(v[d + 1])
    except Exception:
        pass
    return v0[:d].copy(), float(v0[d]), float(v0[d + 1])


def _propose_ei(gp: gp_np.GP, best_z: float, rng: np.random.Generator, raw: int = 512, restarts: int = 6) -> np.ndarray:
    """Maximize analytic Expected Improvement (with log-tail stability) on [0,1]^d."""
    d = gp.X.shape[1]
    R = qmc.Sobol(d, scramble=True, seed=rng).random(raw)

    def ei_vals(Xs):
        mu, sd = gp.predict(Xs)
        u = (mu - best_z) / np.maximum(sd, 1e-9)
        pdf = np.exp(-0.5 * np.clip(u, -30.0, 30.0) ** 2) / math.sqrt(2.0 * math.pi)
        cdf = ndtr(u)
        ei = np.maximum(sd * (u * cdf + pdf), 0.0)
        # Tie-breaker via UCB when EI underflows everywhere
        return np.where(ei > 1e-15, np.log(ei + 1e-30), -35.0 + u)

    scores = ei_vals(R)
    top_idx = np.argsort(scores)[-restarts:]
    best_x, best_s = R[top_idx[-1]].copy(), float(scores[top_idx[-1]])
    bounds = [(0.0, 1.0)] * d
    for idx in top_idx:
        try:
            res = minimize(
                lambda x: -float(ei_vals(np.asarray(x, float)[None])[0]),
                R[idx],
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 40},
            )
            xc = np.clip(res.x, 0.0, 1.0)
            sc = float(ei_vals(xc[None])[0])
            if np.isfinite(sc) and sc > best_s:
                best_x, best_s = xc, sc
        except Exception:
            pass
    return best_x


def _run_gp(
    ev: _Evaluator,
    key: str,
    warped: str | bool = False,
    acq: str = "ucb",
    fit_noise: bool = False,
    hvarfner_prior: bool = False,
    use_map_api: bool = False,
):
    d = ev.fn.dim
    kind = "m52" if acq in ("ei", "log_ei") else "m32"
    if use_map_api or acq in ("ei", "log_ei"):
        # Identical bounds/init/maxiter/os_prior for GP_LOGEI vs GP_LOGEI_FLAT;
        # upper bound 10*sqrt(d) sits well above Hvarfner's prior median (4.11*sqrt(d)).
        ls_bounds = (0.01 * math.sqrt(d), 10.0 * math.sqrt(d))
    else:
        scale_d = math.sqrt(d / 2.0)
        ls_bounds = (0.02 * scale_d, 2.0 * scale_d)
    os_bounds = (0.05, 20.0)
    fallback = np.random.default_rng(seed_of("gp-fb", key))
    while ev.n < ev.budget:
        X = ev.X_arr
        z = _warp_y(ev.y_obs_arr, warped=warped)
        rng = np.random.default_rng(seed_of(key, ev.n))
        try:
            if use_map_api or acq in ("ei", "log_ei") or hvarfner_prior or fit_noise:
                ls, var, noise, _ = gp_np.fit_map(
                    X, z, kind, ls_bounds, os_bounds,
                    noise=1e-6, fit_noise=fit_noise,
                    hvarfner_prior=hvarfner_prior, os_prior=True,
                )
            else:
                noise = 1e-6
                ls, var, _ = gp_np.fit_mle(X, z, kind, ls_bounds, os_bounds, noise=noise)
            gp = gp_np.GP(X, z, kind, ls, var, noise)
            if acq in ("ei", "log_ei"):
                best_z = float(gp.predict(X)[0].max()) if fit_noise else float(z.max())
                raw_n = 256 if d <= 4 else 512
                restarts = 6 if d <= 6 else 4
                x, _ = gp_np.propose_log_ei(gp, best_z, restarts, raw_n, rng)
            else:
                x, _ = gp_np.propose_ucb(gp, 4.0, 6 if d <= 6 else 4, 256 if d <= 6 else 512, rng)
        except Exception:
            x = ev.fn.sample_uniform(1, fallback)[0]
        ev.eval_one(x, force_record=True)


def _run_turbo(ev: _Evaluator, key: str):
    """Pure-NumPy TuRBO-1: local Yeo-Johnson warped GP + Hvarfner prior + EXACT joint Cholesky Thompson sampling
    inside an adaptive lengthscale-weighted trust region, with faithful full-state restarts (Eriksson et al. 2019)."""
    d = ev.fn.dim
    rng = np.random.default_rng(seed_of("turbo", key))
    L_init, L_min, L_max = 0.8, 0.5 ** 6, 1.6
    succ_tol, fail_tol = 3, max(4, d)
    n_init_tr = max(4, d + 1)
    L, succ, fail = L_init, 0, 0
    best_y = float(np.min(ev.y_obs_arr))
    tr_start = 0
    ls_bounds = (0.01 * math.sqrt(d), 10.0 * math.sqrt(d))

    while ev.n < ev.budget:
        X = ev.X_arr[tr_start:]
        y = ev.y_obs_arr[tr_start:]
        in_warmup = len(X) < n_init_tr
        if in_warmup:
            x = ev.fn.sample_uniform(1, rng)[0]
        else:
            z = _warp_y(y, warped="yj")
            center = X[int(np.argmin(y))]
            try:
                ls, var, noise, _ = gp_np.fit_map(
                    X, z, "m52", ls_bounds, (0.05, 20.0),
                    noise=1e-5, fit_noise=(ev.fn.noise_sigma > 0), hvarfner_prior=True, os_prior=True,
                )
                gp = gp_np.GP(X, z, "m52", ls, var, noise)
                # Lengthscale-weighted trust region around incumbent
                weights = ls / np.exp(np.mean(np.log(np.maximum(ls, 1e-6))))
                weights = weights / np.prod(weights) ** (1.0 / d)
                half = 0.5 * L * weights
                tr_lb = np.clip(center - half, 0.0, 1.0)
                tr_ub = np.clip(center + half, 0.0, 1.0)
                m_pow = 8 if d <= 6 else 9
                n_cand = 1 << m_pow
                sobol = qmc.Sobol(d, scramble=True, seed=rng).random_base2(m_pow)
                C = tr_lb[None, :] + sobol * (tr_ub - tr_lb)[None, :]
                if n_cand > 384:
                    C = C[:384]
                    n_cand = 384
                prob_pert = min(20.0 / d, 1.0)
                mask = rng.uniform(size=(n_cand, d)) < prob_pert
                no_mask = ~mask.any(axis=1)
                if no_mask.any():
                    mask[no_mask, rng.integers(0, d, size=int(no_mask.sum()))] = True
                C = np.where(mask, C, center[None, :])
                mu, cov = gp.predict_cov(C)
                try:
                    L_post, _ = gp_np.chol(cov + 1e-6 * np.eye(len(C)))
                    draw = mu + L_post @ rng.standard_normal(len(C))
                except np.linalg.LinAlgError:
                    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
                    draw = mu + sd * rng.standard_normal(len(C))
                x = C[int(np.argmax(draw))]
            except Exception:
                x = ev.fn.sample_uniform(1, rng)[0]
        vo = ev.eval_one(x, force_record=True)
        if in_warmup:
            # Fresh TR initialization points set the new TR's local best without burning fail counts
            if vo < best_y:
                best_y = vo
            continue
        if vo < best_y - 1e-6 * max(abs(best_y), 1.0):
            best_y = vo
            succ += 1
            fail = 0
        else:
            succ = 0
            fail += 1
        if succ >= succ_tol:
            L = min(2.0 * L, L_max)
            succ = 0
        elif fail >= fail_tol:
            L *= 0.5
            fail = 0
        if L < L_min:
            # Full restart: discard collapsed TR points & reset local TR incumbent
            L, succ, fail = L_init, 0, 0
            tr_start = ev.n
            best_y = float("inf")


def _run_bobyqa(ev: _Evaluator, key: str, rhoend: float = 2e-3):
    """Derivative-free quadratic trust-region interpolation (Py-BOBYQA) with restarts until budget exhaustion.

    Default rhoend=2e-3 aligns the trust-region floor with the Q=1000 token grid spacing (1/999 ~= 1e-3),
    preventing sub-grid quadratic stencil corruption observed in Probe P6 at rhoend=1e-4.
    """
    import pybobyqa  # type: ignore

    d = ev.fn.dim
    r = np.random.default_rng(seed_of("bobyqa", key))
    lb = np.zeros(d, dtype=float)
    ub = np.ones(d, dtype=float)
    noisy = bool(ev.fn.noise_sigma > 0.0)
    first = True
    while ev.n < ev.budget:
        if first:
            x0 = np.clip(ev.pts[int(np.argmin(ev.y_obs))].copy(), 0.0, 1.0)
            rhobeg = 0.15
        else:
            x0 = np.clip(r.uniform(0.05, 0.95, size=d), 0.0, 1.0)
            rhobeg = 0.12
        first = False
        calls = [0]

        def obj(x):
            calls[0] += 1
            if calls[0] > 300:
                raise _Stuck
            return ev.eval_one(np.asarray(x, float))

        before = ev.n
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pybobyqa.solve(
                    obj, x0, bounds=(lb, ub), rhobeg=rhobeg, rhoend=rhoend,
                    maxfun=300, objfun_has_noise=noisy,
                )
        except _BudgetDone:
            break
        except (_Stuck, Exception):
            pass
        if ev.n == before and ev.n < ev.budget:
            ev.eval_one(ev.fn.sample_uniform(1, r)[0], force_record=True)


# -------------------------------------------------------------------------------------- Direct Local Search
def _run_nm(ev: _Evaluator, key: str):
    d = ev.fn.dim
    r = np.random.default_rng(seed_of("nm", key))
    size = 0.12
    while ev.n < ev.budget:
        x0 = ev.pts[int(np.argmin(ev.y_obs))]
        sgn = r.choice([-1.0, 1.0], d)
        sgn = np.where(x0 + sgn * size > 1.0, -1.0, np.where(x0 + sgn * size < 0.0, 1.0, sgn))
        calls = [0]

        def obj(x):
            calls[0] += 1
            if calls[0] > 400:
                raise _Stuck
            return ev.eval_one(x)

        before = ev.n
        try:
            simplex = np.vstack([x0, x0 + np.diag(sgn * size)])
            minimize(
                obj, x0, method="Nelder-Mead", bounds=[(0.0, 1.0)] * d,
                options={"initial_simplex": simplex, "xatol": 1e-4, "fatol": 1e-10, "maxfev": 400},
            )
        except _BudgetDone:
            break
        except _Stuck:
            pass
        if ev.n == before and ev.n < ev.budget:
            ev.eval_one(ev.fn.sample_uniform(1, r)[0], force_record=True)
        size = max(size / 2.0, 1e-3)


def _run_powell(ev: _Evaluator, key: str):
    d = ev.fn.dim
    r = np.random.default_rng(seed_of("powell", key))
    first = True
    while ev.n < ev.budget:
        x0 = ev.pts[int(np.argmin(ev.y_obs))] if first else np.clip(
            ev.pts[int(np.argmin(ev.y_obs))] + r.normal(0.0, 0.08, size=d), 0.0, 1.0
        )
        first = False
        calls = [0]

        def obj(x):
            calls[0] += 1
            if calls[0] > 300:
                raise _Stuck
            return ev.eval_one(x)

        before = ev.n
        try:
            minimize(
                obj, x0, method="Powell", bounds=[(0.0, 1.0)] * d,
                options={"xtol": 1e-3, "ftol": 1e-8, "maxfev": 300},
            )
        except _BudgetDone:
            break
        except (_Stuck, Exception):
            pass
        if ev.n == before and ev.n < ev.budget:
            ev.eval_one(ev.fn.sample_uniform(1, r)[0], force_record=True)


def _run_lbfgs_fd(ev: _Evaluator, key: str):
    d = ev.fn.dim
    r = np.random.default_rng(seed_of("lbfgs", key))
    first = True
    while ev.n < ev.budget:
        x0 = ev.pts[int(np.argmin(ev.y_obs))] if first else r.uniform(0.05, 0.95, size=d)
        first = False
        calls = [0]

        def obj(x):
            calls[0] += 1
            if calls[0] > 200:
                raise _Stuck
            return ev.eval_one(x)

        before = ev.n
        try:
            minimize(
                obj, x0, method="L-BFGS-B", bounds=[(0.0, 1.0)] * d,
                options={"eps": 3e-3, "maxfun": 200, "ftol": 1e-10},
            )
        except _BudgetDone:
            break
        except (_Stuck, Exception):
            pass
        if ev.n == before and ev.n < ev.budget:
            ev.eval_one(ev.fn.sample_uniform(1, r)[0], force_record=True)


# -------------------------------------------------------------------------------------- Evolutionary (CMA-ES, DE)
def _run_cma_numpy(ev: _Evaluator, key: str):
    """Pure-NumPy (mu/mu_w, lambda)-CMA-ES with rank-1 + rank-mu covariance adaptation, CSA, and restarts."""
    d = ev.fn.dim
    rng = np.random.default_rng(seed_of("cma-np", key))
    lam = max(4, 4 + int(3 * math.log(max(d, 2))))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mu_eff = 1.0 / float((w ** 2).sum())
    cc = (4.0 + mu_eff / d) / (d + 4.0 + 2.0 * mu_eff / d)
    cs = (mu_eff + 2.0) / (d + mu_eff + 5.0)
    c1 = 2.0 / ((d + 1.3) ** 2 + mu_eff)
    cmu = min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((d + 2.0) ** 2 + mu_eff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (d + 1.0)) - 1.0) + cs
    chi_n = math.sqrt(d) * (1.0 - 1.0 / (4.0 * d) + 1.0 / (21.0 * d * d))

    restart_idx = 0
    top_k = max(2, len(ev.pts) // 2)
    top_x = ev.X_arr[np.argsort(ev.y_obs_arr)[:top_k]]
    sigma_init = float(np.clip(np.mean(np.std(top_x, axis=0)), 0.12, 0.30))
    while ev.n < ev.budget:
        mean = ev.pts[int(np.argmin(ev.y_obs))].copy() if restart_idx == 0 else rng.uniform(0.15, 0.85, size=d)
        sigma = sigma_init if restart_idx == 0 else 0.20
        restart_idx += 1
        pc, ps = np.zeros(d), np.zeros(d)
        C = np.eye(d)
        gen = 0
        while ev.n < ev.budget and sigma > 1e-4 and sigma < 2.0:
            gen += 1
            eigvals, B = np.linalg.eigh(0.5 * (C + C.T))
            eigvals = np.maximum(eigvals, 1e-12)
            D = np.sqrt(eigvals)
            invsqrtC = (B / D[None, :]) @ B.T
            xs, ys, zs = [], [], []
            for _ in range(lam):
                if ev.n >= ev.budget:
                    break
                z = rng.standard_normal(d)
                x = np.clip(mean + sigma * (B @ (D * z)), 0.0, 1.0)
                try:
                    val = ev.eval_one(x, force_record=True)
                except _BudgetDone:
                    break
                xs.append(x)
                ys.append(val)
                zs.append(z)
            if len(xs) < mu:
                break
            order = np.argsort(ys)
            sel_x = np.asarray([xs[idx] for idx in order[:mu]])
            old_mean = mean.copy()
            mean = (w[:, None] * sel_x).sum(axis=0)
            y_step = (mean - old_mean) / max(sigma, 1e-12)
            ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mu_eff) * (invsqrtC @ y_step)
            hsig = float(np.linalg.norm(ps) / math.sqrt(max(1.0 - (1.0 - cs) ** (2 * gen), 1e-12)) < (1.4 + 2.0 / (d + 1.0)) * chi_n)
            pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mu_eff) * y_step
            artmp = (sel_x - old_mean[None, :]) / max(sigma, 1e-12)
            C = (1.0 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * C) + cmu * (artmp.T @ (w[:, None] * artmp))
            sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chi_n - 1.0))


def _run_cma(ev: _Evaluator, key: str):
    try:
        import cma  # type: ignore
    except Exception:
        _run_cma_numpy(ev, key)
        return
    d = ev.fn.dim
    rng = np.random.default_rng(seed_of("cma", key))
    restart_idx = 0
    top_k = max(2, len(ev.pts) // 2)
    top_x = ev.X_arr[np.argsort(ev.y_obs_arr)[:top_k]]
    sigma_init = float(np.clip(np.mean(np.std(top_x, axis=0)), 0.12, 0.30))
    while ev.n < ev.budget:
        x0 = ev.pts[int(np.argmin(ev.y_obs))].copy() if restart_idx == 0 else rng.uniform(0.15, 0.85, size=d)
        sigma0 = sigma_init if restart_idx == 0 else 0.20
        restart_idx += 1
        opts = {
            "bounds": [0.0, 1.0],
            "seed": int(rng.integers(1, 2**30)),
            "verbose": -9,
            "verb_log": 0,
            "tolfun": 1e-11,
            "tolx": 1e-5,
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            es = cma.CMAEvolutionStrategy(x0.tolist(), sigma0, opts)
            while ev.n < ev.budget and not es.stop():
                cands = es.ask()
                fits, eval_cands = [], []
                for c in cands:
                    if ev.n >= ev.budget:
                        break
                    try:
                        fits.append(ev.eval_one(np.asarray(c, float), force_record=True))
                        eval_cands.append(c)
                    except _BudgetDone:
                        break
                if len(fits) == len(cands):
                    es.tell(eval_cands, fits)
                else:
                    break


def _run_de(ev: _Evaluator, key: str):
    """Small-population adaptive Differential Evolution (current-to-best/1/bin) tuned for 50-200 evals."""
    d = ev.fn.dim
    rng = np.random.default_rng(seed_of("de", key))
    pop_size = max(6, min(12, ev.n))
    # Initialize population from best points of initial design
    order = np.argsort(ev.y_obs_arr)[:pop_size]
    pop_X = ev.X_arr[order].copy()
    pop_y = ev.y_obs_arr[order].copy()
    while len(pop_X) < pop_size and ev.n < ev.budget:
        x = ev.fn.sample_uniform(1, rng)[0]
        v = ev.eval_one(x, force_record=True)
        pop_X = np.vstack([pop_X, x])
        pop_y = np.append(pop_y, v)

    F, CR = 0.65, 0.85
    while ev.n < ev.budget:
        best_idx = int(np.argmin(pop_y))
        for j in range(len(pop_X)):
            if ev.n >= ev.budget:
                break
            pool = [k for k in range(len(pop_X)) if k != j]
            r1, r2 = rng.choice(pool, size=2, replace=False)
            F_j = float(rng.uniform(0.4, 0.9))
            mutant = pop_X[j] + F_j * (pop_X[best_idx] - pop_X[j]) + F * (pop_X[r1] - pop_X[r2])
            cross = rng.uniform(size=d) < CR
            cross[int(rng.integers(0, d))] = True
            trial = np.clip(np.where(cross, mutant, pop_X[j]), 0.0, 1.0)
            v = ev.eval_one(trial, force_record=True)
            if v <= pop_y[j]:
                pop_X[j] = snap_point(trial, ev.fn, snap_grid=ev.snap_grid)
                pop_y[j] = v


# -------------------------------------------------------------------------------------- HPO-Native Surrogates (CQR, RF_BO, TPE, REA)
def _generate_candidates(ev: _Evaluator, rng: np.random.Generator, n_global: int = 384, n_local: int = 128) -> np.ndarray:
    """Mix of global uniform/Sobol candidates and local perturbations around top-k incumbents."""
    glob = ev.fn.sample_uniform(n_global, rng)
    top_k = min(5, ev.n)
    top_idx = np.argsort(ev.y_obs_arr)[:top_k]
    locs = []
    for _ in range(n_local):
        base = ev.pts[int(rng.choice(top_idx))].copy()
        for j, vs in enumerate(ev.fn.var_specs):
            if vs.vtype == "CAT":
                if rng.uniform() < 0.25:
                    base[j] = (int(rng.integers(0, vs.n_categories)) + 0.5) / vs.n_categories
            elif vs.vtype == "INT":
                if rng.uniform() < 0.35:
                    n_vals = int(vs.upper - vs.lower) + 1
                    cur = min(int(base[j] * n_vals), n_vals - 1)
                    step = int(rng.choice([-2, -1, 1, 2]))
                    base[j] = (int(np.clip(cur + step, 0, n_vals - 1)) + 0.5) / n_vals
            else:
                if rng.uniform() < min(3.0 / ev.fn.dim, 1.0):
                    base[j] = float(np.clip(base[j] + rng.normal(0.0, 0.08), 0.0, 1.0))
        locs.append(base)
    C = np.vstack([glob, np.asarray(locs)])
    return snap_point(C, ev.fn, snap_grid=ev.snap_grid)


def _run_cqr(ev: _Evaluator, key: str):
    """Conformalized Quantile Regression with Thompson Sampling (Salinas et al. ICML'23 / BBO-Pile Appendix C).

    Fits quantile regression models at quantiles Q = [0.1, 0.25, 0.5, 0.75, 0.9], computes split-conformal
    calibration offsets gamma_q on a held-out calibration split, and performs Thompson Sampling by drawing
    a random quantile q in Q and selecting argmin_x (y_hat_q(x) + gamma_q).
    """
    from sklearn.ensemble import GradientBoostingRegressor

    rng = np.random.default_rng(seed_of("cqr", key))
    quantiles = (0.10, 0.25, 0.50, 0.75, 0.90)

    while ev.n < ev.budget:
        X_feat = _featurize(ev.X_arr, ev.fn)
        y = ev.y_obs_arr
        n = len(y)
        # Standardize y for stable GBDT quantile fitting
        y_med = float(np.median(y))
        y_scale = float(max(np.percentile(y, 75.0) - np.percentile(y, 25.0), np.std(y), 1e-9))
        ys = np.clip((y - y_med) / y_scale, -20.0, 20.0)

        C = _generate_candidates(ev, rng, n_global=384, n_local=128)
        C_feat = _featurize(C, ev.fn)
        q = float(rng.choice(quantiles))

        try:
            # Split-conformal calibration (75% fit, 25% calibration when n >= 12)
            if n >= 12:
                perm = rng.permutation(n)
                n_cal = max(3, int(round(0.25 * n)))
                cal_idx, tr_idx = perm[:n_cal], perm[n_cal:]
                reg = GradientBoostingRegressor(
                    loss="quantile", alpha=q, n_estimators=40, max_depth=3,
                    learning_rate=0.1, subsample=0.8, random_state=int(rng.integers(2**30)),
                )
                reg.fit(X_feat[tr_idx], ys[tr_idx])
                cal_res = ys[cal_idx] - reg.predict(X_feat[cal_idx])
                # Finite-sample conformal quantile offset
                level = min(max(q * (1.0 + 1.0 / n_cal), 0.0), 1.0)
                gamma = float(np.quantile(cal_res, level))
                # Refit on full data for prediction sharpness + conformal shift
                reg_full = GradientBoostingRegressor(
                    loss="quantile", alpha=q, n_estimators=40, max_depth=3,
                    learning_rate=0.1, subsample=0.8, random_state=int(rng.integers(2**30)),
                )
                reg_full.fit(X_feat, ys)
                preds = reg_full.predict(C_feat) + gamma
            else:
                reg = GradientBoostingRegressor(
                    loss="quantile", alpha=q, n_estimators=25, max_depth=2,
                    learning_rate=0.1, random_state=int(rng.integers(2**30)),
                )
                reg.fit(X_feat, ys)
                preds = reg.predict(C_feat)
            # Avoid exact repeats when noiseless
            if ev.dedup:
                for idx in np.argsort(preds):
                    if _key_of(C[idx]) not in ev.seen:
                        x = C[idx]
                        break
                else:
                    x = C[int(np.argmin(preds))]
            else:
                x = C[int(np.argmin(preds))]
        except Exception:
            x = ev.fn.sample_uniform(1, rng)[0]
        ev.eval_one(x, force_record=True)


def _run_rf_bo(ev: _Evaluator, key: str):
    """SMAC-style ExtraTreesRegressor surrogate with ensemble Thompson Sampling / LCB."""
    from sklearn.ensemble import ExtraTreesRegressor

    rng = np.random.default_rng(seed_of("rf-bo", key))
    while ev.n < ev.budget:
        X_feat = _featurize(ev.X_arr, ev.fn)
        y = _warp_y(ev.y_obs_arr, warped=True)  # maximization target
        C = _generate_candidates(ev, rng, n_global=384, n_local=128)
        C_feat = _featurize(C, ev.fn)
        try:
            rf = ExtraTreesRegressor(
                n_estimators=32, min_samples_leaf=2, random_state=int(rng.integers(2**30)), n_jobs=1
            )
            rf.fit(X_feat, y)
            tree_preds = np.array([t.predict(C_feat) for t in rf.estimators_])
            mu = tree_preds.mean(axis=0)
            sd = tree_preds.std(axis=0)
            score = mu + 1.5 * sd
            if ev.dedup:
                for idx in np.argsort(-score):
                    if _key_of(C[idx]) not in ev.seen:
                        x = C[idx]
                        break
                else:
                    x = C[int(np.argmax(score))]
            else:
                x = C[int(np.argmax(score))]
        except Exception:
            x = ev.fn.sample_uniform(1, rng)[0]
        ev.eval_one(x, force_record=True)


def _run_tpe_numpy(ev: _Evaluator, key: str):
    """Pure-NumPy multivariate-style TPE (Parzen KDE ratio l(x)/g(x) over candidate pool)."""
    rng = np.random.default_rng(seed_of("tpe-np", key))
    gamma = 0.25
    while ev.n < ev.budget:
        X = ev.X_arr
        y = ev.y_obs_arr
        n = len(y)
        n_good = max(2, int(math.ceil(gamma * n)))
        order = np.argsort(y)
        X_good, X_bad = X[order[:n_good]], X[order[n_good:]]
        if len(X_bad) == 0:
            X_bad = X_good
        C = _generate_candidates(ev, rng, n_global=256, n_local=128)
        # Factorized Parzen density ratio (Gaussian KDE for continuous, Dirichlet-smoothed histogram for CAT)
        log_l = np.zeros(len(C))
        log_g = np.zeros(len(C))
        for j, vs in enumerate(ev.fn.var_specs):
            if vs.vtype == "CAT":
                k = vs.n_categories
                cg = np.minimum((X_good[:, j] * k).astype(int), k - 1)
                cb = np.minimum((X_bad[:, j] * k).astype(int), k - 1)
                cc = np.minimum((C[:, j] * k).astype(int), k - 1)
                pg = (np.bincount(cg, minlength=k) + 1.0) / (len(cg) + k)
                pb = (np.bincount(cb, minlength=k) + 1.0) / (len(cb) + k)
                log_l += np.log(pg[cc])
                log_g += np.log(pb[cc])
            else:
                bw_l = max(0.10, float(np.std(X_good[:, j])) * (len(X_good) ** -0.2))
                bw_g = max(0.15, float(np.std(X_bad[:, j])) * (len(X_bad) ** -0.2))
                dl = -0.5 * ((C[:, j : j + 1] - X_good[None, :, j]) / bw_l) ** 2
                dg = -0.5 * ((C[:, j : j + 1] - X_bad[None, :, j]) / bw_g) ** 2
                # Include uniform prior weight 1/(n+1) to match Optuna TPE
                ml = np.max(dl, axis=1)
                mg = np.max(dg, axis=1)
                pl = np.exp(ml) * np.sum(np.exp(dl - ml[:, None]), axis=1) / (bw_l * math.sqrt(2 * math.pi)) + 1.0
                pg_ = np.exp(mg) * np.sum(np.exp(dg - mg[:, None]), axis=1) / (bw_g * math.sqrt(2 * math.pi)) + 1.0
                log_l += np.log(pl / (len(X_good) + 1.0))
                log_g += np.log(pg_ / (len(X_bad) + 1.0))
        ratio = log_l - log_g
        if ev.dedup:
            for idx in np.argsort(-ratio):
                if _key_of(C[idx]) not in ev.seen:
                    x = C[idx]
                    break
            else:
                x = C[int(np.argmax(ratio))]
        else:
            x = C[int(np.argmax(ratio))]
        ev.eval_one(x, force_record=True)


def _run_tpe(ev: _Evaluator, key: str):
    try:
        import optuna  # type: ignore
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except Exception:
        _run_tpe_numpy(ev, key)
        return

    rng = np.random.default_rng(seed_of("tpe", key))
    sampler = optuna.samplers.TPESampler(seed=int(rng.integers(2**30)), multivariate=True, warn_independent_sampling=False)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    dists = {}
    for j, vs in enumerate(ev.fn.var_specs):
        if vs.vtype == "CAT":
            dists[f"x{j}"] = optuna.distributions.CategoricalDistribution(list(range(vs.n_categories)))
        elif vs.vtype == "INT":
            n_vals = int(vs.upper - vs.lower) + 1
            dists[f"x{j}"] = optuna.distributions.IntDistribution(0, n_vals - 1)
        else:
            dists[f"x{j}"] = optuna.distributions.FloatDistribution(0.0, 1.0)

    def _to_params(x: np.ndarray) -> dict:
        p = {}
        for j, vs in enumerate(ev.fn.var_specs):
            if vs.vtype == "CAT":
                p[f"x{j}"] = min(int(x[j] * vs.n_categories), vs.n_categories - 1)
            elif vs.vtype == "INT":
                n_vals = int(vs.upper - vs.lower) + 1
                p[f"x{j}"] = min(int(x[j] * n_vals), n_vals - 1)
            else:
                p[f"x{j}"] = float(np.clip(x[j], 0.0, 1.0))
        return p

    # Tell Optuna the shared initial design
    for x0, y0 in zip(ev.pts, ev.y_obs):
        study.add_trial(optuna.trial.create_trial(params=_to_params(x0), distributions=dists, value=float(y0)))

    while ev.n < ev.budget:
        trial = study.ask(dists)
        x = np.zeros(ev.fn.dim, dtype=float)
        for j, vs in enumerate(ev.fn.var_specs):
            v = trial.params[f"x{j}"]
            if vs.vtype == "CAT":
                x[j] = (int(v) + 0.5) / vs.n_categories
            elif vs.vtype == "INT":
                n_vals = int(vs.upper - vs.lower) + 1
                x[j] = (int(v) + 0.5) / n_vals
            else:
                x[j] = float(v)
        val = ev.eval_one(x, force_record=True)
        study.tell(trial, float(val))


def _run_rea(ev: _Evaluator, key: str, pop_size: int = 20, sample_size: int = 8):
    """Regularized Evolution (Real et al. AAAI'19 / BBO-Pile Appendix C)."""
    rng = np.random.default_rng(seed_of("rea", key))
    history = [(x.copy(), float(y)) for x, y in zip(ev.pts, ev.y_obs)]
    while ev.n < ev.budget:
        pop = history[-pop_size:]
        k = min(sample_size, len(pop))
        sub = [pop[int(idx)] for idx in rng.choice(len(pop), size=k, replace=False)]
        parent = min(sub, key=lambda pair: pair[1])[0].copy()
        # Mutate 1-2 coordinates
        n_mut = 1 if ev.fn.dim <= 4 else int(rng.integers(1, max(2, ev.fn.dim // 2 + 1)))
        for j in rng.choice(ev.fn.dim, size=n_mut, replace=False):
            vs = ev.fn.var_specs[int(j)]
            if vs.vtype == "CAT":
                parent[j] = (int(rng.integers(0, vs.n_categories)) + 0.5) / vs.n_categories
            elif vs.vtype == "INT":
                n_vals = int(vs.upper - vs.lower) + 1
                parent[j] = (int(rng.integers(0, n_vals)) + 0.5) / n_vals
            else:
                parent[j] = float(np.clip(parent[j] + rng.normal(0.0, 0.12), 0.0, 1.0))
        val = ev.eval_one(parent, force_record=True)
        history.append((ev.pts[-1].copy(), val))


def _run_rs(ev: _Evaluator, key: str):
    rng = np.random.default_rng(seed_of("rs", key))
    while ev.n < ev.budget:
        ev.eval_one(ev.fn.sample_uniform(1, rng)[0], force_record=True)


# -------------------------------------------------------------------------------------- Dispatcher
def run_optimizer(
    opt_name: str,
    fn: ProbeFunction,
    X0: np.ndarray,
    budget: int,
    seed: int,
    snap_grid: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run optimizer `opt_name` on `fn` starting from shared `X0`.

    Returns (X, y_obs, y_clean, elapsed_ms) with len == budget.
    """
    warmup_imports()
    t0 = time.perf_counter()
    key = f"{fn.fid}|{seed}|{opt_name}|{budget}|{int(snap_grid)}|{fn.noise_mode}:{fn.noise_sigma}"
    ev = _Evaluator(fn, X0, budget, seed, snap_grid=snap_grid, dedup=True)
    try:
        if opt_name == "GP_UCB":
            _run_gp(ev, key, warped="none", acq="ucb", fit_noise=False, hvarfner_prior=False, use_map_api=False)
        elif opt_name == "GP_WARP":
            _run_gp(ev, key, warped="rank", acq="ucb", fit_noise=False, hvarfner_prior=False, use_map_api=False)
        elif opt_name == "GP_LOGEI":
            _run_gp(ev, key, warped="none", acq="log_ei", fit_noise=False, hvarfner_prior=True, use_map_api=True)
        elif opt_name == "GP_LOGEI_FLAT":
            _run_gp(ev, key, warped="none", acq="log_ei", fit_noise=False, hvarfner_prior=False, use_map_api=True)
        elif opt_name == "GP_YJ_LOGEI":
            _run_gp(ev, key, warped="yj", acq="log_ei", fit_noise=False, hvarfner_prior=True, use_map_api=True)
        elif opt_name in ("GP_RANK_LOGEI", "GP_EI"):
            _run_gp(ev, key, warped="rank", acq="log_ei", fit_noise=False, hvarfner_prior=True, use_map_api=True)
        elif opt_name in ("GP_NOISY_LOGEI", "GP_NOISY"):
            _run_gp(ev, key, warped="yj", acq="log_ei", fit_noise=True, hvarfner_prior=True, use_map_api=True)
        elif opt_name == "TURBO":
            _run_turbo(ev, key)
        elif opt_name == "BOBYQA":
            _run_bobyqa(ev, key, rhoend=2e-3)
        elif opt_name == "BOBYQA_1E4":
            _run_bobyqa(ev, key, rhoend=1e-4)
        elif opt_name == "NM":
            _run_nm(ev, key)
        elif opt_name == "POWELL":
            _run_powell(ev, key)
        elif opt_name == "LBFGS_FD":
            _run_lbfgs_fd(ev, key)
        elif opt_name == "CMA":
            _run_cma(ev, key)
        elif opt_name == "DE":
            _run_de(ev, key)
        elif opt_name == "CQR":
            _run_cqr(ev, key)
        elif opt_name == "RF_BO":
            _run_rf_bo(ev, key)
        elif opt_name == "TPE":
            _run_tpe(ev, key)
        elif opt_name == "REA":
            _run_rea(ev, key)
        elif opt_name == "RS":
            _run_rs(ev, key)
        else:
            raise ValueError(f"Unknown optimizer: {opt_name!r}")
    except _BudgetDone:
        pass
    # Safety pad if an optimizer stopped early
    if ev.n < budget:
        rng = np.random.default_rng(seed_of("pad", key))
        while ev.n < budget:
            ev.eval_one(fn.sample_uniform(1, rng)[0], force_record=True)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    X = ev.X_arr[:budget]
    y_obs = np.asarray(ev.y_obs[:budget], float)
    y_clean = np.asarray(ev.y_clean[:budget], float)
    assert X.shape == (budget, fn.dim), f"{opt_name} returned {X.shape}, expected {(budget, fn.dim)}"
    return X, y_obs, y_clean, elapsed_ms
