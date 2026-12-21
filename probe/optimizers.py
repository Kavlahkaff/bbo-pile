"""Stage-1 continuous teacher portfolio and Probe P7 optimizers.

Core orthogonal K=4 + RS portfolio validated by Probes P1–P7:
  - GP_YJ_LOGEI    (Global BO: Matérn-5/2, Yeo-Johnson warp, Hvarfner sqrt(d) prior, analytic LogEI)
  - BOBYQA         (Quadratic trust-region local search: Py-BOBYQA with Q=1000-aligned rhoend=2e-3)
  - TURBO          (Trust-region BO: local Yeo-Johnson GP + exact joint Cholesky Thompson sampling + full restarts)
  - NM             (Simplex direct search with deduplicated evaluations)
  - RS             (Random search floor)

Optional controls / Stage-1B readiness:
  - GP_LOGEI       (Unwarped analytic LogEI GP)
  - GP_NOISY_LOGEI (Yeo-Johnson LogEI GP with fitted observation noise, for future Stage-1B noisy track)
  - BOBYQA_1E4     (Legacy Py-BOBYQA control with rhoend=1e-4)
"""
from __future__ import annotations

import math
import time
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from datagen import gp_np
from datagen.functions import seed_of
from datagen.optimizers import SEARCH
from probe import DEFAULT_Q
from probe.landscapes import ProbeFunction

STAGE1_OPTS = ["GP_YJ_LOGEI", "BOBYQA", "TURBO", "NM", "RS"]
PROBE_P7_GEN_OPTS = ["GP_YJ_LOGEI", "GP_LOGEI", "TURBO", "BOBYQA", "BOBYQA_1E4", "NM", "RS"]
PROBE_P7_BAL_OPTS = list(STAGE1_OPTS)


def has_bobyqa() -> bool:
    try:
        import pybobyqa  # noqa: F401
        return True
    except Exception:
        return False


_WARMED_UP = False


def warmup_imports() -> None:
    """Pre-import optional packages once per worker process before timing starts."""
    global _WARMED_UP
    if _WARMED_UP:
        return
    for mod in ("ioh", "pybobyqa", "sklearn.ensemble"):
        try:
            __import__(mod)
        except Exception:
            pass
    _WARMED_UP = True


def get_backend_info() -> dict[str, str]:
    """Report active required backends so silent fallbacks are impossible to miss."""
    info: dict[str, str] = {}
    for mod, key in [("ioh", "ioh"), ("pybobyqa", "bobyqa")]:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "installed")
            info[key] = f"{mod}=={ver}"
        except Exception:
            info[key] = "missing"
    return info


def snap_point(x: np.ndarray, fn: ProbeFunction, snap_grid: bool = True, q: int = DEFAULT_Q) -> np.ndarray:
    """Clip to [0,1]^d and optionally snap continuous coords to token grid k/(q-1)."""
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    if snap_grid:
        return np.round(x * (q - 1)) / (q - 1)
    return x


def initial_design(fn: ProbeFunction, seed: int, snap_grid: bool = True) -> np.ndarray:
    """Shared uniform initial design per (fn, seed): [d+3 .. min(2d+6, 20)] (matches [5..10] at d=2)."""
    d = fn.dim
    r = np.random.default_rng(seed_of("probe-init", fn.fid, seed))
    n_lo, n_hi = d + 3, min(2 * d + 6, 20)
    n0 = int(r.integers(n_lo, n_hi + 1))
    X0 = fn.sample_uniform(n0, r)
    return snap_point(X0, fn, snap_grid=snap_grid)


def _warp_y(y_obs: np.ndarray, warped: str = "yj", return_lambda: bool = False):
    """Standardize maximization target (-y_obs) with warped in {'none', 'yj'}."""
    if warped == "yj":
        return gp_np.yeo_johnson_standardize(y_obs, return_lambda=return_lambda)
    z = -np.asarray(y_obs, float)
    std = float(np.std(z, ddof=1)) if len(z) > 1 else 1.0
    out = (z - float(np.mean(z))) / max(std, 1e-9)
    return (out, 1.0) if return_lambda else out


def _key_of(x: np.ndarray, q: int = DEFAULT_Q) -> tuple[int, ...]:
    return tuple(np.rint(np.clip(x, 0.0, 1.0) * (q - 1)).astype(int).tolist())


class _BudgetDone(Exception):
    pass


class _Stuck(Exception):
    pass


class _Evaluator:
    """Tracks budget, clean vs noisy evaluations, and noiseless grid-point deduplication."""

    def __init__(
        self,
        fn: ProbeFunction,
        X0: np.ndarray,
        budget: int,
        seed: int,
        snap_grid: bool,
        dedup: bool = True,
        y_obs0: np.ndarray | None = None,
        y_clean0: np.ndarray | None = None,
    ):
        self.fn = fn
        self.budget = int(budget)
        self.snap_grid = bool(snap_grid)
        self.dedup = bool(dedup) and (fn.noise_mode == "none" or fn.noise_sigma <= 0.0)
        self.noise_rng = np.random.default_rng(seed_of("probe-noise", fn.fid, seed))
        self.pts: list[np.ndarray] = []
        self.y_obs: list[float] = []
        self.y_clean: list[float] = []
        self.seen: dict[tuple[int, ...], float] = {}
        if y_obs0 is not None and y_clean0 is not None:
            for x, vo, vc in zip(X0[:budget], y_obs0[:budget], y_clean0[:budget]):
                xs = snap_point(x, self.fn, snap_grid=self.snap_grid)
                self.pts.append(xs)
                self.y_obs.append(float(vo))
                self.y_clean.append(float(vc))
                if self.dedup:
                    self.seen[_key_of(xs)] = float(vo)
        else:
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


def _run_gp(
    ev: _Evaluator,
    key: str,
    warped: str = "yj",
    fit_noise: bool = False,
    search: str = "long",
    trace: dict | None = None,
):
    """Matérn-5/2 MAP GP with Hvarfner sqrt(d) lengthscale prior and analytic LogEI.

    search="short" is the setting of the probes P1-P7. Two runs on the same history then agree (within 10 grid steps) in only 51% of
    the cases at proposal 10 in 2D, against 90% with "long", which also finds better points (-0.09 in mean log regret)."""
    d = ev.fn.dim
    ls_bounds = (0.01 * math.sqrt(d), 10.0 * math.sqrt(d))
    os_bounds = (0.05, 20.0)
    fallback = np.random.default_rng(seed_of("gp-fb", key))
    if trace is not None:
        trace["ls"] = []
        if warped == "yj":
            trace["yj_lambda"] = []
    while ev.n < ev.budget:
        X = ev.X_arr
        z, lmbda = _warp_y(ev.y_obs_arr, warped=warped, return_lambda=True)
        rng = np.random.default_rng(seed_of(key, ev.n))
        ls_rec = None
        try:
            ls, var, noise, _ = gp_np.fit_map(
                X, z, "m52", ls_bounds, os_bounds,
                noise=1e-6, fit_noise=fit_noise, hvarfner_prior=True, os_prior=True,
            )
            ls_rec = [round(float(v), 5) for v in ls]
            gp = gp_np.GP(X, z, "m52", ls, var, noise)
            best_z = float(gp.predict(X)[0].max()) if fit_noise else float(z.max())
            if search == "long":
                restarts, raw_n = SEARCH["long"]
            else:
                restarts, raw_n = 6 if d <= 6 else 4, 256 if d <= 4 else 512
            x, _ = gp_np.propose_log_ei(gp, best_z, restarts, raw_n, rng)
        except Exception:
            x = ev.fn.sample_uniform(1, fallback)[0]
        if trace is not None:
            trace["ls"].append(ls_rec)
            if warped == "yj":
                trace["yj_lambda"].append(round(float(lmbda), 4))
        ev.eval_one(x, force_record=True)


def _run_turbo(ev: _Evaluator, key: str, trace: dict | None = None):
    """Pure-NumPy TuRBO-1: local Yeo-Johnson GP + Hvarfner prior + exact joint Cholesky Thompson sampling + restarts."""
    d = ev.fn.dim
    rng = np.random.default_rng(seed_of("turbo", key))
    L_init, L_min, L_max = 0.8, 0.5 ** 6, 1.6
    succ_tol, fail_tol = 3, max(4, d)
    n_init_tr = max(4, d + 1)
    L, succ, fail = L_init, 0, 0
    best_y = float(np.min(ev.y_obs_arr))
    tr_start = 0
    ls_bounds = (0.01 * math.sqrt(d), 10.0 * math.sqrt(d))
    if trace is not None:
        trace["ls"] = []
        trace["tr_len"] = []
        trace["yj_lambda"] = []

    while ev.n < ev.budget:
        X = ev.X_arr[tr_start:]
        y = ev.y_obs_arr[tr_start:]
        in_warmup = len(X) < n_init_tr
        ls_rec = None
        lmbda_rec = None
        L_before = float(L)
        if in_warmup:
            x = ev.fn.sample_uniform(1, rng)[0]
        else:
            z, lmbda = _warp_y(y, warped="yj", return_lambda=True)
            lmbda_rec = round(float(lmbda), 4)
            center = X[int(np.argmin(y))]
            try:
                ls, var, noise, _ = gp_np.fit_map(
                    X, z, "m52", ls_bounds, (0.05, 20.0),
                    noise=1e-5, fit_noise=(ev.fn.noise_sigma > 0), hvarfner_prior=True, os_prior=True,
                )
                ls_rec = [round(float(v), 5) for v in ls]
                gp = gp_np.GP(X, z, "m52", ls, var, noise)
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
        if trace is not None:
            trace["ls"].append(ls_rec)
            trace["tr_len"].append(round(L_before, 5))
            trace["yj_lambda"].append(lmbda_rec)
        vo = ev.eval_one(x, force_record=True)
        if in_warmup:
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
            L, succ, fail = L_init, 0, 0
            tr_start = ev.n
            best_y = float("inf")


def _run_bobyqa(ev: _Evaluator, key: str, rhoend: float = 2e-3, trace: dict | None = None):
    """Derivative-free quadratic trust-region interpolation (Py-BOBYQA) with restarts until budget exhaustion.

    Default rhoend=2e-3 aligns with Q=1000 grid spacing (1/999 ~= 1e-3), reducing snapping loss by 28%-46%.
    """
    import pybobyqa  # type: ignore

    d = ev.fn.dim
    r = np.random.default_rng(seed_of("bobyqa", key))
    lb = np.zeros(d, dtype=float)
    ub = np.ones(d, dtype=float)
    noisy = bool(ev.fn.noise_sigma > 0.0)
    first = True
    if trace is not None:
        trace["restarts"] = []
    while ev.n < ev.budget:
        if trace is not None:
            trace["restarts"].append(int(ev.n))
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


def _run_nm(ev: _Evaluator, key: str):
    """Nelder-Mead simplex search with shrinking restarts and cached evaluation deduplication."""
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


def _run_rs(ev: _Evaluator, key: str):
    rng = np.random.default_rng(seed_of("rs", key))
    while ev.n < ev.budget:
        ev.eval_one(ev.fn.sample_uniform(1, rng)[0], force_record=True)


def run_optimizer(
    opt_name: str,
    fn: ProbeFunction,
    X0: np.ndarray,
    budget: int,
    seed: int,
    snap_grid: bool = True,
    gp_search: str = "long",
    trace: dict | None = None,
    y_obs0: np.ndarray | None = None,
    y_clean0: np.ndarray | None = None,
    key_suffix: str = "",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run optimizer `opt_name` on `fn` starting from `X0`. Returns (X, y_obs, y_clean, elapsed_ms).

    If `trace` is a dict, populates internal teacher state (e.g., per-proposal `ls`/`yj_lambda`/`tr_len`
    for GP/TuRBO of length `budget - len(X0)`, or `restarts` for BOBYQA) in place.
    If `y_obs0` and `y_clean0` are provided, warm-starts from the pre-evaluated history without re-evaluating `X0`.
    """
    warmup_imports()
    t0 = time.perf_counter()
    key = f"{fn.fid}|{seed}|{opt_name}|{budget}|{int(snap_grid)}|{fn.noise_mode}:{fn.noise_sigma}{key_suffix}"
    ev = _Evaluator(
        fn, X0, budget, seed, snap_grid=snap_grid, dedup=True,
        y_obs0=y_obs0, y_clean0=y_clean0,
    )
    n_start = ev.n
    try:
        if opt_name == "GP_YJ_LOGEI":
            _run_gp(ev, key, warped="yj", fit_noise=False, search=gp_search, trace=trace)
        elif opt_name == "GP_LOGEI":
            _run_gp(ev, key, warped="none", fit_noise=False, search=gp_search, trace=trace)
        elif opt_name == "GP_NOISY_LOGEI":
            _run_gp(ev, key, warped="yj", fit_noise=True, search=gp_search, trace=trace)
        elif opt_name == "TURBO":
            _run_turbo(ev, key, trace=trace)
        elif opt_name == "BOBYQA":
            _run_bobyqa(ev, key, rhoend=2e-3, trace=trace)
        elif opt_name == "BOBYQA_1E4":
            _run_bobyqa(ev, key, rhoend=1e-4, trace=trace)
        elif opt_name == "NM":
            _run_nm(ev, key)
        elif opt_name == "RS":
            _run_rs(ev, key)
        else:
            raise ValueError(f"Unknown optimizer: {opt_name!r}")
    except _BudgetDone:
        pass
    if ev.n < budget:
        rng = np.random.default_rng(seed_of("pad", key))
        while ev.n < budget:
            ev.eval_one(fn.sample_uniform(1, rng)[0], force_record=True)
    if trace is not None:
        want = max(0, budget - n_start)
        for k_seq in ("ls", "tr_len", "yj_lambda"):
            if k_seq in trace:
                seq = trace[k_seq]
                if len(seq) < want:
                    seq.extend([None] * (want - len(seq)))
                elif len(seq) > want:
                    del seq[want:]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    X = ev.X_arr[:budget]
    y_obs = np.asarray(ev.y_obs[:budget], float)
    y_clean = np.asarray(ev.y_clean[:budget], float)
    assert X.shape == (budget, fn.dim), f"{opt_name} returned {X.shape}, expected {(budget, fn.dim)}"
    return X, y_obs, y_clean, elapsed_ms


def continue_optimizer(
    opt_name: str,
    fn: ProbeFunction,
    X_prefix: np.ndarray,
    y_obs_prefix: np.ndarray,
    y_clean_prefix: np.ndarray,
    budget: int,
    seed: int,
    snap_grid: bool = True,
    gp_search: str = "long",
    trace: dict | None = None,
    switch_tag: str = "switch",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Warm-start `opt_name` from an existing evaluated trajectory prefix up to `budget`."""
    return run_optimizer(
        opt_name, fn, X_prefix, budget, seed,
        snap_grid=snap_grid, gp_search=gp_search, trace=trace,
        y_obs0=y_obs_prefix, y_clean0=y_clean_prefix,
        key_suffix=f"|{switch_tag}:{len(X_prefix)}",
    )
