"""Unified benchmark landscapes for Barnard dataset-expansion probes.

Covers:
  1. Official 24 BBOB functions via `ioh` (arbitrary dim >= 2, mapped [0,1]^d -> [-5,5]^d).
  2. Existing custom 2D/dD parametric families (`gp`, `gp_rff`, `rosen`, `sector`, `powers`, `ellipsoid`, `fourier`).
  3. Non-stationary, warped, decomposable & multimodal BBO families (`gp_exp`, `gp_nonstat`, `gp_additive`,
     `rastrigin_rot`, `ackley_rot`, `schaffer_f7_rot`, `gallagher_param`, `linear_slope`).
  4. HPO-like synthetic continuous families (`tree_surrogate`, `active_subspace`, `corner_logscale`).
  5. Mixed-variable [UNI, INT, CAT] HPO-like parametric families (`mixed_hpo_*`).
  6. Optional real HPO reference tasks via Syne-Tune blackbox_repository (BBOmix / FC-Net / LC-Bench / NAS-201).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from datagen.functions import Function as Base2DFunction, KINDS, NU, seed_of
from probe import EPS

BBOB_NAMES = {
    1: "sphere", 2: "ellipsoid_sep", 3: "rastrigin_sep", 4: "buche_rastrigin", 5: "linear_slope",
    6: "attractive_sector", 7: "step_ellipsoid", 8: "rosenbrock", 9: "rosenbrock_rot",
    10: "ellipsoid_rot", 11: "discus", 12: "bent_cigar", 13: "sharp_ridge", 14: "diff_powers",
    15: "rastrigin_rot", 16: "weierstrass", 17: "schaffer_f7", 18: "schaffer_f7_ill",
    19: "griewank_rosen", 20: "schwefel", 21: "gallagher_101", 22: "gallagher_21",
    23: "katsuura", 24: "lunacek",
}
BBOB_FAMILIES = [f"bbob_f{i:02d}" for i in range(1, 25)]

SYNTH_CONTINUOUS_FAMILIES = [
    "gp", "gp_circ_med", "gp_rff", "gp_rff_512", "rosen", "sector", "powers", "ellipsoid", "fourier",
    "gp_exp", "gp_nonstat", "gp_additive", "gp_input_warp", "gp_output_warp",
    "mlp_prior", "symbolic_comp", "valley_gen", "multibasin_gen", "periodic_gen", "step_quantized",
    "curved_tube_gen", "aniso_smooth_basin_gen", "polyhedral_ridge_gen", "asym_cusp_funnel_gen",
    "rastrigin_rot", "ackley_rot", "schaffer_f7_rot", "gallagher_param", "linear_slope",
    "tree_surrogate", "active_subspace", "corner_logscale",
]

# BBOB-disjoint procedural generator candidates (no BBOB formula clones)
PROCEDURAL_V2_FAMILIES = [
    "gp_rff",
    "gp_rff_512",
    "gp_input_warp",
    "gp_output_warp",
    "gp_nonstat",
    "gp_additive",
    "active_subspace",
    "mlp_prior",
    "symbolic_comp",
    "valley_gen",
    "curved_tube_gen",
    "aniso_smooth_basin_gen",
    "polyhedral_ridge_gen",
    "asym_cusp_funnel_gen",
    "multibasin_gen",
    "periodic_gen",
    "tree_surrogate",
    "step_quantized",
    "corner_logscale",
]

# Probe P7 (targeted validation of 4 new BOBYQA/NM generators + high-d GP lengthscale fix + rebalanced Stage-1 pool)
PROBE_P7_GEN_FAMILIES = [
    "curved_tube_gen", "aniso_smooth_basin_gen", "polyhedral_ridge_gen", "asym_cusp_funnel_gen",
    "valley_gen", "corner_logscale",
    "gp_rff", "gp_output_warp", "mlp_prior", "multibasin_gen", "periodic_gen", "symbolic_comp",
]
PROBE_P7_BAL_FAMILIES = [
    # 8 GP / TuRBO-leaning procedural families (gp_input_warp dropped per P3)
    "gp_rff", "gp_output_warp", "gp_nonstat", "gp_additive",
    "mlp_prior", "multibasin_gen", "periodic_gen", "symbolic_comp",
    # 6 Local-search-leaning (BOBYQA / NM) procedural families
    "curved_tube_gen", "aniso_smooth_basin_gen",
    "polyhedral_ridge_gen", "asym_cusp_funnel_gen",
    "valley_gen", "corner_logscale",
]

PROBE_P1_FAMILIES = BBOB_FAMILIES + ["gp", "rosen", "sector", "powers", "ellipsoid", "fourier"]
# P2 uses gp_circ_med (exact 2D circulant GP with median normalization) for a like-for-like check against gp_rff / gp_rff_512
PROBE_P2_FAMILIES = ["gp_circ_med"] + PROCEDURAL_V2_FAMILIES
PROBE_P3_FAMILIES = [
    "gp_rff", "gp_input_warp", "gp_output_warp", "mlp_prior",
    "valley_gen", "multibasin_gen", "periodic_gen", "tree_surrogate",
    "bbob_f06", "bbob_f10", "bbob_f12", "bbob_f22",
]
PROBE_P4_FAMILIES = [
    "gp_rff", "gp_output_warp", "mlp_prior", "valley_gen",
    "multibasin_gen", "tree_surrogate", "bbob_f10", "bbob_f12",
]
PROBE_P5_FAMILIES = [
    "gp_rff", "gp_input_warp", "gp_output_warp", "gp_nonstat",
    "mlp_prior", "symbolic_comp", "valley_gen", "multibasin_gen",
    "periodic_gen", "tree_surrogate",
]
PROBE_P6_FAMILIES = [
    "gp_rff", "gp_output_warp", "mlp_prior", "valley_gen",
    "multibasin_gen", "tree_surrogate", "bbob_f10", "bbob_f15",
]

MIXED_FAMILIES = [
    "mixed_hpo_smooth",
    "mixed_hpo_tree",
    "mixed_hpo_sparse",
    "mixed_hpo_noisy",
    "mixed_hpo_highcat",
    "mixed_hpo_ridge",
]

PROBE_A_FAMILIES = BBOB_FAMILIES + [
    "gp", "rosen", "sector", "powers", "ellipsoid", "fourier",
    "gp_exp", "gp_nonstat", "gp_additive",
    "rastrigin_rot", "ackley_rot", "schaffer_f7_rot", "gallagher_param",
    "tree_surrogate", "active_subspace", "corner_logscale",
]

PROBE_B_FAMILIES = [
    "gp_rff", "rosen", "sector", "powers", "ellipsoid", "fourier",
    "gp_nonstat", "rastrigin_rot", "gallagher_param",
    "tree_surrogate", "active_subspace", "bbob_f12",
]

PROBE_C_FAMILIES = [
    "gp_rff", "rosen", "ellipsoid", "powers",
    "rastrigin_rot", "gallagher_param", "tree_surrogate", "bbob_f12",
]


def _haar_rotation(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-uniform orthogonal matrix R in SO(dim)."""
    if dim == 2:
        th = float(rng.uniform(0.0, 2.0 * np.pi))
        c, s = math.cos(th), math.sin(th)
        return np.array([[c, -s], [s, c]], dtype=float)
    A = rng.standard_normal((dim, dim))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def _sample_rff_params(kind: str, ls: np.ndarray, var: float, dim: int, rng: np.random.Generator, n_feat: int = 256):
    """Exact Bochner spectral features for RBF and Matern-{1/2, 3/2, 5/2} kernels in R^dim."""
    z = rng.standard_normal((n_feat, dim))
    if kind == "rbf":
        omega = z / ls[None, :]
    else:
        nu = NU[kind]
        # Multivariate Student-t with df = 2*nu has spectral density of Matern-nu (GPyTorch scaling sqrt(2*nu))
        g = rng.gamma(shape=nu, scale=1.0 / nu, size=(n_feat, 1))
        omega = (z / np.sqrt(np.maximum(g, 1e-12))) / ls[None, :]
    phase = rng.uniform(0.0, 2.0 * np.pi, size=n_feat)
    weights = rng.standard_normal(n_feat) * math.sqrt(2.0 * var / n_feat)
    return omega, phase, weights


def _eval_rff(X: np.ndarray, omega: np.ndarray, phase: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.cos(X @ omega.T + phase[None, :]) @ weights


def _estimate_bounds_continuous(fn_eval, dim: int, seed: int, extra_starts: Optional[np.ndarray] = None):
    """Estimate (lo, hi, iqr) on [0,1]^dim: dense scrambled Sobol -> batched shrinking local search -> L-BFGS-B polish.

    lo must be tight: an optimizer that beats it is clipped to the 1e-8 regret floor, which favours the strongest ones.
    The gradient-free stage matters because rough kernels (Matern-1/2) defeat finite-difference L-BFGS-B.
    extra_starts: known candidate basins (k x dim), e.g. a narrow funnel centre that Sobol points can miss.
    """
    rng = np.random.default_rng(seed)
    m, n_starts, n_rounds = (15, 128, 25) if dim <= 3 else (16, 256, 30)
    n_batch, n_polish = 32, 10

    def ev(P):  # chunked: 2^16 points x 512 features at once would need ~1 GB per worker
        return np.concatenate([np.asarray(fn_eval(P[k : k + 8192]), float) for k in range(0, len(P), 8192)])

    pts = qmc.Sobol(dim, scramble=True, seed=rng).random_base2(m)
    vals = ev(pts)
    hi = float(np.median(vals))
    q75, q25 = np.percentile(vals, [75.0, 25.0])
    iqr = float(max(q75 - q25, 1e-9))

    top = np.argsort(vals)[:n_starts]
    cur, cur_v = pts[top].copy(), vals[top].copy()
    if extra_starts is not None:
        ex = np.clip(np.atleast_2d(np.asarray(extra_starts, float)), 0.0, 1.0)
        cur, cur_v = np.vstack([ex, cur]), np.concatenate([ev(ex), cur_v])
    # Every start proposes n_batch Gaussian steps per round; its step size halves whenever none of them improves
    sigma = np.full(len(cur), 2.0 ** (-m / dim))
    rows = np.arange(len(cur))
    for _ in range(n_rounds):
        shape = (len(cur), n_batch, dim)
        step = rng.standard_normal(shape) * (rng.random(shape) < max(0.5, 1.0 / dim))
        cand = np.clip(cur[:, None, :] + sigma[:, None, None] * step, 0.0, 1.0)
        cv = ev(cand.reshape(-1, dim)).reshape(len(cur), n_batch)
        j = np.argmin(cv, axis=1)
        better = cv[rows, j] < cur_v
        cur[better] = cand[rows, j][better]
        cur_v[better] = cv[rows, j][better]
        sigma = np.where(better, sigma, 0.5 * sigma)

    lo = float(min(vals.min(), cur_v.min()))
    for idx in np.argsort(cur_v)[:n_polish]:
        try:
            res = minimize(
                lambda x: float(fn_eval(np.asarray(x, float)[None])[0]),
                cur[idx], method="L-BFGS-B", bounds=[(0.0, 1.0)] * dim, options={"maxiter": 60},
            )
            if np.isfinite(res.fun) and res.fun < lo:
                lo = float(res.fun)
        except Exception:
            pass
    if hi <= lo + 1e-12:
        hi = float(max(vals.max(), lo + 1.0))
    return lo, hi, iqr


def _polish_tree_surrogate(trees, dim: int, pts: np.ndarray, vals: np.ndarray, n_starts: int = 32, n_passes: int = 3) -> float:
    """Coordinate-wise exact discrete interval search over all tree split midpoints to find tight global minimum lo."""
    # Collect unique split thresholds per coordinate across all trees
    coord_mids = []
    for j in range(dim):
        ts = [0.0, 1.0]
        for dims_t, thresh_t, _, _ in trees:
            m = dims_t == j
            if np.any(m):
                ts.extend(thresh_t[m].tolist())
        u = np.unique(np.asarray(ts, float))
        mids = 0.5 * (u[:-1] + u[1:])
        coord_mids.append(mids if len(mids) > 0 else np.array([0.5]))

    best_idx = np.argsort(vals)[: min(n_starts, len(vals))]
    cur = pts[best_idx].copy()
    cur_v = vals[best_idx].copy()
    for _ in range(n_passes):
        improved = False
        for j in range(dim):
            mids = coord_mids[j]
            m_len = len(mids)
            # Evaluate all midpoints along coord j for all starts in one vectorized batch
            cand = np.repeat(cur, m_len, axis=0)
            cand[:, j] = np.tile(mids, len(cur))
            cv = _eval_random_trees(cand, trees).reshape(len(cur), m_len)
            best_m = np.argmin(cv, axis=1)
            best_mv = cv[np.arange(len(cur)), best_m]
            better = best_mv < cur_v - 1e-12
            if np.any(better):
                cur[better, j] = mids[best_m[better]]
                cur_v[better] = best_mv[better]
                improved = True
        if not improved:
            break
    return float(min(vals.min(), cur_v.min()))


ELA_FEATURE_NAMES = [
    "med_yn", "iqr_yn", "q10_yn", "q90_yn",
    "skew_proxy", "kurt_proxy", "tail_ratio", "log_span_ratio",
    "tie_frac", "nn_slope_med", "nn_slope_p90", "nn_slope_iqr",
    "fdc_spearman", "lin_r2", "quad_r2", "local_min_frac",
    "bnd_dist_best", "center_dist_best", "imp_ratio_half", "x_spread",
]


def extract_ela_features(X: np.ndarray, y: np.ndarray, t: Optional[int] = None) -> list[float]:
    """20 scale-invariant Exploratory Landscape Analysis (ELA) meta-features from the first t evaluations.

    Used both for ground-truth BBOB vs procedural generator feature-space coverage (P2) and for
    the static/dynamic tabular meta-selector baseline (P5, Reviewer #2).
    """
    from scipy.stats import spearmanr

    n_all = len(y)
    t_eff = n_all if t is None else min(int(t), n_all)
    if t_eff < 4:
        return [0.0] * len(ELA_FEATURE_NAMES)
    Xt = np.asarray(X[:t_eff], float)
    yt = np.asarray(y[:t_eff], float)
    d = Xt.shape[1]

    y_min, y_max = float(yt.min()), float(yt.max())
    y_span = max(y_max - y_min, 1e-12)
    yn = (yt - y_min) / y_span

    q05, q10, q25, med, q75, q90, q95 = [float(v) for v in np.percentile(yn, [5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0])]
    iqr = max(q75 - q25, 1e-9)
    skew_proxy = (q90 + q10 - 2.0 * med) / max(q90 - q10, 1e-9)
    kurt_proxy = (q95 - q05) / iqr
    tail_ratio = (q90 - q10) / iqr
    # Log-domain dynamic range ratio: distinguishes heavy-tailed polynomials from bounded Gaussian fields
    ly = np.log10(np.maximum(yn, 1e-6))
    lq05, lq10, lq50, lq90 = [float(v) for v in np.percentile(ly, [5.0, 10.0, 50.0, 90.0])]
    log_span_ratio = (lq90 - lq10) / max(abs(lq50 - lq05), 0.1)

    ysort = np.sort(yn)
    tie_frac = float(np.mean(np.diff(ysort) < 1e-4))

    diff_x = Xt[:, None, :] - Xt[None, :, :]
    dist = np.linalg.norm(diff_x, axis=-1)
    np.fill_diagonal(dist, np.inf)
    nn_idx = np.argmin(dist, axis=1)
    nn_dist = np.maximum(dist[np.arange(t_eff), nn_idx], 1e-6)
    nn_slope = np.abs(yn - yn[nn_idx]) / nn_dist
    slope_med = float(np.log1p(np.median(nn_slope)))
    slope_p90 = float(np.log1p(np.percentile(nn_slope, 90.0)))
    slope_iqr = float(np.log1p(np.percentile(nn_slope, 75.0) - np.percentile(nn_slope, 25.0)))

    # Fitness-Distance Correlation (Spearman between y and distance to incumbent)
    best_i = int(np.argmin(yt))
    x_best = Xt[best_i]
    d_best = np.linalg.norm(Xt - x_best[None, :], axis=1)
    if float(np.std(d_best)) > 1e-12 and float(np.std(yn)) > 1e-12:
        rho = spearmanr(d_best, yn).statistic
        fdc = float(rho) if np.isfinite(rho) else 0.0
    else:
        fdc = 0.0

    # Linear & diagonal-quadratic OLS R^2 on normalized y (ridge-stabilized for small t)
    ss_tot = float(np.sum((yn - yn.mean()) ** 2))
    lin_r2, quad_r2 = 0.0, 0.0
    if ss_tot > 1e-12:
        X_lin = np.column_stack([np.ones(t_eff), Xt])
        reg_l = 1e-4 * np.eye(X_lin.shape[1]); reg_l[0, 0] = 0.0
        try:
            b_l = np.linalg.solve(X_lin.T @ X_lin + reg_l, X_lin.T @ yn)
            lin_r2 = float(np.clip(1.0 - np.sum((yn - X_lin @ b_l) ** 2) / ss_tot, 0.0, 1.0))
        except Exception:
            lin_r2 = 0.0
        if t_eff >= 2 * d + 2:
            X_quad = np.column_stack([np.ones(t_eff), Xt, Xt ** 2])
            reg_q = 1e-4 * np.eye(X_quad.shape[1]); reg_q[0, 0] = 0.0
            try:
                b_q = np.linalg.solve(X_quad.T @ X_quad + reg_q, X_quad.T @ yn)
                quad_r2 = float(np.clip(1.0 - np.sum((yn - X_quad @ b_q) ** 2) / ss_tot, 0.0, 1.0))
            except Exception:
                quad_r2 = lin_r2
        else:
            quad_r2 = lin_r2

    # Local minima fraction: strictly lower than ALL k_nb nearest neighbors (fixes pairwise broadcast bug)
    k_nb = min(max(3, d + 1), t_eff - 1)
    nb_idx = np.argpartition(dist, k_nb - 1, axis=1)[:, :k_nb]
    local_min_frac = float(np.mean(np.all(yn[:, None] < yn[nb_idx] - 1e-6, axis=1)))

    bnd_dist = float(np.min(np.minimum(x_best, 1.0 - x_best)))
    center_dist = float(np.linalg.norm(x_best - 0.5) / math.sqrt(d))
    half = max(1, t_eff // 2)
    imp_ratio = float(min(yn[:half]) - min(yn))
    x_spread = float(np.mean(np.std(Xt, axis=0)))

    raw_feats = [
        med, iqr, q10, q90,
        skew_proxy, min(kurt_proxy, 30.0), min(tail_ratio, 20.0), min(log_span_ratio, 30.0),
        tie_frac, min(slope_med, 20.0), min(slope_p90, 20.0), min(slope_iqr, 20.0),
        fdc, lin_r2, quad_r2, local_min_frac,
        bnd_dist, center_dist, imp_ratio, x_spread,
    ]
    return [round(float(v) if np.isfinite(v) else 0.0, 5) for v in raw_feats]


def _build_random_trees(dim: int, rng: np.random.Generator, n_trees: int = 12, depth: int = 4):
    """Build lightweight axis-aligned binary decision trees for piecewise-constant HPO-like landscapes."""
    trees = []
    n_internal = (1 << depth) - 1
    n_leaves = 1 << depth
    for _ in range(n_trees):
        dims = rng.integers(0, dim, size=n_internal)
        thresh = rng.uniform(0.1, 0.9, size=n_internal)
        leaves = rng.standard_normal(n_leaves)
        trees.append((dims, thresh, leaves, depth))
    return trees


def _eval_random_trees(X: np.ndarray, trees) -> np.ndarray:
    n = len(X)
    out = np.zeros(n, dtype=float)
    row_idx = np.arange(n)
    for dims, thresh, leaves, depth in trees:
        node = np.zeros(n, dtype=int)
        for _ in range(depth):
            go_right = X[row_idx, dims[node]] >= thresh[node]
            node = 2 * node + 1 + go_right.astype(int)
        leaf_idx = node - ((1 << depth) - 1)
        out += leaves[leaf_idx]
    return out / math.sqrt(len(trees))


@dataclass(frozen=True)
class VarSpec:
    """Single variable specification for continuous or mixed search spaces."""
    name: str
    vtype: str  # "UNI" | "LOG_UNI" | "INT" | "CAT"
    lower: float = 0.0
    upper: float = 1.0
    n_categories: int = 0


class ProbeFunction:
    """Unified objective wrapper for continuous [0,1]^d and mixed [UNI, INT, CAT] probe functions."""

    def __init__(
        self,
        family: str,
        i: int,
        dim: int = 2,
        noise_mode: str = "none",
        noise_sigma: float = 0.0,
    ):
        self.family = family
        self.i = int(i)
        self.dim = int(dim)
        self.noise_mode = noise_mode
        self.noise_sigma = float(noise_sigma)
        self.is_mixed = family.startswith("mixed_hpo_")
        self.suite = self._infer_suite(family)
        self.fid = f"{family}-d{self.dim}-{self.i}"
        self.spec: dict[str, Any] = {}
        self.var_specs: list[VarSpec] = []
        self._base2d: Optional[Base2DFunction] = None
        self._ioh_prob = None
        self._ioh_opt_y = 0.0

        if self.is_mixed:
            self._init_mixed()
        elif family.startswith("bbob_f"):
            self._init_bbob()
        else:
            self._init_continuous()

        if not self.var_specs:
            self.var_specs = [VarSpec(f"x{j}", "UNI", 0.0, 1.0) for j in range(self.dim)]

    @staticmethod
    def _infer_suite(family: str) -> str:
        if family.startswith("bbob_f"):
            return "bbob"
        if family.startswith("mixed_hpo_"):
            return "mixed_hpo"
        if family in ("tree_surrogate", "active_subspace", "corner_logscale", "step_quantized"):
            return "hpo_like_cont"
        if family in ("gp", "rosen", "sector", "powers", "ellipsoid", "fourier"):
            return "v4_core"
        if family in (
            "mlp_prior", "symbolic_comp", "gp_input_warp", "gp_output_warp",
            "valley_gen", "multibasin_gen", "periodic_gen",
            "curved_tube_gen", "aniso_smooth_basin_gen", "polyhedral_ridge_gen", "asym_cusp_funnel_gen",
        ):
            return "proc_v2"
        return "bbo_synth"

    @property
    def group(self) -> str:
        if self.family.startswith("bbob_f"):
            f_id = int(self.family.split("bbob_f")[1])
            if f_id <= 5:
                return "separable"
            if f_id <= 9:
                return "low_mod_cond"
            if f_id <= 14:
                return "high_cond_uni"
            if f_id <= 19:
                return "multi_global"
            return "multi_weak"
        return str(self.spec.get("group", self.family))

    def _init_bbob(self):
        import ioh  # noqa: F401
        f_id = int(self.family.split("bbob_f")[1])
        inst = int(self.i) + 1  # No artificial 500-instance wrap; ioh supports distinct arbitrary instance IDs
        self._ioh_prob = ioh.get_problem(f_id, inst, self.dim, ioh.ProblemClass.BBOB)
        self._ioh_opt_y = float(self._ioh_prob.optimum.y)
        opt_x = (np.asarray(self._ioh_prob.optimum.x, float) + 5.0) / 10.0
        self.spec = {
            "f_id": f_id, "bbob_name": BBOB_NAMES[f_id], "inst": inst,
            "opt_center_dist": float(np.linalg.norm(opt_x - 0.5)),
        }
        self.lo = 0.0
        rng = np.random.default_rng(seed_of(f"{self.family}-d{self.dim}-med", self.i))
        vals = self.eval_clean(rng.uniform(size=(4096, self.dim)))
        self.hi = float(max(np.median(vals), 1e-9))
        q75, q25 = np.percentile(vals, [75.0, 25.0])
        self.iqr = float(max(q75 - q25, 1e-9))

    def _init_continuous(self):
        fam, i, d = self.family, self.i, self.dim
        # Exact 2D continuity for v4 families (+ gp_circ_med for like-for-like P2 RFF comparison using median hi)
        if d == 2 and fam in ("gp", "gp_circ_med", "rosen", "sector", "powers", "ellipsoid", "fourier"):
            base_fam = "gp" if fam == "gp_circ_med" else fam
            self._base2d = Base2DFunction(base_fam, i)
            self.spec = dict(self._base2d.spec)
            self.spec["group"] = self._base2d.group
            rng = np.random.default_rng(seed_of(f"{fam}-d2-iqr", i))
            vals = self._base2d(rng.uniform(size=(4096, 2)))
            self.lo = self._base2d.lo
            if fam == "gp_circ_med":
                self.hi = float(max(np.median(vals), self.lo + 1e-9))
            else:
                self.hi = self._base2d.hi
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            self.iqr = float(max(q75 - q25, 1e-9))
            return

        rng = np.random.default_rng(seed_of(f"probe-{fam}-d{d}", i))
        if fam in ("gp", "gp_circ_med", "gp_rff", "gp_rff_512", "gp_exp", "gp_nonstat", "gp_input_warp", "gp_output_warp"):
            kind = KINDS[i % 4]
            scale_d = math.sqrt(d / 2.0)
            # Match 2D Base2DFunction LS_RANGE=(0.05, 0.50) identically at d=2;
            # raise the lengthscale floor for d >= 4 (P3 fix: prevents near-white-noise high-D GP landscapes)
            if d <= 2:
                ls = np.exp(rng.uniform(math.log(0.05), math.log(0.50), size=d))
            else:
                ls = np.exp(rng.uniform(math.log(0.10 * math.sqrt(d)), math.log(0.45 * math.sqrt(d)), size=d))
            var = float(np.exp(rng.uniform(math.log(0.25), math.log(4.0))))
            n_feat = 512 if fam in ("gp_rff_512", "gp_input_warp", "gp_output_warp") else 256
            omega, phase, weights = _sample_rff_params(kind, ls, var, d, rng, n_feat=n_feat)
            self._rff = (omega, phase, weights)
            self._rff_std = math.sqrt(var)
            self.spec = {"kind": kind, "group": kind, "ls": ls.tolist(), "var": var, "n_feat": n_feat}
            if fam == "gp_nonstat":
                c = rng.uniform(0.10, 0.90, size=d)
                rad = float(rng.uniform(0.07, 0.16) * scale_d)
                depth = float(rng.uniform(2.5, 4.5) * math.sqrt(var))
                self._funnel = (c, rad, depth)
                self.spec["funnel_rad"] = rad
            elif fam == "gp_input_warp":
                # Kumaraswamy per-coordinate monotone warp + Haar rotation -> non-stationary ridges & corner shifts
                a_k = np.exp(rng.uniform(math.log(0.35), math.log(2.8), size=d))
                b_k = np.exp(rng.uniform(math.log(0.35), math.log(2.8), size=d))
                R_w = _haar_rotation(d, rng)
                self._in_warp = (a_k, b_k, R_w)
                self.spec["group"] = f"inwarp_{kind}"
            elif fam == "gp_output_warp":
                # Strictly increasing unclipped heavy-tail warp on unit-variance gn = g / sqrt(var)
                mode = ["exp", "sinh", "pow"][i % 3]
                if mode == "exp":
                    alpha = float(rng.uniform(0.8, 2.2))
                elif mode == "sinh":
                    alpha = float(rng.uniform(0.8, 1.8))
                else:
                    alpha = float(rng.uniform(1.5, 3.5))
                self._out_warp = (mode, alpha)
                self.spec["group"] = f"outwarp_{mode}"
                self.spec["alpha"] = alpha
            self.lo, self.hi, self.iqr = _estimate_bounds_continuous(
                self.eval_clean, d, seed_of(f"{fam}-d{d}-bnd", i),
                extra_starts=self._funnel[0] if fam == "gp_nonstat" else None,
            )
            return

        if fam == "mlp_prior":
            # Random 2-3 hidden-layer neural-network prior (PFN / BBO-Pile inspired, zero BBOB formula overlap)
            act = ["tanh", "sin", "gelu", "relu", "abs_smooth"][i % 5]
            n_layers = int(rng.integers(2, 4))
            h_dim = int(rng.choice([24, 48]))
            R_in = _haar_rotation(d, rng)
            cond = float(np.exp(rng.uniform(0.0, math.log(200.0))))
            scales = np.exp(np.linspace(0.0, math.log(cond), d))
            scales = scales / np.exp(np.mean(np.log(scales)))
            freq_scale = float(rng.uniform(1.2, 3.5)) / math.sqrt(d / 2.0)
            layers = []
            in_d = d
            for _ in range(n_layers):
                W = rng.standard_normal((in_d, h_dim)) * math.sqrt(2.0 / in_d)
                b = rng.uniform(-1.0, 1.0, size=h_dim)
                layers.append((W, b))
                in_d = h_dim
            W_out = rng.standard_normal(h_dim) / math.sqrt(h_dim)
            # Optional smooth bowl + optional power warp to diversify tail geometry
            bowl_c = rng.uniform(0.05, 0.95, size=d)
            bowl_w = float(rng.choice([0.0, 0.0, 0.5, 1.5]))
            out_pow = float(rng.choice([1.0, 1.0, 2.0, 3.0]))
            self._mlp = (act, R_in, scales * freq_scale, layers, W_out, bowl_c, bowl_w, out_pow)
            self.spec = {"group": f"mlp_{act}", "act": act, "cond": cond, "bowl_w": bowl_w, "out_pow": out_pow}
            self.lo, self.hi, self.iqr = _estimate_bounds_continuous(
                self.eval_clean, d, seed_of(f"{fam}-d{d}-bnd", i)
            )
            return

        if fam == "symbolic_comp":
            # Compositional blend of 3 distinct smooth/multimodal/asymmetric primitives (zero BBOB cloning)
            atoms = []
            for k_idx in range(3):
                atype = ["quad", "wave", "well", "asym_ridge"][int(rng.integers(0, 4))]
                R_a = _haar_rotation(d, rng)
                c_a = rng.uniform(0.05, 0.95, size=d)
                w_a = np.exp(rng.uniform(0.0, math.log(30.0), size=d))
                w_a /= float(np.mean(w_a))
                sc_a = float(rng.uniform(1.0, 4.0))
                wt_a = float(rng.uniform(0.4, 1.5))
                atoms.append((atype, R_a, c_a, w_a, sc_a, wt_a))
            comb = ["sum", "smooth_min", "prod_mix"][i % 3]
            out_exp = float(rng.choice([1.0, 1.0, 1.8]))
            self._sym = (atoms, comb, out_exp)
            self.spec = {"group": f"sym_{comb}", "comb": comb, "out_exp": out_exp}
            self.lo, self.hi, self.iqr = _estimate_bounds_continuous(
                self.eval_clean, d, seed_of(f"{fam}-d{d}-bnd", i)
            )
            return

        if fam == "valley_gen":
            # Continuous-manifold anisotropic/curved valley (broad optima [0.05,0.95]^d + 15% boundary optima)
            # Uses smooth random-frequency harmonic warp (NOT BBOB T_osz) and always includes non-ellipsoid structure.
            R_v = _haar_rotation(d, rng)
            c_v = rng.uniform(0.05, 0.95, size=d)
            if rng.uniform() < 0.15:
                n_bnd = int(rng.integers(1, min(d, 3) + 1))
                for bj in rng.choice(d, size=n_bnd, replace=False):
                    c_v[int(bj)] = float(rng.choice([0.0, 1.0]))
            cond = float(np.exp(rng.uniform(0.0, math.log(1e5))))
            exps_c = np.linspace(0.0, math.log(cond), d)
            weights_v = np.exp(exps_c)
            curv = float(rng.uniform(0.4, 2.5)) if rng.uniform() < 0.6 else 0.0
            asym = float(np.exp(rng.uniform(math.log(2.5), math.log(25.0)))) if rng.uniform() < 0.5 else 1.0
            warp_amp = float(rng.uniform(0.15, 0.45)) if rng.uniform() < 0.45 else 0.0
            warp_freq = float(rng.uniform(3.0, 12.0))
            p_exp = float(rng.uniform(1.4, 3.0))
            # Prevent degeneration into plain rotated quadratic ellipsoid (f10-like)
            if curv == 0.0 and asym == 1.0 and warp_amp == 0.0 and abs(p_exp - 2.0) < 0.4:
                curv = float(rng.uniform(0.5, 2.0))
            self._valley = (R_v, c_v, weights_v, curv, asym, warp_amp, warp_freq, p_exp)
            cond_bin = "c_low" if cond < 30.0 else "c_mid" if cond < 1000.0 else "c_high"
            self.spec = {
                "group": f"valley_{cond_bin}", "cond": cond, "curv": curv,
                "asym": asym, "warp_amp": warp_amp, "p_exp": p_exp,
            }
            self.lo = 0.0
            vals = self.eval_clean(rng.uniform(size=(4096, d)))
            self.hi = float(max(np.median(vals), 1e-9))
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            self.iqr = float(max(q75 - q25, 1e-9))
            return

        if fam == "curved_tube_gen":
            # Smooth C^inf rotated curved ill-conditioned manifold (BOBYQA specialist; zero BBOB formula cloning).
            # Uses trig + tanh shear along z_0 with tube/slab stiffness spectrum in [3e3, 1e6]; exact lo = 0 at c.
            R_ct = _haar_rotation(d, rng)
            c_ct = rng.uniform(0.15, 0.85, size=d)
            if rng.uniform() < 0.10:
                c_ct[int(rng.integers(0, d))] = float(rng.choice([0.05, 0.95]))
            cond = float(np.exp(rng.uniform(math.log(3e3), math.log(1e6))))
            if i % 2 == 0:
                # Tube mode: 1 soft longitudinal direction, d-1 stiff transverse walls
                lam = np.empty(d, dtype=float)
                lam[0] = 1.0
                lam[1:] = cond * np.exp(rng.uniform(-1.0, 0.0, size=d - 1))
                mode = "tube"
            else:
                # Graded curved basin: log-spaced spectrum up to cond
                lam = np.exp(np.linspace(0.0, math.log(cond), d))
                mode = "graded"
            a_s = rng.uniform(-0.40, 0.40, size=max(d - 1, 1))
            w_s = rng.uniform(2.5, 6.5, size=max(d - 1, 1))
            b_s = rng.uniform(-0.30, 0.30, size=max(d - 1, 1))
            g_s = rng.uniform(1.5, 4.5, size=max(d - 1, 1))
            self._curved_tube = (R_ct, c_ct, lam, a_s, w_s, b_s, g_s)
            self.spec = {"group": f"ctube_{mode}", "cond": cond, "mode": mode}
            self.lo = 0.0
            vals = self.eval_clean(rng.uniform(size=(4096, d)))
            self.hi = float(max(np.median(vals), 1e-9))
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            self.iqr = float(max(q75 - q25, 1e-9))
            return

        if fam == "aniso_smooth_basin_gen":
            # Smoothly radius-twisted spiral anisotropic basin (BOBYQA specialist; zero BBOB formula cloning).
            # Applies a smooth radius-dependent Givens twist G(theta(r)) on coordinate pairs after Haar rotation R,
            # preserving an exact C^inf rotated high-conditioning Hessian (cond in [1e4, 1e6]) around c while
            # smoothly rotating principal axes by up to ~120 deg away from c (defeating axis-aligned ARD GP & TuRBO).
            R_ab = _haar_rotation(d, rng)
            c_ab = rng.uniform(0.15, 0.85, size=d)
            cond = float(np.exp(rng.uniform(math.log(1e4), math.log(1e6))))
            if i % 2 == 0:
                # Stiff-slab / discus-like spectrum (1 or 2 ultra-stiff rotated modes)
                lam = np.ones(d, dtype=float)
                n_stiff = 1 if d <= 2 else int(rng.integers(1, max(2, d // 2 + 1)))
                lam[:n_stiff] = cond * np.exp(rng.uniform(-0.7, 0.0, size=n_stiff))
                mode = "twist_slab"
            else:
                lam = np.exp(np.linspace(0.0, math.log(cond), d))
                mode = "twist_graded"
            n_pairs = d // 2
            twist_amp = rng.uniform(0.9, 2.2, size=n_pairs) * rng.choice([-1.0, 1.0], size=n_pairs)
            twist_rate = rng.uniform(1.8, 4.5, size=n_pairs)
            self._aniso_basin = (R_ab, c_ab, lam, twist_amp, twist_rate)
            self.spec = {"group": f"abasin_{mode}", "cond": cond, "mode": mode}
            self.lo = 0.0
            vals = self.eval_clean(rng.uniform(size=(4096, d)))
            self.hi = float(max(np.median(vals), 1e-9))
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            self.iqr = float(max(q75 - q25, 1e-9))
            return

        if fam == "polyhedral_ridge_gen":
            # Non-smooth C^0 piecewise-max polyhedral / tropical funnel with sharp facet creases (NM specialist).
            R_pr = _haar_rotation(d, rng)
            c_pr = rng.uniform(0.10, 0.90, size=d)
            if rng.uniform() < 0.15:
                c_pr[int(rng.integers(0, d))] = float(rng.choice([0.02, 0.98]))
            cond = float(np.exp(rng.uniform(math.log(1e2), math.log(1e4))))
            w_pr = np.exp(np.linspace(0.0, math.log(cond), d))
            # +-e_j (2d) guarantees unique global minimum at c; add d+2 tilted random normals for sharp creases
            n_extra = d + 2
            V_rand = rng.standard_normal((n_extra, d))
            V_rand /= np.maximum(np.linalg.norm(V_rand, axis=1, keepdims=True), 1e-9)
            V = np.vstack([np.eye(d), -np.eye(d), V_rand])
            slopes = np.exp(rng.uniform(0.0, math.log(80.0), size=len(V)))
            alphas = rng.uniform(0.55, 0.95, size=len(V))
            eta = float(rng.uniform(0.05, 0.20))
            p_lp = float(rng.uniform(0.50, 0.85))
            self._poly_ridge = (R_pr, c_pr, w_pr, V, slopes, alphas, eta, p_lp)
            self.spec = {"group": "poly_ridge", "cond": cond, "p_lp": p_lp}
            self.lo = 0.0
            vals = self.eval_clean(rng.uniform(size=(4096, d)))
            self.hi = float(max(np.median(vals), 1e-9))
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            self.iqr = float(max(q75 - q25, 1e-9))
            return

        if fam == "asym_cusp_funnel_gen":
            # Rotated non-smooth V-fold channel + extreme per-axis orthant cliffs + sub-quadratic cusp norm (NM specialist).
            R_ac = _haar_rotation(d, rng)
            c_ac = rng.uniform(0.08, 0.92, size=d)
            if rng.uniform() < 0.20:
                n_bnd = int(rng.integers(1, min(d, 2) + 1))
                for bj in rng.choice(d, size=n_bnd, replace=False):
                    c_ac[int(bj)] = float(rng.choice([0.0, 1.0]))
            cond = float(np.exp(rng.uniform(math.log(20.0), math.log(5e3))))
            w_ac = np.exp(np.linspace(0.0, math.log(cond), d))
            # Non-smooth V-fold coupling along |z_0| with guaranteed non-trivial fold magnitude
            beta_f = rng.uniform(0.50, 1.5, size=max(d - 1, 1)) * rng.choice([-1.0, 1.0], size=max(d - 1, 1))
            cliffs = np.exp(rng.uniform(math.log(25.0), math.log(250.0), size=d))
            cliff_signs = rng.choice([-1.0, 1.0], size=d)
            p_vec = rng.uniform(0.65, 1.15, size=d)
            q_out = float(rng.uniform(0.50, 0.75))
            self._asym_cusp = (R_ac, c_ac, w_ac, beta_f, cliffs, cliff_signs, p_vec, q_out)
            self.spec = {"group": "asym_cusp", "cond": cond, "q_out": q_out}
            self.lo = 0.0
            vals = self.eval_clean(rng.uniform(size=(4096, d)))
            self.hi = float(max(np.median(vals), 1e-9))
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            self.iqr = float(max(q75 - q25, 1e-9))
            return

        if fam == "multibasin_gen":
            # Generalized multi-basin landscape with controllable global funnel strength gamma in [0, 1]
            n_basins = int(rng.integers(4, 36))
            centers = rng.uniform(0.05, 0.95, size=(n_basins, d))
            heights = np.concatenate([[0.0], rng.uniform(0.08, 0.85, size=n_basins - 1)])
            rotations = [_haar_rotation(d, rng) for _ in range(n_basins)]
            conds = np.exp(rng.uniform(0.0, math.log(100.0), size=(n_basins, d)))
            widths = rng.uniform(0.10, 0.35, size=n_basins) * math.sqrt(d / 2.0)
            gamma = float(rng.uniform(0.0, 1.2))  # 0 = weak global structure, >0 = strong global funnel
            self._multibasin = (centers, heights, rotations, conds, widths, gamma)
            self.spec = {
                "group": "mb_strong" if gamma > 0.5 else "mb_weak",
                "n_basins": n_basins, "gamma": gamma,
            }
            self.lo = 0.0
            vals = self.eval_clean(rng.uniform(size=(4096, d)))
            self.hi = float(max(np.median(vals), 1e-9))
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            self.iqr = float(max(q75 - q25, 1e-9))
            return

        if fam == "periodic_gen":
            # Rotated multi-frequency cosine + anisotropic quadratic bowl (interpolates Fourier <-> Rastrigin <-> bowl)
            R_p = _haar_rotation(d, rng)
            c_p = rng.uniform(0.05, 0.95, size=d)
            freq = rng.uniform(1.0, 4.0, size=d) / math.sqrt(d / 2.0)
            bowl_ratio = float(rng.uniform(0.1, 3.0))
            ripple_amp = float(rng.uniform(0.5, 4.0))
            cond_p = np.exp(rng.uniform(0.0, math.log(20.0), size=d))
            self._periodic = (R_p, c_p, freq, bowl_ratio, ripple_amp, cond_p)
            self.spec = {
                "group": "per_high" if ripple_amp > 2.0 else "per_low",
                "bowl_ratio": bowl_ratio, "ripple_amp": ripple_amp,
            }
            self.lo = 0.0
            vals = self.eval_clean(rng.uniform(size=(4096, d)))
            self.hi = float(max(np.median(vals), 1e-9))
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            self.iqr = float(max(q75 - q25, 1e-9))
            return

        if fam == "step_quantized":
            # Non-uniform axis-aligned quantized plateaus over a rotated anisotropic smooth bowl.
            # Center c_s sits on a randomly chosen cell midpoint so f(c_s) == 0.0 is the EXACT global minimum in any dim!
            R_s = _haar_rotation(d, rng)
            cond_s = np.exp(np.linspace(0.0, math.log(float(np.exp(rng.uniform(math.log(2.0), math.log(200.0))))), d))
            bins = []
            c_s = np.empty(d, dtype=float)
            for j in range(d):
                n_b = int(rng.integers(6, 20))
                edges = np.sort(rng.uniform(0.02, 0.98, size=n_b - 1))
                centers_b = np.concatenate([[0.0], edges, [1.0]])
                mids = 0.5 * (centers_b[:-1] + centers_b[1:])
                bins.append((edges, mids))
                c_s[j] = float(mids[int(rng.integers(0, len(mids)))])
            self._step_q = (R_s, c_s, cond_s, bins)
            self.spec = {"group": "step_quantized"}
            self.lo = 0.0
            vals = self.eval_clean(rng.uniform(size=(4096, d)))
            self.hi = float(max(np.median(vals), 1e-9))
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            self.iqr = float(max(q75 - q25, 1e-9))
            return

        if fam == "gp_additive":
            parts = []
            w = rng.dirichlet(np.ones(d)) * d
            for j in range(d):
                kind = KINDS[(i + j) % 4]
                ls = np.array([float(np.exp(rng.uniform(math.log(0.08), math.log(0.4))))])
                parts.append(_sample_rff_params(kind, ls, float(w[j] ** 2), 1, rng, n_feat=64))
            self._add_parts = parts
            self.spec = {"group": "additive", "weights": w.tolist()}
            self.lo, self.hi, self.iqr = _estimate_bounds_continuous(
                self.eval_clean, d, seed_of(f"{fam}-d{d}-bnd", i)
            )
            return

        if fam == "fourier":
            k = 8
            freq = rng.uniform(0.7, 1.8, (k, d)) * rng.choice([-1.0, 1.0], (k, d)) / math.sqrt(d / 2.0)
            phase = rng.uniform(0.0, 2.0 * np.pi, k)
            amp = rng.uniform(0.5, 1.5, k) / np.maximum(np.linalg.norm(freq, axis=1), 0.1)
            self._fourier = (freq, phase, amp)
            self.spec = {"group": "fourier"}
            self.lo, self.hi, self.iqr = _estimate_bounds_continuous(
                self.eval_clean, d, seed_of(f"{fam}-d{d}-bnd", i)
            )
            return

        if fam == "tree_surrogate":
            self._trees = _build_random_trees(d, rng, n_trees=14, depth=4)
            self.spec = {"group": "tree_surrogate"}
            bnd_rng = np.random.default_rng(seed_of(f"{fam}-d{d}-bnd", i))
            pts = qmc.Sobol(d, scramble=True, seed=bnd_rng).random_base2(14)  # 16,384 Sobol points
            vals = _eval_random_trees(pts, self._trees)
            self.lo = _polish_tree_surrogate(self._trees, d, pts, vals, n_starts=32, n_passes=3)
            self.hi = float(max(np.median(vals), self.lo + 1e-6))
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            self.iqr = float(max(q75 - q25, 1e-9))
            return

        if fam == "active_subspace":
            k = max(1, min(2, d - 1)) if d <= 4 else max(2, d // 3)
            active_idx = sorted(rng.choice(d, size=k, replace=False).tolist())
            sub_fam = ["gp_rff", "valley_gen", "multibasin_gen"][i % 3]
            if k == 1 and sub_fam == "valley_gen":
                sub_fam = "gp_rff"
            self._active_idx = np.asarray(active_idx, dtype=int)
            self._sub_fn = ProbeFunction(sub_fam, i, dim=k)
            self.lo, self.hi, self.iqr = self._sub_fn.lo, self._sub_fn.hi, self._sub_fn.iqr
            self.spec = {"group": f"active_{sub_fam}", "k": k, "active_idx": active_idx}
            return

        if fam == "gallagher_param":
            n_peaks = int(rng.integers(10, 26))
            centers = rng.uniform(0.12, 0.88, size=(n_peaks, d))
            # Peak 0 is unique global minimum with value 0; other peaks have positive floor
            heights = np.concatenate([[0.0], rng.uniform(0.15, 0.85, size=n_peaks - 1)])
            rotations = [_haar_rotation(d, rng) for _ in range(n_peaks)]
            # Anisotropic conditioning per peak
            conds = np.exp(rng.uniform(math.log(2.0), math.log(50.0), size=(n_peaks, d)))
            widths = rng.uniform(0.12, 0.35, size=n_peaks) * math.sqrt(d / 2.0)
            self._gallagher = (centers, heights, rotations, conds, widths)
            self.spec = {"group": "gallagher", "n_peaks": n_peaks}
            self.lo = 0.0
            vals = self.eval_clean(rng.uniform(size=(4096, d)))
            self.hi = float(max(np.median(vals), 1e-9))
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            self.iqr = float(max(q75 - q25, 1e-9))
            return

        # Exact-minimum BBOB-style parametric functions with f* = 0 at c
        R = _haar_rotation(d, rng)
        c = rng.uniform(0.2, 0.8, size=d)
        self._rot, self._c = R, c
        if fam == "rosen":
            self._scale = float(np.exp(rng.uniform(math.log(2.0), math.log(6.0))))
            self._b = float(rng.choice([10.0, 100.0]))
            self.spec = {"group": f"b{int(self._b)}", "scale": self._scale, "b": self._b}
        elif fam == "sector":
            self._a = float(np.exp(rng.uniform(math.log(10.0), math.log(100.0))))
            self.spec = {"group": "sector", "a": self._a}
        elif fam == "powers":
            self._p = float(rng.uniform(4.0, 8.0))
            self._scale = float(np.exp(rng.uniform(math.log(4.0), math.log(8.0))))
            self.spec = {"group": "powers", "p": self._p}
        elif fam == "ellipsoid":
            self._cond = np.array([10.0 ** (2.0 * j / max(d - 1, 1)) for j in range(d)])
            self.spec = {"group": "c100"}
        elif fam == "rastrigin_rot":
            self._scale = float(rng.uniform(2.5, 4.5))
            self.spec = {"group": "rastrigin", "scale": self._scale}
        elif fam == "ackley_rot":
            self._scale = float(rng.uniform(4.0, 8.0))
            self.spec = {"group": "ackley", "scale": self._scale}
        elif fam == "schaffer_f7_rot":
            self._scale = float(rng.uniform(5.0, 12.0))
            self.spec = {"group": "schaffer", "scale": self._scale}
        elif fam == "linear_slope":
            self._signs = rng.choice([-1.0, 1.0], size=d)
            self._weights = np.array([5.0 ** (j / max(d - 1, 1)) for j in range(d)])
            self.spec = {"group": "linear_slope"}
        elif fam == "corner_logscale":
            self._target = rng.uniform(0.02, 0.15, size=d)
            self._flip = rng.choice([0, 1], size=d)
            self._weights = np.exp(rng.uniform(0.0, math.log(20.0), size=d))
            self.spec = {"group": "corner_logscale"}
        else:
            raise ValueError(f"Unknown probe family: {fam!r}")

        self.lo = 0.0
        vals = self.eval_clean(rng.uniform(size=(4096, d)))
        self.hi = float(max(np.median(vals), 1e-9))
        q75, q25 = np.percentile(vals, [75.0, 25.0])
        self.iqr = float(max(q75 - q25, 1e-9))

    def _init_mixed(self):
        """Mixed [UNI, INT, CAT] HPO-like parametric landscapes encoded on a unified numeric vector.
        Convention: continuous vars in [0,1], int vars in [0,1] (mapped to {lower..upper}),
        cat vars in [0,1] (mapped to index {0..K-1})."""
        fam, i = self.family, self.i
        rng = np.random.default_rng(seed_of(f"probe-{fam}", i))
        if fam == "mixed_hpo_smooth":
            self.var_specs = [
                VarSpec("c0", "UNI", 0.0, 1.0), VarSpec("c1", "LOG_UNI", 0.0, 1.0),
                VarSpec("c2", "UNI", 0.0, 1.0), VarSpec("i0", "INT", 1, 16),
                VarSpec("cat0", "CAT", 0, 3, n_categories=4),
            ]
        elif fam == "mixed_hpo_tree":
            self.var_specs = [
                VarSpec("c0", "UNI", 0.0, 1.0), VarSpec("c1", "UNI", 0.0, 1.0),
                VarSpec("i0", "INT", 1, 12), VarSpec("i1", "INT", 1, 8),
                VarSpec("cat0", "CAT", 0, 3, n_categories=4), VarSpec("cat1", "CAT", 0, 2, n_categories=3),
            ]
        elif fam == "mixed_hpo_sparse":
            self.var_specs = [
                VarSpec("c0", "UNI", 0.0, 1.0), VarSpec("c1", "UNI", 0.0, 1.0),
                VarSpec("c2_dummy", "UNI", 0.0, 1.0), VarSpec("c3_dummy", "UNI", 0.0, 1.0),
                VarSpec("i0", "INT", 1, 10),
                VarSpec("cat0", "CAT", 0, 3, n_categories=4), VarSpec("cat1_dummy", "CAT", 0, 3, n_categories=4),
            ]
        elif fam == "mixed_hpo_noisy":
            self.var_specs = [
                VarSpec("c0", "UNI", 0.0, 1.0), VarSpec("c1", "LOG_UNI", 0.0, 1.0),
                VarSpec("i0", "INT", 1, 12), VarSpec("cat0", "CAT", 0, 3, n_categories=4),
            ]
            if self.noise_mode == "none":
                self.noise_mode = "hetero"
                self.noise_sigma = 0.08
        elif fam == "mixed_hpo_highcat":
            self.var_specs = [
                VarSpec("c0", "UNI", 0.0, 1.0), VarSpec("c1", "UNI", 0.0, 1.0),
                VarSpec("cat0", "CAT", 0, 3, n_categories=4), VarSpec("cat1", "CAT", 0, 3, n_categories=4),
                VarSpec("cat2", "CAT", 0, 3, n_categories=4), VarSpec("cat3", "CAT", 0, 3, n_categories=4),
            ]
        elif fam == "mixed_hpo_ridge":
            self.var_specs = [
                VarSpec("c0", "UNI", 0.0, 1.0), VarSpec("c1", "UNI", 0.0, 1.0),
                VarSpec("c2", "UNI", 0.0, 1.0), VarSpec("i0", "INT", 1, 10),
                VarSpec("cat0", "CAT", 0, 3, n_categories=4),
            ]
        else:
            raise ValueError(fam)

        self.dim = len(self.var_specs)
        self.fid = f"{fam}-d{self.dim}-{i}"
        self.spec = {"group": fam}

        # Category-conditioned sub-landscapes & discrete interaction tables
        n_cat0 = next((v.n_categories for v in self.var_specs if v.vtype == "CAT"), 1)
        self._cat_offsets = rng.uniform(0.0, 0.8, size=n_cat0)
        self._cat_offsets[int(rng.integers(0, n_cat0))] = 0.0
        n_num = sum(1 for v in self.var_specs if v.vtype != "CAT")
        self._mixed_subs = []
        for c_idx in range(n_cat0):
            if fam == "mixed_hpo_tree":
                self._mixed_subs.append(("tree", _build_random_trees(n_num, rng, n_trees=12, depth=4)))
            elif fam == "mixed_hpo_ridge":
                R = _haar_rotation(n_num, rng)
                center = rng.uniform(0.2, 0.8, size=n_num)
                self._mixed_subs.append(("rosen", (R, center, float(rng.uniform(2.0, 5.0)))))
            else:
                kind = KINDS[(i + c_idx) % 4]
                ls = np.exp(rng.uniform(math.log(0.12), math.log(0.5), size=n_num))
                self._mixed_subs.append(("rff", _sample_rff_params(kind, ls, 1.0, n_num, rng, n_feat=128)))
        # Pairwise categorical table for multi-cat spaces
        cat_specs = [v for v in self.var_specs if v.vtype == "CAT"]
        self._cat_pair_weights = [
            rng.uniform(0.0, 0.5, size=(cat_specs[j].n_categories, cat_specs[j + 1].n_categories))
            for j in range(len(cat_specs) - 1)
        ]

        # Estimate lo/hi/iqr via dense random sampling over the mixed domain
        samp = self.sample_uniform(8192, rng)
        vals = self.eval_clean(samp)
        self.lo = float(vals.min())
        self.hi = float(max(np.median(vals), self.lo + 1e-6))
        q75, q25 = np.percentile(vals, [75.0, 25.0])
        self.iqr = float(max(q75 - q25, 1e-9))

    def decode_mixed(self, X: np.ndarray):
        """Discretize INT and CAT columns in [0,1] into exact integer/category coordinates."""
        X = np.clip(np.atleast_2d(np.asarray(X, float)), 0.0, 1.0)
        num_cols, cat_cols = [], []
        for j, vs in enumerate(self.var_specs):
            col = X[:, j]
            if vs.vtype == "CAT":
                idx = np.minimum((col * vs.n_categories).astype(int), vs.n_categories - 1)
                cat_cols.append(idx)
            elif vs.vtype == "INT":
                n_vals = int(vs.upper - vs.lower) + 1
                idx = np.minimum((col * n_vals).astype(int), n_vals - 1)
                num_cols.append(idx / max(n_vals - 1, 1))
            elif vs.vtype == "LOG_UNI":
                # Log-spaced distortion inside [0,1]
                num_cols.append((10.0 ** (3.0 * col) - 1.0) / (10.0 ** 3 - 1.0))
            else:
                num_cols.append(col)
        return np.column_stack(num_cols) if num_cols else np.zeros((len(X), 0)), cat_cols

    def sample_uniform(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Uniformly sample n points in canonical [0,1]^dim representation."""
        X = rng.uniform(0.0, 1.0, size=(n, self.dim))
        if self.is_mixed:
            for j, vs in enumerate(self.var_specs):
                if vs.vtype == "CAT":
                    idx = rng.integers(0, vs.n_categories, size=n)
                    X[:, j] = (idx + 0.5) / vs.n_categories
                elif vs.vtype == "INT":
                    n_vals = int(vs.upper - vs.lower) + 1
                    idx = rng.integers(0, n_vals, size=n)
                    X[:, j] = (idx + 0.5) / n_vals
        return X

    def eval_clean(self, X: np.ndarray) -> np.ndarray:
        """Noiseless objective evaluation for X (n x dim) in [0, 1]^dim."""
        X = np.clip(np.atleast_2d(np.asarray(X, float)), 0.0, 1.0)
        if self._base2d is not None:
            return np.asarray(self._base2d(X), float)
        if self._ioh_prob is not None:
            Xs = X * 10.0 - 5.0
            return np.maximum(np.array([float(self._ioh_prob(x)) for x in Xs]) - self._ioh_opt_y, 0.0)
        if self.is_mixed:
            X_num, cats = self.decode_mixed(X)
            if self.family == "mixed_hpo_sparse":
                # Zero out dummy numeric cols (c2_dummy, c3_dummy)
                X_num = X_num.copy()
                X_num[:, 2] = 0.5
                X_num[:, 3] = 0.5
            c0 = cats[0] if cats else np.zeros(len(X), dtype=int)
            out = np.zeros(len(X), dtype=float)
            for c_val in np.unique(c0):
                mask = c0 == c_val
                mode, params = self._mixed_subs[int(c_val)]
                if mode == "tree":
                    sub = _eval_random_trees(X_num[mask], params)
                elif mode == "rosen":
                    R, center, sc = params
                    U = 1.0 + sc * (X_num[mask] - center) @ R.T
                    sub = np.sum((1.0 - U[:, :-1]) ** 2 + 20.0 * (U[:, 1:] - U[:, :-1] ** 2) ** 2, axis=1)
                    sub = np.log1p(sub)
                else:
                    sub = _eval_rff(X_num[mask], *params)
                out[mask] = sub + self._cat_offsets[int(c_val)]
            for j, W in enumerate(self._cat_pair_weights):
                if self.family == "mixed_hpo_sparse" and j == 0:
                    continue  # cat1_dummy is inactive
                out += W[cats[j], cats[j + 1]]
            return out

        fam = self.family
        if fam in ("gp", "gp_circ_med", "gp_rff", "gp_rff_512"):
            return _eval_rff(X, *self._rff)
        if fam == "gp_input_warp":
            a_k, b_k, R_w = self._in_warp
            Xc = np.clip(X, 1e-6, 1.0 - 1e-6)
            U = 1.0 - (1.0 - Xc ** a_k[None, :]) ** b_k[None, :]
            Ur = (U - 0.5) @ R_w.T + 0.5
            return _eval_rff(Ur, *self._rff)
        if fam == "gp_output_warp":
            gn = _eval_rff(X, *self._rff) / self._rff_std
            mode, alpha = self._out_warp
            if mode == "exp":
                return np.exp(np.minimum(alpha * gn, 40.0))
            if mode == "sinh":
                return np.sinh(np.clip(alpha * gn, -25.0, 25.0))
            return np.sign(gn) * (np.abs(gn) ** alpha)
        if fam == "gp_exp":
            gn = _eval_rff(X, *self._rff) / self._rff_std
            return np.exp(np.minimum(2.0 * gn, 40.0))
        if fam == "gp_nonstat":
            base = _eval_rff(X, *self._rff)
            c, rad, depth = self._funnel
            r2 = np.sum(((X - c[None, :]) / rad) ** 2, axis=1)
            return base - depth * np.exp(-0.5 * r2)
        if fam == "gp_additive":
            return sum(_eval_rff(X[:, j : j + 1], *p) for j, p in enumerate(self._add_parts))
        if fam == "mlp_prior":
            act, R_in, sc, layers, W_out, bowl_c, bowl_w, out_pow = self._mlp
            h = ((X - 0.5) @ R_in.T) * sc[None, :]
            for W, b in layers:
                h = h @ W + b[None, :]
                if act == "tanh":
                    h = np.tanh(h)
                elif act == "sin":
                    h = np.sin(h)
                elif act == "gelu":
                    h = 0.5 * h * (1.0 + np.tanh(0.7978845608 * (h + 0.044715 * (h ** 3))))
                elif act == "relu":
                    h = np.maximum(h, 0.0)
                else:
                    h = np.sqrt(h * h + 0.05) - math.sqrt(0.05)
            out = h @ W_out
            if bowl_w > 0.0:
                out = out + bowl_w * np.sum((X - bowl_c[None, :]) ** 2, axis=1)
            if out_pow > 1.0:
                out = np.sign(out) * (np.abs(out) ** out_pow)
            return out
        if fam == "symbolic_comp":
            atoms, comb, out_exp = self._sym
            vals_list = []
            for atype, R_a, c_a, w_a, sc_a, wt_a in atoms:
                Z = (X - c_a[None, :]) @ R_a.T
                if atype == "quad":
                    v = np.sum(w_a[None, :] * ((sc_a * Z) ** 2), axis=1)
                elif atype == "wave":
                    v = np.sum(w_a[None, :] * (1.0 - np.cos(2.0 * np.pi * sc_a * Z)), axis=1)
                elif atype == "well":
                    d2 = np.sum(w_a[None, :] * ((sc_a * Z) ** 2), axis=1)
                    v = 1.0 - np.exp(-0.5 * d2)
                else:
                    Za = np.where(Z > 0, 3.0 * Z, Z)
                    v = np.sqrt(np.sum(w_a[None, :] * (np.abs(sc_a * Za) ** 2.2), axis=1) + 1e-12)
                vals_list.append(wt_a * v)
            V = np.vstack(vals_list)
            if comb == "sum":
                out = V.sum(axis=0)
            elif comb == "smooth_min":
                out = -0.25 * np.log(np.mean(np.exp(np.clip(-4.0 * V, -40.0, 40.0)), axis=0))
            else:
                out = V[0] + 0.5 * V[1] * (1.0 + V[2])
            if out_exp > 1.0:
                out = np.sign(out) * (np.abs(out) ** out_exp)
            return out
        if fam == "valley_gen":
            R_v, c_v, weights_v, curv, asym, warp_amp, warp_freq, p_exp = self._valley
            Z = (X - c_v[None, :]) @ R_v.T
            if warp_amp > 0.0:
                # Smooth monotone random-frequency harmonic warp (zero at Z=0; NOT BBOB T_osz)
                Z = Z + (warp_amp / warp_freq) * np.sin(warp_freq * Z)
            if asym > 1.0:
                Z = np.where(Z > 0, asym * Z, Z)
            if curv > 0.0 and self.dim >= 2:
                # Curved banana-like coupling between consecutive rotated coordinates (exact 0 at Z=0)
                Zc = Z.copy()
                Zc[:, 1:] = Z[:, 1:] - curv * (Z[:, :-1] ** 2)
                Z = Zc
            return np.sum(weights_v[None, :] * (np.abs(Z) ** p_exp), axis=1)
        if fam == "curved_tube_gen":
            R_ct, c_ct, lam, a_s, w_s, b_s, g_s = self._curved_tube
            Z = (X - c_ct[None, :]) @ R_ct.T
            U = Z.copy()
            if self.dim >= 2:
                z0 = Z[:, 0:1]
                U[:, 1:] = Z[:, 1:] - a_s[None, :] * np.sin(w_s[None, :] * z0) - b_s[None, :] * np.tanh(g_s[None, :] * z0)
            return np.sum(lam[None, :] * (U ** 2), axis=1)
        if fam == "aniso_smooth_basin_gen":
            R_ab, c_ab, lam, twist_amp, twist_rate = self._aniso_basin
            Z = (X - c_ab[None, :]) @ R_ab.T
            r = np.linalg.norm(Z, axis=1)
            U = Z.copy()
            for p_idx in range(len(twist_amp)):
                j0, j1 = 2 * p_idx, 2 * p_idx + 1
                th = twist_amp[p_idx] * np.tanh(twist_rate[p_idx] * (r ** 2))
                ct, st = np.cos(th), np.sin(th)
                z0, z1 = Z[:, j0], Z[:, j1]
                U[:, j0] = ct * z0 - st * z1
                U[:, j1] = st * z0 + ct * z1
            return np.sum(lam[None, :] * (U ** 2), axis=1)
        if fam == "polyhedral_ridge_gen":
            R_pr, c_pr, w_pr, V, slopes, alphas, eta, p_lp = self._poly_ridge
            Z = (X - c_pr[None, :]) @ R_pr.T
            ZW = Z * w_pr[None, :]
            proj = np.maximum(ZW @ V.T, 0.0) * slopes[None, :]
            return np.max(proj ** alphas[None, :], axis=1) + eta * np.sum((w_pr[None, :] * np.abs(Z)) ** p_lp, axis=1)
        if fam == "asym_cusp_funnel_gen":
            R_ac, c_ac, w_ac, beta_f, cliffs, cliff_signs, p_vec, q_out = self._asym_cusp
            Z = (X - c_ac[None, :]) @ R_ac.T
            U = Z.copy()
            if self.dim >= 2:
                U[:, 1:] = Z[:, 1:] - beta_f[None, :] * np.abs(Z[:, 0:1])
            A = np.where((U * cliff_signs[None, :]) > 0.0, cliffs[None, :], 1.0)
            return np.sum(w_ac[None, :] * (np.abs(A * U) ** p_vec[None, :]), axis=1) ** q_out
        if fam == "multibasin_gen":
            centers, heights, rotations, conds, widths, gamma = self._multibasin
            best = np.full(len(X), np.inf)
            for k in range(len(heights)):
                Z = ((X - centers[k]) @ rotations[k].T) / widths[k]
                d2 = np.sum(conds[k][None, :] * (Z ** 2), axis=1)
                val = 1.0 - (1.0 - heights[k]) * np.exp(-0.5 * d2 / self.dim)
                best = np.minimum(best, val)
            funnel = gamma * np.sum((X - centers[0][None, :]) ** 2, axis=1) if gamma > 0.0 else 0.0
            return np.maximum(best, 0.0) + funnel
        if fam == "periodic_gen":
            R_p, c_p, freq, bowl_ratio, ripple_amp, cond_p = self._periodic
            Z = (X - c_p[None, :]) @ R_p.T
            bowl = bowl_ratio * np.sum(cond_p[None, :] * (Z ** 2), axis=1)
            ripple = ripple_amp * np.mean(1.0 - np.cos(2.0 * np.pi * freq[None, :] * Z), axis=1)
            return bowl + ripple
        if fam == "step_quantized":
            R_s, c_s, cond_s, bins = self._step_q
            Xq = np.empty_like(X)
            for j, (edges, mids) in enumerate(bins):
                idx = np.searchsorted(edges, X[:, j], side="right")
                Xq[:, j] = mids[idx]
            Z = (Xq - c_s[None, :]) @ R_s.T
            return np.sum(cond_s[None, :] * (Z ** 2), axis=1)
        if fam == "fourier":
            freq, phase, amp = self._fourier
            return (np.cos(2.0 * np.pi * (X @ freq.T) + phase[None, :]) * amp[None, :]).sum(axis=1)
        if fam == "tree_surrogate":
            return _eval_random_trees(X, self._trees)
        if fam == "active_subspace":
            return self._sub_fn.eval_clean(X[:, self._active_idx])
        if fam == "gallagher_param":
            centers, heights, rotations, conds, widths = self._gallagher
            # Smooth min across Gaussian peaks (f* = 0 at centers[0])
            best = np.full(len(X), np.inf)
            for k in range(len(heights)):
                Z = ((X - centers[k]) @ rotations[k].T) / widths[k]
                d2 = np.sum(conds[k][None, :] * (Z ** 2), axis=1)
                val = 1.0 - (1.0 - heights[k]) * np.exp(-0.5 * d2 / self.dim)
                best = np.minimum(best, val)
            return np.maximum(best, 0.0)

        # Rotated/shifted exact-minimum families
        if fam == "linear_slope":
            # Corner optimum: x_j = 1 if sign > 0 else 0
            dist = np.where(self._signs[None, :] > 0, 1.0 - X, X)
            return (dist * self._weights[None, :]).sum(axis=1)
        if fam == "corner_logscale":
            Xf = np.where(self._flip[None, :] == 1, 1.0 - X, X)
            U = (10.0 ** (3.0 * Xf) - 1.0) / (10.0 ** 3 - 1.0)
            U_star = (10.0 ** (3.0 * self._target) - 1.0) / (10.0 ** 3 - 1.0)
            return np.sum(self._weights[None, :] * ((U - U_star[None, :]) ** 2), axis=1)

        Z = (X - self._c[None, :]) @ self._rot.T
        if fam == "rosen":
            U = 1.0 + self._scale * Z
            return np.sum((1.0 - U[:, :-1]) ** 2 + self._b * (U[:, 1:] - U[:, :-1] ** 2) ** 2, axis=1)
        if fam == "sector":
            return ((np.where(Z > 0, self._a, 1.0) * Z) ** 2).sum(axis=1) ** 0.9
        if fam == "powers":
            exps = np.array([2.0 + (self._p - 2.0) * j / max(self.dim - 1, 1) for j in range(self.dim)])
            A = np.abs(self._scale * Z)
            return np.sqrt(np.sum(A ** exps[None, :], axis=1))
        if fam == "ellipsoid":
            return np.sum(self._cond[None, :] * (Z ** 2), axis=1)
        if fam == "rastrigin_rot":
            U = self._scale * Z
            return 10.0 * np.sum(1.0 - np.cos(2.0 * np.pi * U), axis=1) + np.sum(U ** 2, axis=1)
        if fam == "ackley_rot":
            U = self._scale * Z
            t1 = -20.0 * np.exp(-0.2 * np.sqrt(np.mean(U ** 2, axis=1)))
            t2 = -np.exp(np.mean(np.cos(2.0 * np.pi * U), axis=1))
            return np.maximum(t1 + t2 + 20.0 + math.e, 0.0)
        if fam == "schaffer_f7_rot":
            U = self._scale * Z
            s = np.sqrt(U[:, :-1] ** 2 + U[:, 1:] ** 2)
            inner = np.sqrt(s) * (1.0 + np.sin(50.0 * (s ** 0.2)) ** 2)
            return (np.mean(inner, axis=1)) ** 2
        raise ValueError(fam)

    def eval_noisy(self, X: np.ndarray, rng: Optional[np.random.Generator] = None) -> tuple[np.ndarray, np.ndarray]:
        """Returns (y_observed, y_clean)."""
        y_clean = self.eval_clean(X)
        if self.noise_mode == "none" or self.noise_sigma <= 0.0:
            return y_clean.copy(), y_clean
        rng = rng or np.random.default_rng(0)
        if self.noise_mode == "homoscedastic":
            eps = rng.standard_normal(len(y_clean)) * (self.noise_sigma * self.iqr)
            return y_clean + eps, y_clean
        if self.noise_mode == "hetero":
            # Higher noise in worse regions (HPO-like heteroscedasticity)
            norm = np.clip((y_clean - self.lo) / max(self.hi - self.lo, 1e-9), 0.0, 5.0)
            scale = self.noise_sigma * self.iqr * (0.5 + 1.5 * np.sqrt(norm))
            eps = rng.standard_normal(len(y_clean)) * scale
            return y_clean + eps, y_clean
        raise ValueError(f"Unknown noise_mode: {self.noise_mode!r}")

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self.eval_clean(X)

    def log_regret(self, y_clean: np.ndarray) -> np.ndarray:
        """Cumulative best-visited log10 normalized regret (oracle best clean point up to step t)."""
        regret = np.maximum((np.minimum.accumulate(np.asarray(y_clean, float)) - self.lo) / max(self.hi - self.lo, 1e-12), 0.0)
        return np.log10(regret + EPS)

    def log_regret_raw(self, y_vals: np.ndarray) -> np.ndarray:
        """Pointwise log10 normalized simple regret WITHOUT min-accumulate (used for noisy observed-incumbent scoring)."""
        regret = np.maximum((np.asarray(y_vals, float) - self.lo) / max(self.hi - self.lo, 1e-12), 0.0)
        return np.log10(regret + EPS)


# -------------------------------------------------------------------------------------- Real HPO (Syne-Tune) Adapter
class RealHPOProbeFunction(ProbeFunction):
    """Wraps a cached Syne-Tune blackbox (BBOmix / FC-Net / LC-Bench / NAS-201) into the ProbeFunction interface."""

    def __init__(self, blackbox_name: str, dataset_name: str, bb, metric: str, mode: str = "min"):
        from syne_tune.config_space import Categorical, FiniteRange, Float, Integer, is_log_space

        self.family = f"real_{blackbox_name}"
        self.i = 0
        self.suite = "real_hpo"
        self.noise_mode = "none"
        self.noise_sigma = 0.0
        self.is_mixed = True
        self._base2d = None
        self._ioh_prob = None
        self._bb = bb
        self._metric = metric
        self._sign = -1.0 if mode == "max" else 1.0
        self.fid = f"real_{blackbox_name}__{dataset_name}"
        self.spec = {"group": blackbox_name, "dataset": dataset_name, "metric": metric, "mode": mode}

        cs = bb.configuration_space
        self._hp_names = []
        self._hp_domains = []
        self.var_specs = []
        # Order numerical first, categorical last (matching open_optformer/history.py)
        num_items = [(k, v) for k, v in cs.items() if not isinstance(v, Categorical)]
        cat_items = [(k, v) for k, v in cs.items() if isinstance(v, Categorical)]
        for k, hp in num_items + cat_items:
            self._hp_names.append(k)
            self._hp_domains.append(hp)
            if isinstance(hp, Categorical):
                self.var_specs.append(VarSpec(k, "CAT", 0, len(hp.categories) - 1, n_categories=len(hp.categories)))
            elif isinstance(hp, Integer) or (isinstance(hp, FiniteRange) and hp.cast_int):
                self.var_specs.append(VarSpec(k, "INT", float(hp.lower), float(hp.upper)))
            elif isinstance(hp, (Float, FiniteRange)):
                vt = "LOG_UNI" if is_log_space(hp) else "UNI"
                self.var_specs.append(VarSpec(k, vt, float(hp.lower), float(hp.upper)))
            else:
                self.var_specs.append(VarSpec(k, "UNI", 0.0, 1.0))

        self.dim = len(self.var_specs)
        # Estimate true lo/hi/iqr directly from the underlying tabular objective array if available
        try:
            idx = bb.objectives_names.index(metric)
            vals = self._sign * np.asarray(bb.objectives_evaluations[..., -1, idx], float).ravel()
            vals = vals[np.isfinite(vals)]
        except Exception:
            rng = np.random.default_rng(seed_of("real-hpo-bnd", self.fid))
            vals = self.eval_clean(self.sample_uniform(1024, rng))
        self.lo = float(vals.min())
        self.hi = float(max(np.median(vals), self.lo + 1e-6))
        q75, q25 = np.percentile(vals, [75.0, 25.0])
        self.iqr = float(max(q75 - q25, 1e-9))

    def _row_to_config(self, row: np.ndarray) -> dict[str, Any]:
        from syne_tune.config_space import Categorical, FiniteRange, Integer, is_log_space

        cfg = {}
        for j, (name, hp, vs) in enumerate(zip(self._hp_names, self._hp_domains, self.var_specs)):
            u = float(np.clip(row[j], 0.0, 1.0))
            if isinstance(hp, Categorical):
                idx = min(int(u * len(hp.categories)), len(hp.categories) - 1)
                cfg[name] = hp.categories[idx]
            elif isinstance(hp, FiniteRange):
                n_v = len(hp.values)
                idx = min(int(u * n_v), n_v - 1)
                cfg[name] = hp.values[idx]
            elif isinstance(hp, Integer):
                if is_log_space(hp):
                    v = math.exp(math.log(hp.lower) + u * (math.log(hp.upper) - math.log(hp.lower)))
                else:
                    v = hp.lower + u * (hp.upper - hp.lower)
                cfg[name] = int(np.clip(round(v), hp.lower, hp.upper))
            else:
                if is_log_space(hp):
                    v = math.exp(math.log(hp.lower) + u * (math.log(hp.upper) - math.log(hp.lower)))
                else:
                    v = hp.lower + u * (hp.upper - hp.lower)
                cfg[name] = float(np.clip(v, hp.lower, hp.upper))
        return cfg

    def eval_clean(self, X: np.ndarray) -> np.ndarray:
        X = np.clip(np.atleast_2d(np.asarray(X, float)), 0.0, 1.0)
        out = np.empty(len(X), dtype=float)
        for idx, row in enumerate(X):
            cfg = self._row_to_config(row)
            res = self._bb.objective_function(cfg)
            val = res[self._metric]
            if isinstance(val, (list, np.ndarray)):
                val = float(np.asarray(val).ravel()[-1])
            out[idx] = self._sign * float(val)
        return out


def discover_real_hpo_tasks(max_tasks: int = 12) -> list[RealHPOProbeFunction]:
    """Auto-discover cached Syne-Tune blackboxes (FC-Net, LC-Bench, NAS-201, BBOmix) without triggering downloads."""
    try:
        from syne_tune.blackbox_repository import add_surrogate, load_blackbox
        from syne_tune.blackbox_repository.repository import repository_path
    except Exception:
        return []

    candidate_roots = []
    for env_var in ("SYNE_TUNE_BLACKBOX_REPO", "BLACKBOX_REPO"):
        if os.environ.get(env_var):
            candidate_roots.append(Path(os.environ[env_var]))
    repo_p = repository_path() if callable(repository_path) else repository_path
    candidate_roots.extend([
        Path(repo_p),
        Path("/data/horse/ws/luth474h-fmbo/blackbox_repository"),
        Path.home() / "blackbox_repository",
    ])
    existing_roots = [p for p in candidate_roots if p.exists()]
    if not existing_roots:
        return []

    # Candidate (blackbox_name, metric, mode, max_datasets)
    specs = [
        ("fcnet", "metric_valid_loss", "min", 4),
        ("lcbench", "val_accuracy", "max", 4),
        ("nasbench201", "metric_valid_error", "min", 3),
        ("bbomix_vanillix_schc", "metric_avg_ml_task_performance", "max", 2),
        ("bbomix_varix_tcga", "metric_avg_ml_task_performance", "max", 2),
    ]
    tasks: list[RealHPOProbeFunction] = []
    for bb_name, metric, mode, k_max in specs:
        if len(tasks) >= max_tasks:
            break
        # Only load if already cached locally (never trigger network download on compute nodes)
        if not any((r / bb_name).exists() for r in existing_roots):
            continue
        try:
            bb_dict = load_blackbox(bb_name, skip_if_present=True)
            if not isinstance(bb_dict, dict):
                bb_dict = {"default": bb_dict}
            for ds_name in sorted(bb_dict.keys())[:k_max]:
                if len(tasks) >= max_tasks:
                    break
                bb = add_surrogate(bb_dict[ds_name], surrogate="KNeighborsRegressor", surrogate_kwargs={"n_neighbors": 1})
                tasks.append(RealHPOProbeFunction(bb_name, ds_name, bb, metric=metric, mode=mode))
        except Exception:
            continue
    return tasks
