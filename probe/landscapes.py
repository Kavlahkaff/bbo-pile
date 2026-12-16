"""Stage-1 continuous benchmark landscapes and ELA feature extraction.

Covers:
  1. 14 BBOB-disjoint procedural training families (`STAGE1_FAMILIES` / `PROBE_P7_BAL_FAMILIES`):
     - 8 GP / TuRBO-leaning: `gp_rff`, `gp_output_warp`, `gp_nonstat`, `gp_additive`,
       `mlp_prior`, `multibasin_gen`, `periodic_gen`, `symbolic_comp`
     - 6 Local-search-leaning (`BOBYQA` / `NM`): `curved_tube_gen`, `aniso_smooth_basin_gen`,
       `polyhedral_ridge_gen`, `asym_cusp_funnel_gen`, `valley_gen`, `corner_logscale`
  2. Official 24 BBOB zero-shot evaluation functions via `ioh` (arbitrary dim >= 2, mapped [0,1]^d -> [-5,5]^d).
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from datagen.functions import KINDS, NU, seed_of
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

# Validated Stage-1 BBOB-disjoint procedural training suite (0/72 ELA leakage warnings across d in {2, 4, 6})
STAGE1_FAMILIES = [
    # 8 GP / TuRBO-leaning procedural families
    "gp_rff", "gp_output_warp", "gp_nonstat", "gp_additive",
    "mlp_prior", "multibasin_gen", "periodic_gen", "symbolic_comp",
    # 6 Local-search-leaning (BOBYQA / NM) procedural families
    "curved_tube_gen", "aniso_smooth_basin_gen",
    "polyhedral_ridge_gen", "asym_cusp_funnel_gen",
    "valley_gen", "corner_logscale",
]

PROBE_P7_BAL_FAMILIES = list(STAGE1_FAMILIES)
PROBE_P7_GEN_FAMILIES = [
    "curved_tube_gen", "aniso_smooth_basin_gen", "polyhedral_ridge_gen", "asym_cusp_funnel_gen",
    "valley_gen", "corner_logscale",
    "gp_rff", "gp_output_warp", "mlp_prior", "multibasin_gen", "periodic_gen", "symbolic_comp",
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
        g = rng.gamma(shape=nu, scale=1.0 / nu, size=(n_feat, 1))
        omega = (z / np.sqrt(np.maximum(g, 1e-12))) / ls[None, :]
    phase = rng.uniform(0.0, 2.0 * np.pi, size=n_feat)
    weights = rng.standard_normal(n_feat) * math.sqrt(2.0 * var / n_feat)
    return omega, phase, weights


def _eval_rff(X: np.ndarray, omega: np.ndarray, phase: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.cos(X @ omega.T + phase[None, :]) @ weights


def _estimate_bounds_continuous(fn_eval, dim: int, seed: int, extra_starts: Optional[np.ndarray] = None):
    """Estimate (lo, hi, iqr) on [0,1]^dim: dense scrambled Sobol -> batched shrinking local search -> L-BFGS-B polish."""
    rng = np.random.default_rng(seed)
    m, n_starts, n_rounds = (15, 128, 25) if dim <= 3 else (16, 256, 30)
    n_batch, n_polish = 32, 10

    def ev(P):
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


ELA_FEATURE_NAMES = [
    "med_yn", "iqr_yn", "q10_yn", "q90_yn",
    "skew_proxy", "kurt_proxy", "tail_ratio", "log_span_ratio",
    "tie_frac", "nn_slope_med", "nn_slope_p90", "nn_slope_iqr",
    "fdc_spearman", "lin_r2", "quad_r2", "local_min_frac",
    "bnd_dist_best", "center_dist_best", "imp_ratio_half", "x_spread",
]


def extract_ela_features(X: np.ndarray, y: np.ndarray, t: Optional[int] = None) -> list[float]:
    """20 scale-invariant Exploratory Landscape Analysis (ELA) meta-features from the first t evaluations."""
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

    best_i = int(np.argmin(yt))
    x_best = Xt[best_i]
    d_best = np.linalg.norm(Xt - x_best[None, :], axis=1)
    if float(np.std(d_best)) > 1e-12 and float(np.std(yn)) > 1e-12:
        rho = spearmanr(d_best, yn).statistic
        fdc = float(rho) if np.isfinite(rho) else 0.0
    else:
        fdc = 0.0

    ss_tot = float(np.sum((yn - yn.mean()) ** 2))
    lin_r2, quad_r2 = 0.0, 0.0
    if ss_tot > 1e-12:
        X_lin = np.column_stack([np.ones(t_eff), Xt])
        reg_l = 1e-4 * np.eye(X_lin.shape[1])
        reg_l[0, 0] = 0.0
        try:
            b_l = np.linalg.solve(X_lin.T @ X_lin + reg_l, X_lin.T @ yn)
            lin_r2 = float(np.clip(1.0 - np.sum((yn - X_lin @ b_l) ** 2) / ss_tot, 0.0, 1.0))
        except Exception:
            lin_r2 = 0.0
        if t_eff >= 2 * d + 2:
            X_quad = np.column_stack([np.ones(t_eff), Xt, Xt ** 2])
            reg_q = 1e-4 * np.eye(X_quad.shape[1])
            reg_q[0, 0] = 0.0
            try:
                b_q = np.linalg.solve(X_quad.T @ X_quad + reg_q, X_quad.T @ yn)
                quad_r2 = float(np.clip(1.0 - np.sum((yn - X_quad @ b_q) ** 2) / ss_tot, 0.0, 1.0))
            except Exception:
                quad_r2 = lin_r2
        else:
            quad_r2 = lin_r2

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


class ProbeFunction:
    """Unified objective wrapper for continuous [0,1]^d Stage-1 procedural landscapes and official BBOB-24."""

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
        self.suite = self._infer_suite(family)
        self.fid = f"{family}-d{self.dim}-{self.i}"
        self.spec: dict[str, Any] = {}
        self._ioh_prob = None
        self._ioh_opt_y = 0.0

        if family.startswith("bbob_f"):
            self._init_bbob()
        else:
            self._init_continuous()

    @staticmethod
    def _infer_suite(family: str) -> str:
        if family.startswith("bbob_f"):
            return "bbob"
        if family == "corner_logscale":
            return "hpo_like_cont"
        if family in ("gp_rff", "gp_nonstat", "gp_additive"):
            return "bbo_synth"
        return "proc_v2"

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
        inst = int(self.i) + 1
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

    def _set_zero_min_stats(self, rng: np.random.Generator):
        self.lo = 0.0
        vals = self.eval_clean(rng.uniform(size=(4096, self.dim)))
        self.hi = float(max(np.median(vals), 1e-9))
        q75, q25 = np.percentile(vals, [75.0, 25.0])
        self.iqr = float(max(q75 - q25, 1e-9))

    def _init_continuous(self):
        fam, i, d = self.family, self.i, self.dim
        rng = np.random.default_rng(seed_of(f"probe-{fam}-d{d}", i))

        if fam in ("gp_rff", "gp_nonstat", "gp_output_warp"):
            kind = KINDS[i % 4]
            scale_d = math.sqrt(d / 2.0)
            if d <= 2:
                ls = np.exp(rng.uniform(math.log(0.05), math.log(0.50), size=d))
            else:
                ls = np.exp(rng.uniform(math.log(0.10 * math.sqrt(d)), math.log(0.45 * math.sqrt(d)), size=d))
            var = float(np.exp(rng.uniform(math.log(0.25), math.log(4.0))))
            n_feat = 512 if fam == "gp_output_warp" else 256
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
            elif fam == "gp_output_warp":
                mode = ["exp", "sinh", "pow"][i % 3]
                alpha = float(rng.uniform(0.8, 2.2) if mode == "exp" else rng.uniform(0.8, 1.8) if mode == "sinh" else rng.uniform(1.5, 3.5))
                self._out_warp = (mode, alpha)
                self.spec["group"] = f"outwarp_{mode}"
                self.spec["alpha"] = alpha
            self.lo, self.hi, self.iqr = _estimate_bounds_continuous(
                self.eval_clean, d, seed_of(f"{fam}-d{d}-bnd", i),
                extra_starts=self._funnel[0] if fam == "gp_nonstat" else None,
            )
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

        if fam == "mlp_prior":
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
            atoms = []
            for _ in range(3):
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
            R_v = _haar_rotation(d, rng)
            c_v = rng.uniform(0.05, 0.95, size=d)
            if rng.uniform() < 0.15:
                n_bnd = int(rng.integers(1, min(d, 3) + 1))
                for bj in rng.choice(d, size=n_bnd, replace=False):
                    c_v[int(bj)] = float(rng.choice([0.0, 1.0]))
            cond = float(np.exp(rng.uniform(0.0, math.log(1e5))))
            weights_v = np.exp(np.linspace(0.0, math.log(cond), d))
            curv = float(rng.uniform(0.4, 2.5)) if rng.uniform() < 0.6 else 0.0
            asym = float(np.exp(rng.uniform(math.log(2.5), math.log(25.0)))) if rng.uniform() < 0.5 else 1.0
            warp_amp = float(rng.uniform(0.15, 0.45)) if rng.uniform() < 0.45 else 0.0
            warp_freq = float(rng.uniform(3.0, 12.0))
            p_exp = float(rng.uniform(1.4, 3.0))
            if curv == 0.0 and asym == 1.0 and warp_amp == 0.0 and abs(p_exp - 2.0) < 0.4:
                curv = float(rng.uniform(0.5, 2.0))
            self._valley = (R_v, c_v, weights_v, curv, asym, warp_amp, warp_freq, p_exp)
            cond_bin = "c_low" if cond < 30.0 else "c_mid" if cond < 1000.0 else "c_high"
            self.spec = {"group": f"valley_{cond_bin}", "cond": cond, "curv": curv, "asym": asym, "p_exp": p_exp}
            self._set_zero_min_stats(rng)
            return

        if fam == "curved_tube_gen":
            R_ct = _haar_rotation(d, rng)
            c_ct = rng.uniform(0.15, 0.85, size=d)
            if rng.uniform() < 0.10:
                c_ct[int(rng.integers(0, d))] = float(rng.choice([0.05, 0.95]))
            cond = float(np.exp(rng.uniform(math.log(3e3), math.log(1e6))))
            if i % 2 == 0:
                lam = np.empty(d, dtype=float)
                lam[0] = 1.0
                lam[1:] = cond * np.exp(rng.uniform(-1.0, 0.0, size=d - 1))
                mode = "tube"
            else:
                lam = np.exp(np.linspace(0.0, math.log(cond), d))
                mode = "graded"
            a_s = rng.uniform(-0.40, 0.40, size=max(d - 1, 1))
            w_s = rng.uniform(2.5, 6.5, size=max(d - 1, 1))
            b_s = rng.uniform(-0.30, 0.30, size=max(d - 1, 1))
            g_s = rng.uniform(1.5, 4.5, size=max(d - 1, 1))
            self._curved_tube = (R_ct, c_ct, lam, a_s, w_s, b_s, g_s)
            self.spec = {"group": f"ctube_{mode}", "cond": cond, "mode": mode}
            self._set_zero_min_stats(rng)
            return

        if fam == "aniso_smooth_basin_gen":
            R_ab = _haar_rotation(d, rng)
            c_ab = rng.uniform(0.15, 0.85, size=d)
            cond = float(np.exp(rng.uniform(math.log(1e4), math.log(1e6))))
            if i % 2 == 0:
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
            self._set_zero_min_stats(rng)
            return

        if fam == "polyhedral_ridge_gen":
            R_pr = _haar_rotation(d, rng)
            c_pr = rng.uniform(0.10, 0.90, size=d)
            if rng.uniform() < 0.15:
                c_pr[int(rng.integers(0, d))] = float(rng.choice([0.02, 0.98]))
            cond = float(np.exp(rng.uniform(math.log(1e2), math.log(1e4))))
            w_pr = np.exp(np.linspace(0.0, math.log(cond), d))
            V_rand = rng.standard_normal((d + 2, d))
            V_rand /= np.maximum(np.linalg.norm(V_rand, axis=1, keepdims=True), 1e-9)
            V = np.vstack([np.eye(d), -np.eye(d), V_rand])
            slopes = np.exp(rng.uniform(0.0, math.log(80.0), size=len(V)))
            alphas = rng.uniform(0.55, 0.95, size=len(V))
            eta = float(rng.uniform(0.05, 0.20))
            p_lp = float(rng.uniform(0.50, 0.85))
            self._poly_ridge = (R_pr, c_pr, w_pr, V, slopes, alphas, eta, p_lp)
            self.spec = {"group": "poly_ridge", "cond": cond, "p_lp": p_lp}
            self._set_zero_min_stats(rng)
            return

        if fam == "asym_cusp_funnel_gen":
            R_ac = _haar_rotation(d, rng)
            c_ac = rng.uniform(0.08, 0.92, size=d)
            if rng.uniform() < 0.20:
                n_bnd = int(rng.integers(1, min(d, 2) + 1))
                for bj in rng.choice(d, size=n_bnd, replace=False):
                    c_ac[int(bj)] = float(rng.choice([0.0, 1.0]))
            cond = float(np.exp(rng.uniform(math.log(20.0), math.log(5e3))))
            w_ac = np.exp(np.linspace(0.0, math.log(cond), d))
            beta_f = rng.uniform(0.50, 1.5, size=max(d - 1, 1)) * rng.choice([-1.0, 1.0], size=max(d - 1, 1))
            cliffs = np.exp(rng.uniform(math.log(25.0), math.log(250.0), size=d))
            cliff_signs = rng.choice([-1.0, 1.0], size=d)
            p_vec = rng.uniform(0.65, 1.15, size=d)
            q_out = float(rng.uniform(0.50, 0.75))
            self._asym_cusp = (R_ac, c_ac, w_ac, beta_f, cliffs, cliff_signs, p_vec, q_out)
            self.spec = {"group": "asym_cusp", "cond": cond, "q_out": q_out}
            self._set_zero_min_stats(rng)
            return

        if fam == "multibasin_gen":
            n_basins = int(rng.integers(4, 36))
            centers = rng.uniform(0.05, 0.95, size=(n_basins, d))
            heights = np.concatenate([[0.0], rng.uniform(0.08, 0.85, size=n_basins - 1)])
            rotations = [_haar_rotation(d, rng) for _ in range(n_basins)]
            conds = np.exp(rng.uniform(0.0, math.log(100.0), size=(n_basins, d)))
            widths = rng.uniform(0.10, 0.35, size=n_basins) * math.sqrt(d / 2.0)
            gamma = float(rng.uniform(0.0, 1.2))
            self._multibasin = (centers, heights, rotations, conds, widths, gamma)
            self.spec = {"group": "mb_strong" if gamma > 0.5 else "mb_weak", "n_basins": n_basins, "gamma": gamma}
            self._set_zero_min_stats(rng)
            return

        if fam == "periodic_gen":
            R_p = _haar_rotation(d, rng)
            c_p = rng.uniform(0.05, 0.95, size=d)
            freq = rng.uniform(1.0, 4.0, size=d) / math.sqrt(d / 2.0)
            bowl_ratio = float(rng.uniform(0.1, 3.0))
            ripple_amp = float(rng.uniform(0.5, 4.0))
            cond_p = np.exp(rng.uniform(0.0, math.log(20.0), size=d))
            self._periodic = (R_p, c_p, freq, bowl_ratio, ripple_amp, cond_p)
            self.spec = {"group": "per_high" if ripple_amp > 2.0 else "per_low", "bowl_ratio": bowl_ratio, "ripple_amp": ripple_amp}
            self._set_zero_min_stats(rng)
            return

        if fam == "corner_logscale":
            self._target = rng.uniform(0.02, 0.15, size=d)
            self._flip = rng.choice([0, 1], size=d)
            self._weights = np.exp(rng.uniform(0.0, math.log(20.0), size=d))
            self.spec = {"group": "corner_logscale"}
            self._set_zero_min_stats(rng)
            return

        raise ValueError(f"Unknown Stage-1 / probe family: {fam!r}")

    def sample_uniform(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Uniformly sample n points in [0,1]^dim."""
        return rng.uniform(0.0, 1.0, size=(n, self.dim))

    def eval_clean(self, X: np.ndarray) -> np.ndarray:
        """Noiseless objective evaluation for X (n x dim) in [0, 1]^dim."""
        X = np.clip(np.atleast_2d(np.asarray(X, float)), 0.0, 1.0)
        if self._ioh_prob is not None:
            Xs = X * 10.0 - 5.0
            return np.maximum(np.array([float(self._ioh_prob(x)) for x in Xs]) - self._ioh_opt_y, 0.0)

        fam = self.family
        if fam == "gp_rff":
            return _eval_rff(X, *self._rff)
        if fam == "gp_output_warp":
            gn = _eval_rff(X, *self._rff) / self._rff_std
            mode, alpha = self._out_warp
            if mode == "exp":
                return np.exp(np.minimum(alpha * gn, 40.0))
            if mode == "sinh":
                return np.sinh(np.clip(alpha * gn, -25.0, 25.0))
            return np.sign(gn) * (np.abs(gn) ** alpha)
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
                Z = Z + (warp_amp / warp_freq) * np.sin(warp_freq * Z)
            if asym > 1.0:
                Z = np.where(Z > 0, asym * Z, Z)
            if curv > 0.0 and self.dim >= 2:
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
        if fam == "corner_logscale":
            Xf = np.where(self._flip[None, :] == 1, 1.0 - X, X)
            U = (10.0 ** (3.0 * Xf) - 1.0) / (10.0 ** 3 - 1.0)
            U_star = (10.0 ** (3.0 * self._target) - 1.0) / (10.0 ** 3 - 1.0)
            return np.sum(self._weights[None, :] * ((U - U_star[None, :]) ** 2), axis=1)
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
            norm = np.clip((y_clean - self.lo) / max(self.hi - self.lo, 1e-9), 0.0, 5.0)
            scale = self.noise_sigma * self.iqr * (0.5 + 1.5 * np.sqrt(norm))
            eps = rng.standard_normal(len(y_clean)) * scale
            return y_clean + eps, y_clean
        raise ValueError(f"Unknown noise_mode: {self.noise_mode!r}")

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self.eval_clean(X)

    def log_regret(self, y_clean: np.ndarray) -> np.ndarray:
        """Cumulative best-visited log10 normalized regret."""
        regret = np.maximum((np.minimum.accumulate(np.asarray(y_clean, float)) - self.lo) / max(self.hi - self.lo, 1e-12), 0.0)
        return np.log10(regret + EPS)

    def log_regret_raw(self, y_vals: np.ndarray) -> np.ndarray:
        """Pointwise log10 normalized simple regret without min-accumulate."""
        regret = np.maximum((np.asarray(y_vals, float) - self.lo) / max(self.hi - self.lo, 1e-12), 0.0)
        return np.log10(regret + EPS)
