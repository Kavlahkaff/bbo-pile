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
    "gp", "gp_rff", "rosen", "sector", "powers", "ellipsoid", "fourier",
    "gp_exp", "gp_nonstat", "gp_additive",
    "rastrigin_rot", "ackley_rot", "schaffer_f7_rot", "gallagher_param", "linear_slope",
    "tree_surrogate", "active_subspace", "corner_logscale",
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


def _estimate_bounds_continuous(fn_eval, dim: int, seed: int, n_sobol: int = 4096, n_polish: int = 6):
    """Estimate (lo, hi, iqr) on [0,1]^dim using scrambled Sobol + quick L-BFGS-B polish for lo."""
    rng = np.random.default_rng(seed)
    m = int(math.ceil(math.log2(max(n_sobol, 64))))
    pts = qmc.Sobol(dim, scramble=True, seed=rng).random_base2(m)
    vals = np.asarray(fn_eval(pts), float)
    lo = float(vals.min())
    hi = float(np.median(vals))
    q75, q25 = np.percentile(vals, [75.0, 25.0])
    iqr = float(max(q75 - q25, 1e-9))
    # Polish top-k Sobol points locally so lo is tight even in higher dimensions
    if n_polish > 0:
        best_idx = np.argsort(vals)[:n_polish]
        bounds = [(0.0, 1.0)] * dim
        for idx in best_idx:
            try:
                res = minimize(
                    lambda x: float(fn_eval(np.asarray(x, float)[None])[0]),
                    pts[idx],
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": 40},
                )
                if np.isfinite(res.fun) and res.fun < lo:
                    lo = float(res.fun)
            except Exception:
                pass
    if hi <= lo + 1e-12:
        hi = float(max(vals.max(), lo + 1.0))
    return lo, hi, iqr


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
        if family in ("tree_surrogate", "active_subspace", "corner_logscale"):
            return "hpo_like_cont"
        if family in ("gp", "rosen", "sector", "powers", "ellipsoid", "fourier"):
            return "v4_core"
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
        inst = (self.i % 500) + 1
        self._ioh_prob = ioh.get_problem(f_id, inst, self.dim, ioh.ProblemClass.BBOB)
        self._ioh_opt_y = float(self._ioh_prob.optimum.y)
        self.spec = {"f_id": f_id, "bbob_name": BBOB_NAMES[f_id], "inst": inst}
        self.lo = 0.0
        rng = np.random.default_rng(seed_of(f"{self.family}-d{self.dim}-med", self.i))
        vals = self.eval_clean(rng.uniform(size=(4096, self.dim)))
        self.hi = float(max(np.median(vals), 1e-9))
        q75, q25 = np.percentile(vals, [75.0, 25.0])
        self.iqr = float(max(q75 - q25, 1e-9))

    def _init_continuous(self):
        fam, i, d = self.family, self.i, self.dim
        # Exact 2D continuity for v4 families
        if d == 2 and fam in ("gp", "rosen", "sector", "powers", "ellipsoid", "fourier"):
            self._base2d = Base2DFunction(fam, i)
            self.spec = dict(self._base2d.spec)
            self.spec["group"] = self._base2d.group
            self.lo, self.hi = self._base2d.lo, self._base2d.hi
            rng = np.random.default_rng(seed_of(f"{fam}-d2-iqr", i))
            vals = self._base2d(rng.uniform(size=(2048, 2)))
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            self.iqr = float(max(q75 - q25, 1e-9))
            return

        rng = np.random.default_rng(seed_of(f"probe-{fam}-d{d}", i))
        if fam in ("gp", "gp_rff", "gp_exp", "gp_nonstat"):
            kind = KINDS[i % 4]
            scale_d = math.sqrt(d / 2.0)
            ls = np.exp(rng.uniform(math.log(0.08 * scale_d), math.log(0.55 * scale_d), size=d))
            var = float(np.exp(rng.uniform(math.log(0.25), math.log(4.0))))
            omega, phase, weights = _sample_rff_params(kind, ls, var, d, rng, n_feat=256)
            self._rff = (omega, phase, weights)
            self.spec = {"kind": kind, "group": kind, "ls": ls.tolist(), "var": var}
            if fam == "gp_nonstat":
                c = rng.uniform(0.15, 0.85, size=d)
                rad = float(rng.uniform(0.07, 0.16) * scale_d)
                depth = float(rng.uniform(2.5, 4.5) * math.sqrt(var))
                self._funnel = (c, rad, depth)
                self.spec["funnel_rad"] = rad
            self.lo, self.hi, self.iqr = _estimate_bounds_continuous(
                self.eval_clean, d, seed_of(f"{fam}-d{d}-bnd", i), n_sobol=4096, n_polish=6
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
                self.eval_clean, d, seed_of(f"{fam}-d{d}-bnd", i), n_sobol=4096, n_polish=6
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
                self.eval_clean, d, seed_of(f"{fam}-d{d}-bnd", i), n_sobol=4096, n_polish=6
            )
            return

        if fam == "tree_surrogate":
            self._trees = _build_random_trees(d, rng, n_trees=14, depth=4)
            self.spec = {"group": "tree_surrogate"}
            self.lo, self.hi, self.iqr = _estimate_bounds_continuous(
                self.eval_clean, d, seed_of(f"{fam}-d{d}-bnd", i), n_sobol=8192, n_polish=0
            )
            return

        if fam == "active_subspace":
            k = max(1, min(2, d - 1)) if d <= 4 else max(2, d // 3)
            active_idx = sorted(rng.choice(d, size=k, replace=False).tolist())
            sub_fam = ["gp_rff", "rosen", "gallagher_param"][i % 3]
            if k == 1 and sub_fam == "rosen":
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
        if fam in ("gp", "gp_rff"):
            return _eval_rff(X, *self._rff)
        if fam == "gp_exp":
            g = _eval_rff(X, *self._rff)
            return np.exp(np.clip(2.0 * g, -10.0, 12.0))
        if fam == "gp_nonstat":
            base = _eval_rff(X, *self._rff)
            c, rad, depth = self._funnel
            r2 = np.sum(((X - c[None, :]) / rad) ** 2, axis=1)
            return base - depth * np.exp(-0.5 * r2)
        if fam == "gp_additive":
            return sum(_eval_rff(X[:, j : j + 1], *p) for j, p in enumerate(self._add_parts))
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
        regret = np.maximum((np.minimum.accumulate(np.asarray(y_clean, float)) - self.lo) / max(self.hi - self.lo, 1e-12), 0.0)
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
