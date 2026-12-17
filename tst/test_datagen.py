import json

import numpy as np
import pytest

from datagen.functions import FAMILIES, FAMILIES_V3, HELD_OUT, Function
from datagen.generate import BASE, main, n_functions, repair
from datagen.optimizers import OPTIMIZERS, TRIALS, gp_ucb_warped, initial_design, nelder_mead, run


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("opt", list(OPTIMIZERS))
def test_runs(family, opt):
    f = Function(family, 3)
    X = run(opt, f, 0)
    X0 = initial_design(3, 0)
    assert X.shape == (TRIALS, 2) and (X[:len(X0)] == X0).all()
    assert np.allclose(X * 999, np.rint(X * 999)) and X.min() >= 0 and X.max() <= 1
    assert (X == run(opt, Function(family, 3), 0)).all()
    assert np.isfinite(f.log_regret(f(X))).all()


@pytest.mark.parametrize("family", [f for f in FAMILIES if f not in ("gp", "fourier")])
def test_minimum(family):
    f = Function(family, 7)
    assert f(f.spec["c"])[0] < 1e-20


def test_nm_dedup_no_repeats():
    for fam in FAMILIES:
        f = Function(fam, 100_005)
        X0 = initial_design(f.i, 0)
        X = nelder_mead(f"{f.fid}|0|nm", f, X0, dedup=True)
        assert X.shape == (TRIALS, 2)
        assert (X == nelder_mead(f"{f.fid}|0|nm", f, X0, dedup=True)).all()
        q = [tuple(p) for p in np.rint(X * 999).astype(int).tolist()]
        assert not any(q[t] in set(q[:t]) for t in range(len(X0), len(q)))


def test_gp_ucb_warped():
    f = Function("rosen", 100_003)
    X0 = initial_design(f.i, 0)
    X = gp_ucb_warped(f"{f.fid}|0|m32_warp", f, X0, stop=15)
    assert X.shape == (15, 2) and np.allclose(X * 999, np.rint(X * 999))
    assert (X == gp_ucb_warped(f"{f.fid}|0|m32_warp", f, X0, stop=15)).all()


def test_generate_and_resume(tmp_path):
    args = ["--out", str(tmp_path), "--train", "0", "--limit", "2", "--workers", "1"]
    main(args)
    p = tmp_path / "traj_00000.jsonl"
    text = p.read_text()
    L = [json.loads(l) for l in text.splitlines()]
    assert len(L) == 2 * 5 * 3 and {d["i"] for d in L} == {BASE} and {d["split"] for d in L} == {"test"}
    d = L[0]
    assert np.allclose(Function(d["family"], d["i"])(np.array(d["k"]) / 999), d["y"], atol=0)
    p.write_text(text[: len(text) * 2 // 3])                          # crash in the middle of a line
    main(args)
    assert sorted(p.read_text().splitlines()) == sorted(text.splitlines())
    assert len(repair(p)) == 2


def test_split_sizes():
    assert sum(n_functions(f, "train", 3000) for f in FAMILIES if f != "gp") == n_functions("gp", "train", 3000)
    assert all(n_functions(f, s, 3000) == 0 for f in HELD_OUT for s in ("train", "val"))
    assert "fourier" in HELD_OUT and "fourier" not in FAMILIES_V3


def test_gp_np_analytic_log_ei_and_map():
    from datagen import gp_np

    rng = np.random.default_rng(123)
    X = rng.uniform(size=(14, 3))
    y = -np.sum((X - 0.35) ** 2, axis=1)
    gp = gp_np.GP(X, y, "m52", [0.3, 0.45, 0.25], 1.2, 1e-6)
    Xs = rng.uniform(size=(8, 3))

    # Joint posterior covariance matches predict() diagonal and is PSD
    mu1, sd1 = gp.predict(Xs)
    mu2, cov = gp.predict_cov(Xs)
    assert np.allclose(mu1, mu2, atol=1e-12)
    assert np.allclose(sd1 ** 2, np.maximum(np.diag(cov), 1e-12), atol=1e-12)
    assert np.linalg.eigvalsh(cov).min() > -1e-10

    # Analytic LogEI gradients across positive, near-zero, mid, and deep-tail (u < -20) regimes
    eps = 1e-6
    for best_f in (-5.0, float(y.max()), float(y.max()) + 3.0, float(y.max()) + 25.0):
        _, dv = gp_np.log_ei(gp, Xs, best_f, grad=True)
        fd = np.zeros_like(dv)
        for j in range(3):
            Xp = Xs.copy(); Xp[:, j] += eps
            Xm = Xs.copy(); Xm[:, j] -= eps
            fd[:, j] = (gp_np.log_ei(gp, Xp, best_f) - gp_np.log_ei(gp, Xm, best_f)) / (2.0 * eps)
        rel = np.max(np.abs(dv - fd) / np.maximum(np.abs(fd), 1e-6))
        assert rel < 1e-4, f"best_f={best_f}: max rel grad err {rel}"

    # Propose LogEI returns finite point in [0, 1]^3
    x_prop, v_prop = gp_np.propose_log_ei(gp, float(y.max()), restarts=4, raw=64, rng=rng)
    assert x_prop.shape == (3,) and (x_prop >= 0).all() and (x_prop <= 1).all() and np.isfinite(v_prop)

    # Yeo-Johnson transform: strictly order-reversing in y_min & preserves Gaussian curvature
    y_g = rng.standard_normal(40)
    z_g = gp_np.yeo_johnson_standardize(y_g)
    assert np.corrcoef(-y_g, z_g)[0, 1] > 0.97
    y_h = np.exp(rng.uniform(0, 15, size=40))
    z_h = gp_np.yeo_johnson_standardize(y_h)
    assert np.all(np.diff(z_h[np.argsort(y_h)]) <= 1e-9)

    # Hvarfner MAP fit (clean & noisy)
    ls, var, nv, ok = gp_np.fit_map(X, y, "m52", (0.02, 4.0), (0.05, 20.0), fit_noise=True, hvarfner_prior=True)
    assert ok and ls.shape == (3,) and np.isfinite(ls).all() and var > 0 and nv > 0


def test_long_search_agrees_with_itself_and_short_search_is_unchanged():
    """The old setting must give the runs of the v3 and v4 corpora; the new one must depend less on its random numbers."""
    import inspect

    from datagen.optimizers import SEARCH, gp_ucb
    assert SEARCH["short"] == (8, 256) and inspect.signature(gp_ucb).parameters["search"].default == "short"
    agree = {"short": [], "long": []}
    for i in range(12):
        f = Function("gp", 100_000 + i)
        X = run("GP", f, 0)[:18]
        for s in agree:
            p = [gp_ucb(f"rep{m}", f, X, stop=19, search=s)[18] for m in range(4)]
            agree[s] += [np.abs(p[a] - p[b]).max() <= 0.01 for a in range(4) for b in range(a)]
    assert np.mean(agree["long"]) > max(0.8, np.mean(agree["short"]))
