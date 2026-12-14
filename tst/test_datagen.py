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
