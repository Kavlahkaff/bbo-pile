"""Unit and end-to-end smoke tests for the Stage-1 continuous landscapes, teachers, and Probe P7 suite."""
import json

import numpy as np
import pytest

from probe.analyze_probes import _compute_xseed_vbs_sbs, main as analyze_main
from probe.landscapes import (
    ELA_FEATURE_NAMES,
    PROBE_P7_BAL_FAMILIES,
    PROBE_P7_GEN_FAMILIES,
    STAGE1_FAMILIES,
    ProbeFunction,
    extract_ela_features,
)
from probe.optimizers import (
    PROBE_P7_BAL_OPTS,
    PROBE_P7_GEN_OPTS,
    STAGE1_OPTS,
    has_bobyqa,
    initial_design,
    run_optimizer,
)
from probe.plots import main as plots_main
from probe.run_probe import _evaluate_fn, check_required_deps, main as run_probe_main, repair_shard


@pytest.mark.parametrize("fam", STAGE1_FAMILIES)
def test_stage1_landscapes_2d_4d_and_ela(fam):
    rng = np.random.default_rng(7)
    for dim in (2, 4):
        fn = ProbeFunction(fam, 200_010, dim=dim)
        X = fn.sample_uniform(24, rng)
        yc = fn.eval_clean(X)
        assert yc.shape == (24,) and np.isfinite(yc).all()
        assert fn.lo < fn.hi and fn.iqr > 0
        lr = fn.log_regret(yc)
        assert lr.shape == (24,) and np.isfinite(lr).all()
        feats = extract_ela_features(X, yc)
        assert len(feats) == len(ELA_FEATURE_NAMES) and all(np.isfinite(v) for v in feats)


@pytest.mark.parametrize(
    "fam",
    ["curved_tube_gen", "aniso_smooth_basin_gen", "polyhedral_ridge_gen", "asym_cusp_funnel_gen"],
)
def test_p7_new_local_search_generators_exact_min_and_multi_d(fam):
    """All 4 new BOBYQA/NM generators have exact global min lo == 0.0 and finite values across d in {2, 4, 6}."""
    for dim in (2, 4, 6):
        fn = ProbeFunction(fam, 200_123, dim=dim)
        assert fn.lo == 0.0 and fn.hi > 0.0 and fn.iqr > 0.0
        X = fn.sample_uniform(64, np.random.default_rng(dim))
        vals = fn.eval_clean(X)
        assert vals.shape == (64,) and np.isfinite(vals).all() and (vals >= 0.0).all()
        if fam == "curved_tube_gen":
            c = fn._curved_tube[1]
        elif fam == "aniso_smooth_basin_gen":
            c = fn._aniso_basin[1]
        elif fam == "polyhedral_ridge_gen":
            c = fn._poly_ridge[1]
        else:
            c = fn._asym_cusp[1]
        assert float(fn.eval_clean(c[None])[0]) == pytest.approx(0.0, abs=1e-12)


def test_bbob_and_high_dim_rff():
    pytest.importorskip("ioh")
    for dim in (2, 4, 6):
        fn = ProbeFunction("bbob_f15", 200_002, dim=dim)
        X = fn.sample_uniform(8, np.random.default_rng(1))
        yc = fn.eval_clean(X)
        assert yc.shape == (8,) and np.isfinite(yc).all() and (yc >= 0.0).all()

    # Verify distinct BBOB instances without wrap
    f1 = ProbeFunction("bbob_f10", 0, dim=2)
    f501 = ProbeFunction("bbob_f10", 500, dim=2)
    assert f1.spec["inst"] == 1 and f501.spec["inst"] == 501
    X_chk = np.array([[0.25, 0.75], [0.6, 0.3]])
    assert not np.allclose(f1.eval_clean(X_chk), f501.eval_clean(X_chk))

    fn_rff = ProbeFunction("gp_rff", 200_003, dim=6)
    X6 = fn_rff.sample_uniform(10, np.random.default_rng(2))
    assert np.isfinite(fn_rff.eval_clean(X6)).all()


def test_noise_modes_and_scoring():
    for mode, sig in [("homoscedastic", 0.05), ("hetero", 0.10)]:
        fn = ProbeFunction("valley_gen", 200_004, dim=2, noise_mode=mode, noise_sigma=sig)
        X = fn.sample_uniform(20, np.random.default_rng(3))
        yo, yc = fn.eval_noisy(X, np.random.default_rng(4))
        assert yo.shape == yc.shape == (20,)
        assert np.isfinite(yo).all() and not np.allclose(yo, yc)

    fn_noisy = ProbeFunction("valley_gen", 300_200, dim=2, noise_mode="homoscedastic", noise_sigma=0.10)
    lines_n = _evaluate_fn(fn_noisy, {"job_id": "j", "probe": "P7_gen", "budget": 30, "snap_grid": True, "seeds": 2, "opts": ["GP_NOISY_LOGEI"]})
    recs_n = [json.loads(l) for l in lines_n]
    assert all(r["mean_lr"] >= r["oracle_mean_lr"] - 1e-5 for r in recs_n)


@pytest.mark.parametrize(
    "opt",
    ["GP_YJ_LOGEI", "GP_LOGEI", "GP_NOISY_LOGEI", "TURBO", "BOBYQA", "BOBYQA_1E4", "NM", "RS"],
)
def test_stage1_optimizers_continuous_and_deterministic(opt):
    if opt in ("BOBYQA", "BOBYQA_1E4") and not has_bobyqa():
        pytest.skip("Py-BOBYQA not installed")
    noisy = opt == "GP_NOISY_LOGEI"
    fn = ProbeFunction("periodic_gen", 200_006, dim=3, noise_mode="homoscedastic" if noisy else "none",
                       noise_sigma=0.05 if noisy else 0.0)
    X0 = initial_design(fn, seed=0, snap_grid=True)
    X1, yo1, yc1, ms1 = run_optimizer(opt, fn, X0, budget=20, seed=0, snap_grid=True)
    X2, yo2, yc2, _ = run_optimizer(opt, fn, X0, budget=20, seed=0, snap_grid=True)
    assert X1.shape == (20, 3) and np.isfinite(X1).all() and np.isfinite(yc1).all()
    assert ms1 >= 0.0
    assert np.allclose(X1, X2) and np.allclose(yc1, yc2)
    assert np.allclose(X1 * 999.0, np.rint(X1 * 999.0), atol=1e-7)


def test_gp_output_warp_no_flat_minimum():
    from scipy.stats import qmc

    pts = qmc.Sobol(4, scramble=True, seed=np.random.default_rng(0)).random_base2(11)
    for i in range(15):
        fn = ProbeFunction("gp_output_warp", 300_300 + i, dim=4)
        vals = fn.eval_clean(pts)
        tie_frac = float(np.mean(vals <= vals.min() + 1e-12 * max(fn.iqr, 1e-9)))
        assert tie_frac < 0.002, f"Flat minimum plateau detected on gp_output_warp-{i}: {tie_frac}"


def test_repair_shard(tmp_path):
    p = tmp_path / "probe_P7_gen_00000.jsonl"
    p.write_text(
        json.dumps({"job_id": "j1", "v": 1}) + "\n"
        + json.dumps({"job_id": "j1", "v": 2}) + "\n"
        + json.dumps({"job_id": "j2", "v": 1}) + "\n"
        + '{"job_id": "j3", "broken'
    )
    done = repair_shard(p, {"j1": 2, "j2": 2, "j3": 2})
    assert done == {"j1"}
    lines = p.read_text().splitlines()
    assert len(lines) == 2 and all(json.loads(l)["job_id"] == "j1" for l in lines)


def test_p7_xseed_vbs_zero_winners_curse():
    """4 identical optimizers + pure Gaussian noise must yield ~0 cross-seed VBS gain."""
    import pandas as pd

    rng = np.random.default_rng(42)
    n_fn = 400
    fids = [f"f-{i}" for i in range(n_fn)]
    opts = ["O1", "O2", "O3", "O4"]
    P_sel = pd.DataFrame(rng.normal(0.0, 0.3 / np.sqrt(3), size=(n_fn, 4)), index=fids, columns=opts)
    P_eval = pd.DataFrame(rng.normal(0.0, 0.3 / np.sqrt(3), size=(n_fn, 4)), index=fids, columns=opts)
    res = _compute_xseed_vbs_sbs(P_sel, P_eval, "null_test", max_k=4)
    row4 = res[res["K"] == 4].iloc[0]
    assert abs(row4["VBS_gain_over_SBS"]) < 0.03
    assert row4["insample_VBS_mean_lr"] < -0.10


def test_local_min_frac_and_strict_deps(monkeypatch):
    pytest.importorskip("ioh")
    from scipy.stats import qmc

    pts = qmc.Sobol(2, scramble=True, seed=np.random.default_rng(1)).random_base2(8)
    idx_lm = ELA_FEATURE_NAMES.index("local_min_frac")
    lm_f01 = np.mean([extract_ela_features(pts, ProbeFunction("bbob_f01", i, dim=2).eval_clean(pts))[idx_lm] for i in range(6)])
    lm_f15 = np.mean([extract_ela_features(pts, ProbeFunction("bbob_f15", i, dim=2).eval_clean(pts))[idx_lm] for i in range(6)])
    assert lm_f01 < 0.08 and lm_f15 > 1.8 * lm_f01, (lm_f01, lm_f15)

    assert set(STAGE1_OPTS) <= set(PROBE_P7_GEN_OPTS) and set(PROBE_P7_BAL_OPTS) == set(STAGE1_OPTS)
    assert set(PROBE_P7_GEN_FAMILIES) <= set(PROBE_P7_BAL_FAMILIES)

    monkeypatch.setattr("probe.run_probe.get_backend_info", lambda: {"ioh": "missing", "bobyqa": "missing"})
    with pytest.raises(RuntimeError):
        check_required_deps("P7_gen", strict=True)


def test_records_allow_regret_recomputation():
    """mean_lr / final_lr must follow exactly from the stored raw steps, with and without noise."""
    for sigma in (0.0, 0.10):
        fn = ProbeFunction("valley_gen", 300_210, dim=2, noise_mode="homoscedastic" if sigma else "none", noise_sigma=sigma)
        job = {"job_id": "j", "probe": "P7_gen", "budget": 30, "snap_grid": True, "seeds": 2, "opts": ["NM", "RS"]}
        for r in map(json.loads, _evaluate_fn(fn, job)):
            t, v = np.array([s[0] for s in r["rec_steps"]]), np.array([s[1] for s in r["rec_steps"]])
            full = v[np.searchsorted(t, np.arange(30), side="right") - 1]
            lr = np.log10(np.maximum((full - r["lo"]) / (r["hi"] - r["lo"]), 0.0) + 1e-8)
            assert abs(lr.mean() - r["mean_lr"]) < 1e-4 and abs(lr[-1] - r["final_lr"]) < 1e-4
            assert r["below_lo"] == (r["y_clean_min"] < r["lo"] - 1e-12)


def test_end_to_end_probe_p7_smoke(tmp_path):
    for p in ("P7_gen", "P7_bal"):
        run_probe_main(["--probe", p, "--out", str(tmp_path), "--task", "0", "--n_tasks", "1", "--workers", "1", "--smoke"])
    report_dir = tmp_path / "report"
    analyze_main(["--in_dir", str(tmp_path), "--out_dir", str(report_dir)])
    plots_main(["--report_dir", str(report_dir)])
    assert (report_dir / "summary_report_P7.md").exists()
    for fname in (
        "dominance_P7_gen.csv",
        "portfolio_P7_vbs_sbs.csv",
        "label_stability_P7.csv",
        "rf_selector_baseline_P7.csv",
    ):
        assert (report_dir / fname).exists(), f"missing {fname}"
    assert (report_dir / "plots" / "p7_new_gen_dominance.png").exists()
    assert (report_dir / "plots" / "p7_rebalanced_vbs_stability.png").exists()
