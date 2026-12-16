"""Unit and end-to-end smoke tests for the isolated Barnard dataset-expansion probe suite."""
import json

import numpy as np
import pytest

from probe.analyze_probes import _compute_xseed_vbs_sbs, main as analyze_main
from probe.landscapes import (
    ELA_FEATURE_NAMES,
    MIXED_FAMILIES,
    PROCEDURAL_V2_FAMILIES,
    SYNTH_CONTINUOUS_FAMILIES,
    ProbeFunction,
    extract_ela_features,
)
from probe.optimizers import (
    PROBE_D_OPTS, PROBE_P2_OPTS, PROBE_P3_OPTS, PROBE_P4_OPTS, PROBE_P5_OPTS, PROBE_P6_OPTS,
    has_bobyqa, initial_design, run_optimizer,
)
from probe.plots import main as plots_main
from probe.run_probe import _evaluate_fn, check_required_deps, main as run_probe_main, repair_shard


@pytest.mark.parametrize("fam", SYNTH_CONTINUOUS_FAMILIES)
def test_continuous_landscapes_2d_and_4d(fam):
    for dim in (2, 4):
        fn = ProbeFunction(fam, 200_001, dim=dim)
        rng = np.random.default_rng(0)
        X = fn.sample_uniform(16, rng)
        yc = fn.eval_clean(X)
        assert yc.shape == (16,) and np.isfinite(yc).all()
        assert fn.lo < fn.hi and fn.iqr > 0
        lr = fn.log_regret(yc)
        assert lr.shape == (16,) and np.isfinite(lr).all()


def test_bbob_and_high_dim_rff():
    pytest.importorskip("ioh")
    for dim in (2, 6, 12):
        fn = ProbeFunction("bbob_f15", 200_002, dim=dim)
        X = fn.sample_uniform(8, np.random.default_rng(1))
        yc = fn.eval_clean(X)
        assert yc.shape == (8,) and np.isfinite(yc).all() and (yc >= 0.0).all()

    # Verify the artificial 500-instance wrap is gone: i=0 (inst=1) and i=500 (inst=501) differ
    f1 = ProbeFunction("bbob_f10", 0, dim=2)
    f501 = ProbeFunction("bbob_f10", 500, dim=2)
    assert f1.spec["inst"] == 1 and f501.spec["inst"] == 501
    X_chk = np.array([[0.25, 0.75], [0.6, 0.3]])
    assert not np.allclose(f1.eval_clean(X_chk), f501.eval_clean(X_chk))

    fn_rff = ProbeFunction("gp_rff", 200_003, dim=8)
    X8 = fn_rff.sample_uniform(10, np.random.default_rng(2))
    assert np.isfinite(fn_rff.eval_clean(X8)).all()


@pytest.mark.parametrize("fam", PROCEDURAL_V2_FAMILIES)
def test_procedural_v2_and_ela(fam):
    rng = np.random.default_rng(7)
    fn = ProbeFunction(fam, 200_010, dim=4)
    X = fn.sample_uniform(24, rng)
    yc = fn.eval_clean(X)
    assert yc.shape == (24,) and np.isfinite(yc).all() and fn.lo < fn.hi and fn.iqr > 0
    feats = extract_ela_features(X, yc)
    assert len(feats) == len(ELA_FEATURE_NAMES) and all(np.isfinite(v) for v in feats)


def test_noise_modes():
    for mode, sig in [("homoscedastic", 0.05), ("hetero", 0.10)]:
        fn = ProbeFunction("rosen", 200_004, dim=2, noise_mode=mode, noise_sigma=sig)
        X = fn.sample_uniform(20, np.random.default_rng(3))
        yo, yc = fn.eval_noisy(X, np.random.default_rng(4))
        assert yo.shape == yc.shape == (20,)
        assert np.isfinite(yo).all() and not np.allclose(yo, yc)


@pytest.mark.parametrize("fam", MIXED_FAMILIES)
def test_mixed_landscapes(fam):
    fn = ProbeFunction(fam, 200_005)
    assert fn.is_mixed and fn.dim == len(fn.var_specs)
    X = fn.sample_uniform(16, np.random.default_rng(5))
    yc = fn.eval_clean(X)
    assert yc.shape == (16,) and np.isfinite(yc).all()
    assert fn.lo < fn.hi


@pytest.mark.parametrize(
    "opt",
    [
        "GP_UCB", "GP_WARP", "GP_EI", "GP_LOGEI", "GP_LOGEI_FLAT", "GP_YJ_LOGEI",
        "GP_RANK_LOGEI", "GP_NOISY", "GP_NOISY_LOGEI", "TURBO", "BOBYQA", "BOBYQA_1E4",
        "NM", "POWELL", "LBFGS_FD", "CMA", "DE", "CQR", "RF_BO", "TPE", "REA", "RS",
    ],
)
def test_all_optimizers_continuous_and_deterministic(opt):
    if opt in ("BOBYQA", "BOBYQA_1E4") and not has_bobyqa():
        pytest.skip("Py-BOBYQA not installed")
    noisy = opt in ("GP_NOISY", "GP_NOISY_LOGEI")
    fn = ProbeFunction("rastrigin_rot", 200_006, dim=3, noise_mode="homoscedastic" if noisy else "none",
                       noise_sigma=0.05 if noisy else 0.0)
    X0 = initial_design(fn, seed=0, snap_grid=True)
    X1, yo1, yc1, ms1 = run_optimizer(opt, fn, X0, budget=20, seed=0, snap_grid=True)
    X2, yo2, yc2, _ = run_optimizer(opt, fn, X0, budget=20, seed=0, snap_grid=True)
    assert X1.shape == (20, 3) and np.isfinite(X1).all() and np.isfinite(yc1).all()
    assert ms1 >= 0.0
    assert np.allclose(X1, X2) and np.allclose(yc1, yc2)
    # Verify Q=1000 grid snapping
    assert np.allclose(X1 * 999.0, np.rint(X1 * 999.0), atol=1e-7)


@pytest.mark.parametrize("opt", PROBE_D_OPTS)
def test_mixed_optimizers(opt):
    fn = ProbeFunction("mixed_hpo_tree", 200_007)
    X0 = initial_design(fn, seed=0, snap_grid=True)
    X, yo, yc, _ = run_optimizer(opt, fn, X0, budget=20, seed=0, snap_grid=True)
    assert X.shape == (20, fn.dim) and np.isfinite(yc).all()


def test_repair_shard(tmp_path):
    p = tmp_path / "probe_A_00000.jsonl"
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


def test_end_to_end_smoke_and_analysis(tmp_path):
    for p in ("A", "B", "C", "D", "snap"):
        run_probe_main(["--probe", p, "--out", str(tmp_path), "--task", "0", "--n_tasks", "1", "--workers", "1", "--smoke"])
    report_dir = tmp_path / "report"
    analyze_main(["--in_dir", str(tmp_path), "--out_dir", str(report_dir)])
    plots_main(["--report_dir", str(report_dir)])
    assert (report_dir / "summary_report.md").exists()
    for fname in (
        "dominance_probeA.csv", "phase_transitions_probeB.csv", "noise_crossover_probeC.csv",
        "mixed_probeD.csv", "portfolio_vbs_sbs.csv", "snapping_audit.csv", "cost_and_tokens.csv",
    ):
        assert (report_dir / fname).exists(), f"missing {fname}"
    plots = list((report_dir / "plots").glob("*.png"))
    assert len(plots) >= 4


def test_end_to_end_probe_v2_p1_to_p6_smoke(tmp_path):
    for p in ("P1", "P2", "P3", "P4", "P5", "P6"):
        run_probe_main(["--probe", p, "--out", str(tmp_path), "--task", "0", "--n_tasks", "1", "--workers", "1", "--smoke"])
    report_dir = tmp_path / "report"
    analyze_main(["--in_dir", str(tmp_path), "--out_dir", str(report_dir)])
    plots_main(["--report_dir", str(report_dir)])
    assert (report_dir / "summary_report_v2.md").exists()
    for fname in (
        "dominance_P1_bbob24.csv",
        "P1_gp_vs_local_metrics.csv",
        "P1_subgroups.csv",
        "generators_P2_dominance.csv",
        "scaling_P3.csv",
        "hvarfner_ablation_P3.csv",
        "noise_P4.csv",
        "portfolio_P5_vbs_sbs.csv",
        "label_stability_P5.csv",
        "rf_selector_baseline_P5.csv",
        "cost_snap_P6.csv",
    ):
        assert (report_dir / fname).exists(), f"missing {fname}"
    import pandas as pd

    # Item 14: P1 main table has strictly 1 row per (dim, family) (gp is NOT split 4x)
    p1_df = pd.read_csv(report_dir / "P1_gp_vs_local_metrics.csv")
    assert len(p1_df) == len(p1_df.drop_duplicates(subset=["dim", "family"]))

    # Item 1 & 12: P5 selector table scores closed-loop regret ONLY at t=n_init with consistent global_SBS
    rf_df = pd.read_csv(report_dir / "rf_selector_baseline_P5.csv")
    assert set(rf_df["stage"]) == {"t=n_init"}
    for col in ("global_SBS_mean_lr", "portfolio_SBS_mean_lr", "xseed_VBS_mean_lr", "diag_bal_acc_t15"):
        assert col in rf_df.columns

    # Item 9: P2 coverage includes explicit leakage_warning column
    cov_path = report_dir / "generators_P2_ela_coverage.csv"
    if cov_path.exists():
        cov_df = pd.read_csv(cov_path)
        assert "leakage_warning" in cov_df.columns

    plots = list((report_dir / "plots").glob("p*.png"))
    assert len(plots) >= 4


def test_p5_xseed_vbs_zero_winners_curse():
    """Item 2: 4 identical optimizers + pure Gaussian noise (sd=0.3) must yield ~0 cross-seed VBS gain."""
    import pandas as pd

    rng = np.random.default_rng(42)
    n_fn = 400
    fids = [f"f-{i}" for i in range(n_fn)]
    opts = ["O1", "O2", "O3", "O4"]
    P_sel = pd.DataFrame(rng.normal(0.0, 0.3 / np.sqrt(3), size=(n_fn, 4)), index=fids, columns=opts)
    P_eval = pd.DataFrame(rng.normal(0.0, 0.3 / np.sqrt(3), size=(n_fn, 4)), index=fids, columns=opts)
    res = _compute_xseed_vbs_sbs(P_sel, P_eval, "null_test", max_k=4)
    row4 = res[res["K"] == 4].iloc[0]
    assert abs(row4["VBS_gain_over_SBS"]) < 0.03, f"Winner's curse leaked into xseed VBS: {row4['VBS_gain_over_SBS']}"
    # Confirm percentage doesn't blow up to +-1e9 when VBS gain <= 0
    if row4["VBS_gain_over_SBS"] <= 1e-4:
        assert np.isnan(row4["pct_of_full_VBS_gain"]) or abs(row4["pct_of_full_VBS_gain"]) < 1e4
    # Confirm naive in-sample VBS would indeed have shown a large positive fake gain
    assert row4["insample_VBS_mean_lr"] < -0.10


def test_noisy_scoring_and_tie_safe_mismatch():
    """Item 3: noisy scoring uses observed incumbent rec_clean, and clean ties give 0 incumbent_mismatch."""
    fn_noisy = ProbeFunction("valley_gen", 300_200, dim=2, noise_mode="homoscedastic", noise_sigma=0.10)
    lines_n = _evaluate_fn(fn_noisy, {"job_id": "j", "probe": "P4", "budget": 30, "snap_grid": True, "seeds": 2, "opts": ["GP_NOISY_LOGEI"]})
    recs_n = [json.loads(l) for l in lines_n]
    assert all(r["mean_lr"] >= r["oracle_mean_lr"] - 1e-5 for r in recs_n)

    # Clean tree_surrogate has many ties -> tie-safe incumbent_mismatch must be exactly 0.0
    fn_tree = ProbeFunction("tree_surrogate", 300_201, dim=2, noise_mode="none", noise_sigma=0.0)
    lines_t = _evaluate_fn(fn_tree, {"job_id": "j2", "probe": "P4", "budget": 30, "snap_grid": True, "seeds": 2, "opts": ["RS"]})
    recs_t = [json.loads(l) for l in lines_t]
    assert all(r["incumbent_mismatch"] == 0.0 for r in recs_t)


def test_gp_output_warp_no_flat_minimum():
    """Item 4: unclipped gp_output_warp has no flat minimum plateau in 4D."""
    from scipy.stats import qmc

    pts = qmc.Sobol(4, scramble=True, seed=np.random.default_rng(0)).random_base2(11)  # 2048 pts
    for i in range(25):
        fn = ProbeFunction("gp_output_warp", 300_300 + i, dim=4)
        vals = fn.eval_clean(pts)
        tie_frac = float(np.mean(vals <= vals.min() + 1e-12 * max(fn.iqr, 1e-9)))
        assert tie_frac < 0.002, f"Flat minimum plateau detected on gp_output_warp-{i}: {tie_frac}"


def test_turbo_restarts_away_from_collapsed_center():
    """Item 5: after TR collapse, TuRBO discards collapsed points and explores outside old center."""
    # Constant-except-tiny-dip function forces rapid TR collapse in 2D within 60 evals
    fn = ProbeFunction("step_quantized", 300_400, dim=2)
    X0 = initial_design(fn, seed=0)
    X, _, _, _ = run_optimizer("TURBO", fn, X0, budget=75, seed=0)
    # Points in the second half should span a broad region rather than staying locked within 0.02 of one point
    spread_late = float(np.max(np.linalg.norm(X[35:] - X[35], axis=1)))
    assert spread_late > 0.10, f"TuRBO stayed trapped after restart: spread_late={spread_late}"


def test_step_and_tree_tight_lo_4d():
    """Item 6: step_quantized (exact lo=0) and polished tree_surrogate have ~0% below_lo under POWELL in 4D."""
    for i in range(15):
        fn_s = ProbeFunction("step_quantized", 300_500 + i, dim=4)
        _, _, yc_s, _ = run_optimizer("POWELL", fn_s, initial_design(fn_s, 0), budget=40, seed=0)
        assert float(yc_s.min()) >= fn_s.lo - 1e-12

    below_tree = 0
    for i in range(15):
        fn_t = ProbeFunction("tree_surrogate", 300_500 + i, dim=4)
        _, _, yc_t, _ = run_optimizer("POWELL", fn_t, initial_design(fn_t, 0), budget=40, seed=0)
        if float(yc_t.min()) < fn_t.lo - 1e-12:
            below_tree += 1
    assert below_tree <= 1, f"tree_surrogate 4D POWELL below_lo too high: {below_tree}/15"


def test_local_min_frac_and_p5_opts_and_strict_deps(monkeypatch):
    """Items 10, 11, 15: local_min_frac separates unimodal vs multimodal, P5 includes all opts, strict_deps fails loudly."""
    pytest.importorskip("ioh")
    from scipy.stats import qmc

    pts = qmc.Sobol(2, scramble=True, seed=np.random.default_rng(1)).random_base2(8)
    idx_lm = ELA_FEATURE_NAMES.index("local_min_frac")
    lm_f01 = np.mean([extract_ela_features(pts, ProbeFunction("bbob_f01", i, dim=2).eval_clean(pts))[idx_lm] for i in range(6)])
    lm_f15 = np.mean([extract_ela_features(pts, ProbeFunction("bbob_f15", i, dim=2).eval_clean(pts))[idx_lm] for i in range(6)])
    assert lm_f01 < 0.08 and lm_f15 > 1.8 * lm_f01, (lm_f01, lm_f15)

    # Item 11: P5 does not prematurely exclude GP_RANK_LOGEI, CMA, or DE
    assert {"GP_RANK_LOGEI", "CMA", "DE"}.issubset(set(PROBE_P5_OPTS))

    # Item 15: strict_deps raises RuntimeError if any required backend is missing/fallback
    monkeypatch.setattr("probe.run_probe.get_backend_info", lambda: {"ioh": "missing", "bobyqa": "missing", "cma": "numpy_fallback", "tpe": "numpy_fallback"})
    with pytest.raises(RuntimeError):
        check_required_deps("P1", strict=True)


def test_probe_portfolios_cover_p5_candidates():
    """Whatever P5 selects must also have generator (P2), scaling (P3), noise (P4) and snapping / cost (P6) data."""
    cand = set(PROBE_P5_OPTS) - {"RS"}
    for name, opts in (("P2", PROBE_P2_OPTS), ("P3", PROBE_P3_OPTS), ("P4", PROBE_P4_OPTS), ("P6", PROBE_P6_OPTS)):
        assert cand <= set(opts), f"{name} lacks {sorted(cand - set(opts))}"
        assert len(opts) == len(set(opts))


@pytest.mark.parametrize("fam", ["gp_rff", "gp_additive", "gp_nonstat"])
def test_gp_family_lo_is_tight_4d(fam):
    """An independent local search from fresh points must not get more than 2% of the range below lo."""
    from scipy.optimize import minimize
    from scipy.stats import qmc

    for i in range(6):
        fn = ProbeFunction(fam, 310_000 + i, dim=4)
        pts = qmc.Sobol(4, scramble=True, seed=np.random.default_rng(99)).random_base2(14)
        vals = fn.eval_clean(pts)
        best = min(
            minimize(lambda x: float(fn.eval_clean(x[None])[0]), pts[k], method="L-BFGS-B", bounds=[(0.0, 1.0)] * 4).fun
            for k in np.argsort(vals)[:20]
        )
        assert fn.lo - best <= 0.02 * (fn.hi - fn.lo), (fam, i, fn.lo, best)


def test_records_allow_regret_recomputation():
    """mean_lr / final_lr must follow exactly from the stored raw steps, with and without noise."""
    for sigma in (0.0, 0.10):
        fn = ProbeFunction("valley_gen", 300_210, dim=2, noise_mode="homoscedastic" if sigma else "none", noise_sigma=sigma)
        job = {"job_id": "j", "probe": "P4", "budget": 30, "snap_grid": True, "seeds": 2, "opts": ["NM", "RS"]}
        for r in map(json.loads, _evaluate_fn(fn, job)):
            t, v = np.array([s[0] for s in r["rec_steps"]]), np.array([s[1] for s in r["rec_steps"]])
            full = v[np.searchsorted(t, np.arange(30), side="right") - 1]
            lr = np.log10(np.maximum((full - r["lo"]) / (r["hi"] - r["lo"]), 0.0) + 1e-8)
            assert abs(lr.mean() - r["mean_lr"]) < 1e-4 and abs(lr[-1] - r["final_lr"]) < 1e-4
            assert r["below_lo"] == (r["y_clean_min"] < r["lo"] - 1e-12)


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
        # Evaluate at the exact planted center c -> must equal 0.0
        if fam == "curved_tube_gen":
            c = fn._curved_tube[1]
        elif fam == "aniso_smooth_basin_gen":
            c = fn._aniso_basin[1]
        elif fam == "polyhedral_ridge_gen":
            c = fn._poly_ridge[1]
        else:
            c = fn._asym_cusp[1]
        assert float(fn.eval_clean(c[None])[0]) == pytest.approx(0.0, abs=1e-12)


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
