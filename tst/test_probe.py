"""Unit and end-to-end smoke tests for the isolated Barnard dataset-expansion probe suite."""
import json

import numpy as np
import pytest

from probe.analyze_probes import main as analyze_main
from probe.landscapes import MIXED_FAMILIES, SYNTH_CONTINUOUS_FAMILIES, ProbeFunction
from probe.optimizers import PROBE_D_OPTS, initial_design, run_optimizer
from probe.plots import main as plots_main
from probe.run_probe import main as run_probe_main, repair_shard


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

    fn_rff = ProbeFunction("gp_rff", 200_003, dim=8)
    X8 = fn_rff.sample_uniform(10, np.random.default_rng(2))
    assert np.isfinite(fn_rff.eval_clean(X8)).all()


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
    ["GP_UCB", "GP_WARP", "GP_EI", "GP_NOISY", "TURBO", "NM", "POWELL", "LBFGS_FD", "CMA", "DE", "CQR", "RF_BO", "TPE", "REA", "RS"],
)
def test_all_optimizers_continuous_and_deterministic(opt):
    fn = ProbeFunction("rastrigin_rot", 200_006, dim=3, noise_mode="homoscedastic" if opt == "GP_NOISY" else "none",
                       noise_sigma=0.05 if opt == "GP_NOISY" else 0.0)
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
