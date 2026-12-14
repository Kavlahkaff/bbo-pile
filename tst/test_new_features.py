"""Tests for Tier 1–3 features that do not require syne_tune or litgpt."""
import numpy as np
import pytest

from datagen.functions import FAMILIES, FAMILIES_V3, HELD_OUT
from datagen.generate import BASE, N_TEST, N_VAL


def test_mask_targets_alignment():
    torch = pytest.importorskip("torch")
    # Extract mask_targets without importing lightning/litgpt at module top level
    import ast
    from pathlib import Path
    src = Path("open_optformer/training/pretrain.py").read_text()
    tree = ast.parse(src)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "mask_targets")
    ns = {"torch": torch, "Optional": __import__("typing").Optional}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<pretrain>", "exec"), ns)
    mask_targets = ns["mask_targets"]

    # seq = [10, 11, 12, INIT(99), k0(42), comma(5), k1(77), PAD(2), PAD(2)]
    seq = torch.tensor([
        [10, 11, 12, 99, 42, 5, 77, 2, 2],
        [10, 99, 88, 5, 33, 2, 2, 2, 2],
    ])
    inp, tgt = seq[:, :-1], seq[:, 1:]
    masked = mask_targets(inp, tgt, pad_token_id=2, mask_until_id=99)
    # Row 0: INIT is at inp[3], so tgt[3] = 42 (k0) must be first unmasked; tgt[0..2] = -100; tgt[6..7] (PAD=2) = -100
    assert masked[0].tolist() == [-100, -100, -100, 42, 5, 77, -100, -100]
    # Row 1: INIT is at inp[1], so tgt[1] = 88 (k0) must be first unmasked
    assert masked[1].tolist() == [-100, 88, 5, 33, -100, -100, -100, -100]


def test_instance_winners_per_fid():
    # Verify per-fid winner logic directly
    from collections import defaultdict

    def instance_winners(records):
        by = defaultdict(lambda: defaultdict(list))
        for t in records:
            if t["opt"] in ("GP", "NM"):
                by[t["fid"]][t["opt"]].append(float(np.mean(t["lr"])))
        return {fid: ("GP" if np.mean(o["GP"]) < np.mean(o["NM"]) else "NM") for fid, o in by.items()}

    recs = [
        {"fid": "gp-1", "opt": "GP", "lr": [-2.0, -2.2]},
        {"fid": "gp-1", "opt": "NM", "lr": [-1.0, -1.2]},
        {"fid": "gp-2", "opt": "GP", "lr": [-1.1, -1.1]},
        {"fid": "gp-2", "opt": "NM", "lr": [-2.5, -2.5]},  # NM wins on this GP instance
    ]
    w = instance_winners(recs)
    assert w == {"gp-1": "GP", "gp-2": "NM"}


def test_val_split_disjoint_from_test_and_excludes_held_out():
    import ast
    from pathlib import Path
    src = Path("evaluation/rollout.py").read_text()
    tree = ast.parse(src)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "split_functions")
    cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Student")
    temp_at_node = next(n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "temp_at")
    ns = {"BASE": BASE, "N_TEST": N_TEST, "N_VAL": N_VAL, "HELD_OUT": HELD_OUT}
    exec(compile(ast.Module(body=[fn_node, temp_at_node], type_ignores=[]), "<rollout>", "exec"), ns)
    split_functions, temp_at = ns["split_functions"], ns["temp_at"]

    test_fns = split_functions("test", 10, FAMILIES)
    val_fns = split_functions("val", 10, FAMILIES)
    assert len(test_fns) == 10 * len(FAMILIES)
    assert len(val_fns) == 10 * (len(FAMILIES) - len(HELD_OUT))
    assert all(fam not in HELD_OUT for fam, _ in val_fns)
    assert not (set(test_fns) & set(val_fns))
    assert min(i for _, i in val_fns) == BASE + N_TEST
    assert max(i for _, i in val_fns) == BASE + N_TEST + 9

    # Scheduled temperature logic
    from types import SimpleNamespace
    s = SimpleNamespace(temperature=0.5, temp_first=1.0, temp_switch=2)
    assert [temp_at(s, k) for k in range(5)] == [1.0, 1.0, 0.5, 0.5, 0.5]
    s.temp_switch = 0
    assert [temp_at(s, k) for k in range(3)] == [0.5, 0.5, 0.5]


def test_generate_configs_with_masking(tmp_path):
    import yaml
    from types import SimpleNamespace
    from configs.generate_configs import generate_configs
    args = SimpleNamespace(
        base_path=str(tmp_path), version="selection_v1", tokenizer_version=None,
        dataset="ALL_BEST_log_noUNK_marker_clean", models=["qwen3_30M"], tokens=["2.4B"],
        lrs=["1e-3"], bsz=[48], seeds=[0], vocab_size=1047, max_seq_length=384,
        pad_token_id=2, mask_until_token="INIT", warmup=0.1, min_tokens_per_param=0,
        initial_checkpoint_dir=None, wandb_project=None, run_prefix="test_", out_dir=str(tmp_path / "cfg"),
    )
    generate_configs(args)
    cfgs = list((tmp_path / "cfg").glob("*.yaml"))
    assert len(cfgs) == 1
    c = yaml.safe_load(cfgs[0].read_text())
    assert c["train"]["max_seq_length"] == 384 and c["train"]["global_batch_size"] == 48
    assert c["data"]["init_args"]["pad_token_id"] == 2
    assert c["data"]["init_args"]["mask_until_token"] == "INIT"


def test_compare_warped_gp_smoke(tmp_path):
    from evaluation.compare_warped_gp import main
    out = tmp_path / "warped.txt"
    main(["--functions", "2", "--seeds", "1", "--families", "gp", "fourier", "--workers", "1", "--output", str(out)])
    txt = out.read_text()
    assert "GP_WARP" in txt and "NM_DEDUP" in txt and "fourier (HELD OUT)" in txt
