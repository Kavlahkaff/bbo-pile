"""End-to-end tests for the Stage-1 multi-dimensional data generation, export, and tokenization pipeline."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from datagen.check_stage1 import check_corpus
from datagen.generate_stage1 import (
    STAGE1_BASE,
    _run_unit,
    build_jobs,
    stage1_spec,
)
from evaluation.prompt import make_history
from generate_training_data import check_tokenizer, compile_traces
from open_optformer.history import MARKER
from probe.run_probe import repair_shard

REPO_ROOT = Path(__file__).resolve().parents[1]
SYMBOLS_STAGE1 = REPO_ROOT / "generate_training_data" / "tokenizer_symbols_stage1.txt"
VOCAB_STAGE1 = REPO_ROOT / "generate_training_data" / "vocab_size_stage1.txt"


def test_stage1_spec_and_disjoint_indices():
    spec = stage1_spec(smoke=False, seeds_train=2, seeds_eval=3)
    assert spec["stage1_base"] == STAGE1_BASE == 500_000
    assert spec["seeds_train"] == 2 and spec["seeds_eval"] == 3
    assert len(spec["proc_families"]) == 14
    assert [4, 100] in spec["bbob_extrap_slices"]
    assert spec["gp_search"] == "long"
    assert int(VOCAB_STAGE1.read_text().strip()) == 1048

    jobs = build_jobs(spec)
    by_split: dict[str, set[tuple[int, str, int]]] = {"train": set(), "val": set(), "test_id": set(), "test_bbob": set()}
    job_ids: set[str] = set()
    for j in jobs:
        assert j["job_id"] not in job_ids
        job_ids.add(j["job_id"])
        by_split[j["split"]].add((j["dim"], j["family"], j["i"]))

    assert len(by_split["train"]) == 14 * (8000 + 6000 + 4000)  # 252,000 unique train functions
    assert len(by_split["val"]) == 14 * 3 * 50                  # 2,100 val functions
    assert len(by_split["test_id"]) == 14 * 3 * 50              # 2,100 test_id functions
    assert not (by_split["train"] & by_split["val"])
    assert not (by_split["train"] & by_split["test_id"])
    assert not (by_split["val"] & by_split["test_id"])
    assert all(not fam.startswith("bbob_f") for _, fam, _ in by_split["train"] | by_split["val"] | by_split["test_id"])

    # Custom dims/opts/n_train filtering
    spec_2d = stage1_spec(dims=[2], opts=["GP_YJ_LOGEI", "BOBYQA", "NM", "RS"], n_train_scale={2: 100})
    assert spec_2d["train_slices"] == [[2, 50, 100]]
    assert spec_2d["eval_slices"] == [[2, 50]]
    assert spec_2d["tags"] == ["GP", "BOBYQA", "NM", "RS"]


@pytest.mark.parametrize("dim,budget,n_init", [(2, 50, 7), (4, 75, 11), (6, 100, 15)])
def test_prefix_lines_equal_inference_prompt_all_dims(dim, budget, n_init):
    rng = np.random.default_rng(100 + dim)
    k = rng.integers(0, 1000, size=(budget, dim)).tolist()
    # Make y strictly decreasing so full-line normalization differs from every prefix y[:m]
    y = (10.0 ** np.linspace(2.0, -5.0, budget)).tolist()
    rec = {
        "fid": f"gp_rff-d{dim}-530000",
        "family": "gp_rff",
        "dim": dim,
        "split": "train",
        "seed": 0,
        "opt": "BOBYQA",
        "n_init": n_init,
        "k": k,
        "y": y,
    }
    args = SimpleNamespace(marker=True, include_init_prefix=True, n_prefixes=2, seed=0)
    lines = compile_traces.lines_of(rec, args, winner="BOBYQA")
    # 2 tags (BOBYQA, BEST) x (1 full + 1 init prefix + 2 random prefixes) = 8 lines
    assert len(lines) == 8

    # Full lines are lines[0:2]; prefix lines are lines[2:]
    for full_line in lines[:2]:
        assert full_line.endswith("|")
        assert full_line.count("|") == budget

    for pref_line in lines[2:]:
        assert not pref_line.endswith("|")
        tag = pref_line.split("algorithm:")[1].split(",")[0]
        assert tag in ("BOBYQA", "BEST")
        m = pref_line.count("|")
        assert n_init <= m < budget
        expected_target = ",".join(str(v) for v in k[m])
        expected_line = make_history(tag, k[:m], y[:m], n_init, dim=dim).get_prompt() + expected_target
        assert pref_line == expected_line
        # Prefix y[:m] is online-normalized so best in prefix has token 0
        hist_part = pref_line.split("history:")[1].rsplit("|", 1)[0] + "|"
        assert "*0|" in hist_part
        # MARKER appears right after the n_init-th trial
        before_marker = pref_line.split(MARKER)[0]
        assert before_marker.count("|") == n_init and before_marker.endswith("|")

    # Val split emits full lines only (no prefixes)
    val_lines = compile_traces.lines_of({**rec, "split": "val"}, args, winner="BOBYQA")
    assert len(val_lines) == 2 and all(l.endswith("|") for l in val_lines)

    # noprefix emits full lines only on train too
    np_args = SimpleNamespace(marker=True, include_init_prefix=False, n_prefixes=0, seed=0)
    np_lines = compile_traces.lines_of(rec, np_args, winner="BOBYQA")
    assert len(np_lines) == 2 and all(l.endswith("|") for l in np_lines)


def test_full_budget_d6_fits_max_seq_length_1536(tmp_path):
    spm = pytest.importorskip("sentencepiece")
    rng = np.random.default_rng(7)
    sample_lines = []
    for i in range(200):
        dim, budget, n_init = [(2, 50, 10), (4, 75, 14), (6, 100, 18)][i % 3]
        tag = ["GP", "BOBYQA", "TURBO", "NM", "RS", "BEST"][i % 6]
        k = rng.integers(0, 1000, size=(budget, dim)).tolist()
        y = rng.uniform(0.0, 100.0, size=budget).tolist()
        sample_lines.append(make_history(tag, k, y, n_init=n_init, dim=dim).get_prompt())

    sample_file = tmp_path / "tok_sample.txt"
    sample_file.write_text("\n".join(sample_lines) + "\n")
    tok_dir = tmp_path / "tok"

    # Train via train_tokenizer.py with exact vocab_size_stage1.txt (1048)
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "generate_training_data" / "train_tokenizer.py"),
            "--input_files", str(sample_file),
            "--output_path", str(tok_dir),
            "--vocab_size", str(int(VOCAB_STAGE1.read_text().strip())),
            "--input_sentence_size", "200",
            "--extra_symbols", str(SYMBOLS_STAGE1),
        ],
        check=True,
        capture_output=True,
    )
    sp = spm.SentencePieceProcessor(model_file=str(tok_dir / "tokenizer.model"))
    assert sp.vocab_size() == 1048

    # Verify vocab_size=1049 fails hard
    res_1049 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "generate_training_data" / "train_tokenizer.py"),
            "--input_files", str(sample_file),
            "--output_path", str(tmp_path / "tok_bad"),
            "--vocab_size", "1049",
            "--input_sentence_size", "200",
            "--extra_symbols", str(SYMBOLS_STAGE1),
        ],
        capture_output=True,
        text=True,
    )
    assert res_1049.returncode != 0

    # Verify worst-case full budgets fit <= 1536
    for dim, budget, n_init, expected_max in [(2, 50, 10, 350), (4, 75, 14, 840), (6, 100, 18, 1536)]:
        k = rng.integers(0, 1000, size=(budget, dim)).tolist()
        y = rng.uniform(0.0, 100.0, size=budget).tolist()
        ids = sp.encode(make_history("BOBYQA", k, y, n_init=n_init, dim=dim).get_prompt())
        assert len(ids) <= expected_max
        assert len(ids) <= 1536
        assert sp.eos_id() not in ids


def test_end_to_end_stage1_pipeline(tmp_path):
    pytest.importorskip("sentencepiece")

    # Compact fast multi-D Stage-1 spec (all 3 dims, 2 proc families, 2 BBOB if ioh installed, 2 seeds, 2 shards)
    spec = stage1_spec(
        smoke=True,
        seeds_train=2,
        seeds_eval=2,
        n_train_scale={2: 2, 4: 2, 6: 2},
        n_eval=1,
        budget_override={2: 14, 4: 18, 6: 22},
    )
    spec["proc_families"] = ["gp_rff", "curved_tube_gen"]
    spec["bbob_families"] = spec["bbob_families"][:2]

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "corpus_spec.json").write_text(json.dumps({"spec": spec}, indent=2) + "\n")

    all_jobs = build_jobs(spec)
    n_tasks = 2
    for task in range(n_tasks):
        shard_jobs = all_jobs[task::n_tasks]
        shard_path = corpus_dir / f"traj_{task:05d}.jsonl"
        with open(shard_path, "w") as fh:
            for j in shard_jobs:
                _, lines = _run_unit(j)
                fh.write("\n".join(lines) + "\n")

    # 1. Test atomic repair_shard recovery on shard 0
    shard0 = corpus_dir / "traj_00000.jsonl"
    shard0_jobs = all_jobs[0::n_tasks]
    expected0 = {j["job_id"]: int(j["seeds"]) * len(j["opts"]) for j in shard0_jobs}
    orig_lines = shard0.read_text().splitlines()
    # Append 1 incomplete fake job line + 1 truncated JSON tail
    with open(shard0, "a") as fh:
        fh.write(json.dumps({"job_id": "incomplete_fake_job"}) + "\n")
        fh.write('{"job_id": "truncated_tail", "k": [1, 2')
    done = repair_shard(shard0, expected0)
    assert done == set(expected0.keys())
    assert len(shard0.read_text().splitlines()) == len(orig_lines)

    # 2. Validate corpus with check_stage1
    report = check_corpus(corpus_dir, spec=spec)
    assert report["ok"], f"check_corpus failed: {report['errors']}"
    assert report["bbob_leakage_count"] == 0
    for split in ("train", "val", "test_id"):
        for d in ("2", "4", "6"):
            info = report["split_summaries"][split][d]
            assert info["sbs_opt"] in spec["tags"]
            assert abs(sum(info["winner_shares"].values()) - 1.0) < 1e-3
    if spec["bbob_families"]:
        assert "d4_b23" in report["held_out_bbob"]["budget_extrapolation"]
        assert "d4_b18" in report["held_out_bbob"]["in_budget"]
        assert "d4_b23" not in report["held_out_bbob"]["in_budget"]

    # Verify check_stage1 fails loudly on BBOB leakage into train
    bad_corpus = tmp_path / "corpus_leak"
    bad_corpus.mkdir()
    (bad_corpus / "corpus_spec.json").write_text((corpus_dir / "corpus_spec.json").read_text())
    leaked_rec = json.loads(orig_lines[0])
    leaked_rec["split"] = "train"
    leaked_rec["family"] = "bbob_f01"
    leaked_rec["fid"] = "bbob_f01-d2-539999"
    (bad_corpus / "traj_00000.jsonl").write_text("\n".join(orig_lines + [json.dumps(leaked_rec)]) + "\n")
    bad_report = check_corpus(bad_corpus, spec=spec)
    assert not bad_report["ok"]
    assert bad_report["bbob_leakage_count"] == 1

    # 3. Export with and without prefix lines
    exp_prefix = tmp_path / "exp_prefix"
    exp_noprefix = tmp_path / "exp_noprefix"
    common = ["--corpus", str(corpus_dir), "--marker", "--max_seq_length", "1536", "--workers", "1"]
    compile_traces.main(common + ["--output_path", str(exp_prefix), "--include_init_prefix", "--n_prefixes", "2"])
    compile_traces.main(common + ["--output_path", str(exp_noprefix), "--n_prefixes", "0"])

    man_pre = json.loads((exp_prefix / "manifest.json").read_text())
    man_np = json.loads((exp_noprefix / "manifest.json").read_text())
    assert man_pre["line_counts"]["train"] == 4 * man_np["line_counts"]["train"]
    assert man_pre["line_counts"]["val"] == man_np["line_counts"]["val"]

    # BEST holds the runs of one optimizer per (dim, family): the one with the lowest mean over the train functions
    scores = {}
    for p in sorted(corpus_dir.glob("traj_*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            if r["split"] == "train" and r["opt"] != "RS":
                scores.setdefault((r["dim"], r["family"]), {}).setdefault(r["opt"], []).append(r["mean_lr"])
    assert set(man_np["family_winners"]) == {f"d{d}:{f}" for d, f in scores}
    for (d, f), by_opt in scores.items():
        means = {o: sum(v) / len(v) for o, v in by_opt.items()}
        w = man_np["family_winners"][f"d{d}:{f}"]
        assert w["winner"] == min(means, key=means.get) and w["lead"] >= 0
    for fam in {f for _, f in scores}:
        sources = {k.rsplit("_from_", 1)[1] for k in man_np["counts"] if k.startswith(f"train_{fam}_BEST_from_")}
        assert sources == {man_np["family_winners"][f"d{d}:{f}"]["winner"] for d, f in scores if f == fam}

    # Verify zero BBOB lines in train.txt / valid.txt and every prefix line matches inference
    for exp_dir in (exp_prefix, exp_noprefix):
        for fname in ("train.txt", "valid.txt"):
            txt = (exp_dir / fname).read_text()
            assert "bbob_f" not in txt

    # Build lookup of all train records so we can verify every exported line in exp_prefix/train.txt
    train_recs = []
    for p in sorted(corpus_dir.glob("traj_*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            if r["split"] == "train":
                train_recs.append(r)
    pre_train_lines = set((exp_prefix / "train.txt").read_text().splitlines())
    assert any(not l.endswith("|") for l in pre_train_lines)
    # Reconstruct exact expected prefix lines from train_recs and verify every prefix line in train.txt is valid
    all_expected_prefixes = set()
    args_ref = SimpleNamespace(marker=True, include_init_prefix=True, n_prefixes=2, seed=0)
    for r in train_recs:
        for opt_w in spec["tags"]:
            for l in compile_traces.lines_of(r, args_ref, winner=opt_w):
                if not l.endswith("|"):
                    all_expected_prefixes.add(l)
    actual_prefixes = {l for l in pre_train_lines if not l.endswith("|")}
    assert actual_prefixes and actual_prefixes.issubset(all_expected_prefixes)

    # 4. Train tokenizer on <= 500 lines and run check_tokenizer across both exports
    tok_dir = tmp_path / "tok_stage1"
    sample_file = tmp_path / "tok_sample_500.txt"
    pre_lines = (exp_prefix / "train.txt").read_text().splitlines()
    sample_file.write_text("\n".join(pre_lines[:500]) + "\n")

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "generate_training_data" / "train_tokenizer.py"),
            "--input_files", str(sample_file),
            "--output_path", str(tok_dir),
            "--vocab_size", str(int(VOCAB_STAGE1.read_text().strip())),
            "--input_sentence_size", "500",
            "--extra_symbols", str(SYMBOLS_STAGE1),
        ],
        check=True,
        capture_output=True,
    )
    chk = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "generate_training_data" / "check_tokenizer.py"),
            "--tokenizer_dir", str(tok_dir),
            "--symbols", str(SYMBOLS_STAGE1),
            "--exports", str(exp_prefix), str(exp_noprefix),
            "--max_seq_length", "1536",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    chk_report = json.loads(chk.stdout)
    assert chk_report["ok"] is True
    assert chk_report["vocab_size"] == 1048
    assert chk_report["prefix_boundary_failures"] == []
    assert chk_report["distinct_header_tokenizations_per_dim"] == {"d2": 1, "d4": 1, "d6": 1}
    assert chk_report[str(exp_prefix)]["max_tokens"] <= 1536
    assert chk_report[str(exp_noprefix)]["max_tokens"] <= 1536


def test_native_state_logging_and_warm_start_continuation():
    from probe.landscapes import ProbeFunction
    from probe.optimizers import continue_optimizer, initial_design, run_optimizer

    fn = ProbeFunction("gp_rff", 530001, dim=2)
    X0 = initial_design(fn, seed=0, snap_grid=True)
    n0 = len(X0)
    budget = 20

    # 1. GP_YJ_LOGEI logs ls and yj_lambda of exact length budget - n0
    gp_trace = {}
    X_gp, yo_gp, yc_gp, _ = run_optimizer("GP_YJ_LOGEI", fn, X0, budget, seed=0, gp_search="short", trace=gp_trace)
    assert len(gp_trace["ls"]) == budget - n0
    assert len(gp_trace["yj_lambda"]) == budget - n0
    assert all(isinstance(v, list) and len(v) == 2 and all(x > 0 for x in v) for v in gp_trace["ls"] if v is not None)
    assert sum(v is not None for v in gp_trace["ls"]) >= budget - n0 - 1

    # 2. TURBO logs ls, tr_len, yj_lambda of exact length budget - n0
    tb_trace = {}
    run_optimizer("TURBO", fn, X0, budget, seed=0, trace=tb_trace)
    assert len(tb_trace["ls"]) == budget - n0
    assert len(tb_trace["tr_len"]) == budget - n0
    assert len(tb_trace["yj_lambda"]) == budget - n0
    assert all(v > 0 for v in tb_trace["tr_len"])

    # 3. Warm-start continuation preserves prefix exactly and continues to budget
    h = n0 + 5
    sw_trace = {}
    X_sw, yo_sw, yc_sw, _ = continue_optimizer(
        "BOBYQA", fn, X_gp[:h], yo_gp[:h], yc_gp[:h], budget, seed=0, trace=sw_trace,
    )
    assert X_sw.shape == (budget, 2)
    assert np.allclose(X_sw[:h], X_gp[:h])
    assert np.allclose(yc_sw[:h], yc_gp[:h])
    assert sw_trace["restarts"][0] == h
