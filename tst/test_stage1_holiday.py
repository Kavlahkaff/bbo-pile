"""Tests for the Stage-1 holiday pipeline: switching generator, 6-variant export/packing,
multi-D rollouts & analysis, and v4 log_marker_ls_best."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from datagen import check_stage1, generate_switching, verify_stage1_dataset
from datagen.generate_stage1 import _run_unit, build_jobs, stage1_spec
from evaluation import analyze_stage1, rollout_stage1
from evaluation.prompt import (
    MODE_TOKENS,
    SCRATCH_CLOSE,
    SCRATCH_OPEN,
    make_history,
    quantize_ls_dim,
    scratch_text,
)
from evaluation.rollout import Student
from generate_training_data import compile_traces
from litgpt.config import Config
from litgpt.model import GPT
from litgpt.tokenizer import Tokenizer
from open_optformer.training.packing import count_actions, flag_line, mask_targets, split_flags
from open_optformer.training.syne_tune_data import SyneTuneData
from probe.landscapes import ProbeFunction

REPO_ROOT = Path(__file__).resolve().parents[1]
SYMBOLS_STAGE1 = REPO_ROOT / "generate_training_data" / "tokenizer_symbols_stage1.txt"
VOCAB_STAGE1 = REPO_ROOT / "generate_training_data" / "vocab_size_stage1.txt"
SYMBOLS_MARKER = REPO_ROOT / "generate_training_data" / "tokenizer_symbols_marker.txt"
VOCAB_MARKER = REPO_ROOT / "generate_training_data" / "vocab_size_marker.txt"


def _make_tiny_ckpt(ckpt_dir: Path, tok_dir: Path, max_seq_length: int = 2048) -> None:
    """Create a tiny random LitGPT checkpoint compatible with load_model()."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("tokenizer.model", "tokenizer_config.json"):
        src = tok_dir / fname
        if src.exists():
            (ckpt_dir / fname).write_bytes(src.read_bytes())
    tok = Tokenizer(ckpt_dir)
    cfg = Config(
        name="tiny-test",
        block_size=max_seq_length,
        vocab_size=tok.vocab_size,
        padded_vocab_size=tok.vocab_size,
        n_layer=2,
        n_head=2,
        n_query_groups=2,
        n_embd=32,
        intermediate_size=64,
        rotary_percentage=1.0,
    )
    torch.manual_seed(0)
    model = GPT(cfg)
    torch.save(model.state_dict(), ckpt_dir / "lit_model.pth")
    cfg_dict = {
        "name": cfg.name,
        "block_size": cfg.block_size,
        "vocab_size": cfg.vocab_size,
        "padded_vocab_size": cfg.padded_vocab_size,
        "n_layer": cfg.n_layer,
        "n_head": cfg.n_head,
        "n_query_groups": cfg.n_query_groups,
        "n_embd": cfg.n_embd,
        "intermediate_size": cfg.intermediate_size,
        "rotary_percentage": cfg.rotary_percentage,
    }
    (ckpt_dir / "model_config.yaml").write_text(
        "\n".join(f"{k}: {v}" for k, v in cfg_dict.items()) + "\n"
    )


def _train_tok(sample_lines: list[str], out_dir: Path, symbols: Path, vocab_file: Path) -> Path:
    sample = out_dir.parent / f"{out_dir.name}_sample.txt"
    sample.write_text("\n".join(sample_lines) + "\n")
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "generate_training_data" / "train_tokenizer.py"),
            "--input_files", str(sample),
            "--output_path", str(out_dir),
            "--vocab_size", str(int(vocab_file.read_text().strip())),
            "--input_sentence_size", "0",
            "--extra_symbols", str(symbols),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise AssertionError(f"train_tokenizer failed ({res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return out_dir


def _build_smoke_corpus(tmp_path: Path) -> tuple[Path, dict]:
    """Build a small 2D/4D/6D corpus with budgets large enough for switching checkpoints."""
    spec = stage1_spec(
        smoke=True,
        seeds_train=1,
        seeds_eval=1,
        n_train_scale={2: 2, 4: 2, 6: 2},
        n_eval=1,
        budget_override={2: 30, 4: 50, 6: 65},
        gp_search="short",
    )
    spec["proc_families"] = ["gp_rff", "curved_tube_gen"]
    spec["bbob_families"] = spec["bbob_families"][:1]

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "corpus_spec.json").write_text(json.dumps({"spec": spec}, indent=2) + "\n")
    all_jobs = build_jobs(spec)
    shard_path = corpus_dir / "traj_00000.jsonl"
    with open(shard_path, "w") as fh:
        for j in all_jobs:
            _, lines = _run_unit(j)
            fh.write("\n".join(lines) + "\n")
    return corpus_dir, spec


def test_stage1_switching_variants_packing_rollout_and_analyze(tmp_path):
    pytest.importorskip("sentencepiece")
    corpus_dir, spec = _build_smoke_corpus(tmp_path)

    # 1. Companion switching generator (aligns switch steps to exact multiples of 5)
    sw_dir = tmp_path / "switching"
    generate_switching.main([
        "--corpus", str(corpus_dir),
        "--out", str(sw_dir),
        "--task", "0",
        "--n_tasks", "1",
        "--workers", "1",
        "--gp_search", "short",
    ])
    sw_files = sorted(sw_dir.glob("sw_*.jsonl"))
    assert len(sw_files) == 1
    sw_recs = [json.loads(line) for line in sw_files[0].read_text().splitlines() if line.strip()]
    assert sw_recs, "Expected switching records to be generated"

    kinds = {r["kind"] for r in sw_recs}
    assert "hybrid" in kinds
    assert "recovery" in kinds
    assert all(not r["family"].startswith("bbob_f") for r in sw_recs)

    # Index original train teacher records to verify exact prefix preservation
    orig = {}
    for line in (corpus_dir / "traj_00000.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["split"] == "train":
            orig[(r["fid"], r["seed"], r["opt"])] = r

    for r in sw_recs:
        h = int(r["switch_at"])
        n0 = int(r["n_init"])
        assert (h - n0) % 5 == 0 and h > n0
        assert len(r["k"]) == r["budget"]
        assert len(r["state"]["ls"]) == r["budget"] - n0
        ref = orig[(r["fid"], r["seed"], r["opt_from"])]
        assert r["k"][:h] == ref["k"][:h]
        assert np.allclose(r["y"][:h], ref["y"][:h])
        if r["kind"] == "recovery":
            assert r["noloss"] == list(range(n0, h))
        else:
            assert r["opt_to"] == "BOBYQA"
            # BOBYQA suffix steps have None length scales
            assert all(v is None for v in r["state"]["ls"][h - n0:])

    # 2. Export all 6 Stage-1 factorial variants
    variants = {
        "s1_base": ["--max_seq_length", "1536", "--include_init_prefix", "--n_prefixes", "2"],
        "s1_noprefix": ["--max_seq_length", "1536", "--n_prefixes", "0"],
        "s1_mode": ["--max_seq_length", "1536", "--include_init_prefix", "--n_prefixes", "2", "--mode_tokens"],
        "s1_mode_ls": [
            "--max_seq_length", "2048", "--include_init_prefix", "--n_prefixes", "2",
            "--mode_tokens", "--native_scratch", "--scratch_stride", "5",
        ],
        "s1_switch": [
            "--max_seq_length", "1536", "--include_init_prefix", "--n_prefixes", "2",
            "--mode_tokens", "--mode_stride", "5", "--switching_dir", str(sw_dir),
        ],
        "s1_switch_ls": [
            "--max_seq_length", "2048", "--include_init_prefix", "--n_prefixes", "2",
            "--mode_tokens", "--mode_stride", "5", "--native_scratch", "--scratch_stride", "5",
            "--switching_dir", str(sw_dir),
        ],
    }
    exports: dict[str, Path] = {}
    for name, extra in variants.items():
        out = tmp_path / f"exp_{name}"
        compile_traces.main(["--corpus", str(corpus_dir), "--output_path", str(out), "--marker", "--workers", "1"] + extra)
        exports[name] = out
        man = json.loads((out / "manifest.json").read_text())
        assert man["line_counts"]["train"] > 0 and man["line_counts"]["val"] > 0

    # Check exact factorial separation
    base_txt = (exports["s1_base"] / "train.txt").read_text()
    np_txt = (exports["s1_noprefix"] / "train.txt").read_text()
    mode_txt = (exports["s1_mode"] / "train.txt").read_text()
    mode_ls_txt = (exports["s1_mode_ls"] / "train.txt").read_text()
    sw_txt = (exports["s1_switch"] / "train.txt").read_text()
    sw_ls_txt = (exports["s1_switch_ls"] / "train.txt").read_text()

    assert "<0>" not in base_txt and "<1>" not in base_txt
    assert "<0>" not in np_txt and "<1>" not in np_txt
    assert len(base_txt.splitlines()) == 4 * len(np_txt.splitlines())
    assert "<0>" not in mode_txt and any(tok in mode_txt for tok in MODE_TOKENS.values())
    assert "<0>" in mode_ls_txt and any(tok in mode_ls_txt for tok in MODE_TOKENS.values())
    assert "<0>" not in sw_txt and '"noloss"' in sw_txt
    assert "<0>" in sw_ls_txt and '"noloss"' in sw_ls_txt

    # Valid split of s1_mode_ls & s1_switch_ls emits matching notes (mode tokens + scratchpad)
    val_mls = (exports["s1_mode_ls"] / "valid.txt").read_text()
    val_swls = (exports["s1_switch_ls"] / "valid.txt").read_text()
    assert "<0>" in val_mls and any(tok in val_mls for tok in MODE_TOKENS.values())
    assert "<0>" in val_swls and any(tok in val_swls for tok in MODE_TOKENS.values())

    # 3. Train 1048-vocab tokenizer and validate all 6 exports + worst-case d=6 B=100 length
    tok_sample = [l.split("\t", 1)[0] for l in sw_ls_txt.splitlines()[:500]]
    tok_dir = _train_tok(tok_sample, tmp_path / "tok_stage1", SYMBOLS_STAGE1, VOCAB_STAGE1)

    for grp_max, grp_names in [(1536, ["s1_base", "s1_noprefix", "s1_mode", "s1_switch"]), (2048, ["s1_mode_ls", "s1_switch_ls"])]:
        chk = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "generate_training_data" / "check_tokenizer.py"),
                "--tokenizer_dir", str(tok_dir),
                "--symbols", str(SYMBOLS_STAGE1),
                "--exports", *[str(exports[n]) for n in grp_names],
                "--max_seq_length", str(grp_max),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        rep = json.loads(chk.stdout)
        assert rep["ok"] is True
        assert rep["vocab_size"] == 1048

    # Verify worst-case full d=6, B=100 with stride-5 mode+ls fits <= 2048 tokens
    tok = Tokenizer(tok_dir)
    rng = np.random.default_rng(42)
    k6 = rng.integers(0, 1000, size=(100, 6)).tolist()
    y6 = rng.uniform(0.0, 100.0, size=100).tolist()
    n0_6 = 15
    notes6 = {}
    for t in range(n0_6, 100):
        mt = MODE_TOKENS["GP"] if (t - n0_6) % 5 == 0 else None
        ls_toks = quantize_ls_dim([0.5] * 6, dim=6) if (t - n0_6) % 5 == 0 else None
        nt = (mt or "") + (scratch_text(ls_toks) if ls_toks is not None else "")
        if nt:
            notes6[t] = nt
    worst_line = make_history("BEST", k6, y6, n_init=n0_6, dim=6, notes=notes6).get_prompt()
    worst_ids = tok.encode(worst_line, bos=False).tolist()
    assert len(worst_ids) <= 2048, f"Worst-case d=6 B=100 s1_switch_ls length {len(worst_ids)} > 2048"

    # 4. Verify packing.flag_line, mask_targets, and count_actions on a recovery line with mode+ls+noloss
    data_mod = SyneTuneData(data_path=tmp_path, mask_until_token="INIT", pad_token_id=2, packed=True)
    data_mod.connect(tokenizer=tok, batch_size=1, max_seq_length=2048)
    rec_lines = [l for l in sw_ls_txt.splitlines() if "\t" in l and '"noloss"' in l]
    assert rec_lines, "Expected tabbed noloss recovery lines in s1_switch_ls"
    text_part, meta_part = rec_lines[0].split("\t", 1)
    meta = json.loads(meta_part)
    ids_raw = tok.encode(text_part, bos=False).tolist()
    bar_id = data_mod.bar_id
    init_id = data_mod.mask_until_id
    ids_of = {
        "|": bar_id,
        "INIT": init_id,
        ",": data_mod._single(tok, ","),
        "&": data_mod.scratch_ids()["close_id"],
        "numbers": [data_mod._single(tok, str(i)) for i in range(1000)],
    }
    flagged = flag_line(ids_raw, meta, ids_of)
    batch = torch.tensor([flagged], dtype=torch.long)
    ids, flags = split_flags(batch)
    inp, tgt = ids[:, :-1], ids[:, 1:]
    masked_tgt = mask_targets(inp, tgt, flags=flags[:, 1:], **data_mod.masking())

    # Count actions with mode_ids and scratch_ids: must equal exact number of supervised post-INIT trials
    n_bars_after_init = sum(1 for x in ids_raw[ids_raw.index(init_id) + 1:] if x == bar_id)
    n_masked_steps = len(meta["noloss"])
    expected_actions = n_bars_after_init - n_masked_steps
    got_actions = int(count_actions(inp, masked_tgt, bar_id=bar_id, mask_until_id=init_id, **data_mod.scratch_ids()))
    assert got_actions == expected_actions

    # Verify the switch-step mode token right after the last noloss bar IS supervised (not -100)
    bar_positions = [i for i, x in enumerate(ids_raw) if x == bar_id]
    sw_start = max(meta["noloss"]) + 1  # 0-indexed trial number of switch
    # Token immediately after bar_positions[sw_start - 1] is the mode token of trial sw_start
    pos_switch_mode = bar_positions[sw_start - 1] + 1
    assert ids_raw[pos_switch_mode] in data_mod.scratch_ids()["mode_ids"]
    # Target for token at pos_switch_mode sits at index pos_switch_mode - 1 in masked_tgt
    assert int(masked_tgt[0, pos_switch_mode - 1]) == ids_raw[pos_switch_mode]
    # And a token inside the noloss range (after bar_positions[min(noloss) - 1]) is masked (-100)
    pos_wrong_start = bar_positions[min(meta["noloss"]) - 1] + 1
    if ids_raw[pos_wrong_start] == init_id:
        pos_wrong_start += 1
    assert int(masked_tgt[0, pos_wrong_start - 1]) == -100

    # 5. End-to-end verify_stage1_dataset across corpus + check_report + switching + 6 exports + packed LitData
    chk_rep = check_stage1.check_corpus(corpus_dir, spec=spec)
    assert chk_rep["ok"]
    (tmp_path / "check_report.json").write_text(json.dumps(chk_rep, indent=2) + "\n")

    # Stage expected $WORK layout for verify_stage1_dataset
    work_tok = tmp_path / "tokenizer_stage1"
    work_tok.mkdir(exist_ok=True)
    for f in tok_dir.iterdir():
        (work_tok / f.name).write_bytes(f.read_bytes())
    exp_root = tmp_path / "export"
    exp_root.mkdir(exist_ok=True)
    for name, ed in exports.items():
        (exp_root / name).symlink_to(ed)

    # Pack all 6 variants into tokenized_dataset/stage1_v1/<variant> via preprocess_data.py
    from generate_training_data import preprocess_data

    for name, vspec in verify_stage1_dataset.VARIANT_SPECS.items():
        data_out = tmp_path / "tokenized_dataset" / "stage1_v1" / name
        preprocess_data.main([
            "--input_path", str(exp_root / name),
            "--output_path", str(data_out),
            "--tokenizer_dir", str(work_tok),
            "--block_size", str(vspec["seq_len"] + 1),
            "--pack",
            "--pad_id", "2",
            "--num_workers", "1",
        ])

    vrep, vmd = verify_stage1_dataset.verify_workspace(
        tmp_path, list(verify_stage1_dataset.VARIANT_SPECS.keys()), n_blocks_check=8, prefix_spot_checks=20,
    )
    assert vrep["ok"], f"verify_workspace failed: {vrep['errors']}"
    assert vrep["switching_corpus"]["prefix_spot_checked"] > 0
    assert vrep["switching_corpus"]["prefix_spot_mismatches"] == 0
    assert vrep["variants"]["s1_switch_ls"]["packed"]["noloss_tokens_seen"] > 0
    assert vrep["variants"]["s1_switch_ls"]["packed"]["switch_mode_tokens_supervised"] > 0
    assert "## 5. Packed Recovery Block Token-Level Loss Masking" in vmd

    # Negative test: injecting a <0> scratchpad into s1_base must cause verify_workspace to fail loudly
    bad_base_train = exports["s1_base"] / "train.txt"
    orig_base_txt = bad_base_train.read_text()
    try:
        bad_base_train.write_text(orig_base_txt.replace("INIT", "INIT<0>10,20&", 1))
        bad_rep, _ = verify_stage1_dataset.verify_workspace(tmp_path, ["s1_base"], n_blocks_check=2)
        assert not bad_rep["ok"]
        assert any("unexpected <0>" in e for e in bad_rep["errors"])
    finally:
        bad_base_train.write_text(orig_base_txt)

    # 6. End-to-end CPU rollout_stage1 + analyze_stage1 on tiny random checkpoint
    ckpt_dir = tmp_path / "tiny_ckpt"
    _make_tiny_ckpt(ckpt_dir, tok_dir, max_seq_length=2048)

    for variant_tag, extra_flags, expect_mode_stride in [
        ("s1_base", [], None),
        ("s1_mode_ls", ["--mode_tokens", "--mode_stride", "0", "--native_scratch", "--scratch_stride", "5", "--mode_temp", "0.0"], 0),
        ("s1_switch_ls", ["--mode_tokens", "--mode_stride", "5", "--native_scratch", "--scratch_stride", "5", "--mode_temp", "0.0"], 5),
    ]:
        out_jsonl = tmp_path / f"rollout_{variant_tag}.jsonl"
        rollout_stage1.main([
            "--checkpoint_dir", str(ckpt_dir),
            "--corpus", str(corpus_dir),
            "--splits", "test_id", "test_bbob",
            "--tags", "GP", "BOBYQA", "BEST",
            "--temperature", "1.0",
            "--batch", "4",
            "--shard", "0/1",
            "--smoke",
            "--output", str(out_jsonl),
        ] + extra_flags)
        rows = [json.loads(l) for l in out_jsonl.read_text().splitlines() if l.strip()]
        assert rows, f"No rollout rows for {variant_tag}"
        best_rows = [r for r in rows if r["tag"] == "BEST"]
        assert best_rows
        for r in best_rows:
            assert len(r["k"]) == r["budget"]
            assert len(r["y"]) == r["budget"]
            assert r["elapsed_ms"] >= 0.0
            if expect_mode_stride is None:
                assert not r.get("modes")
            elif expect_mode_stride == 0:
                assert list(r["modes"].keys()) == [str(r["n_init"])]
            else:
                expected_keys = [str(t) for t in range(r["n_init"], r["budget"], 5)]
                assert sorted(r["modes"].keys(), key=int) == expected_keys

        # Analyze rollouts
        rep_txt = tmp_path / f"report_{variant_tag}.txt"
        analyze_stage1.main([
            "--corpus", str(corpus_dir),
            "--rollouts", str(out_jsonl),
            "--manifest", str(exports[variant_tag] / "manifest.json"),
            "--out", str(rep_txt),
        ])
        assert rep_txt.exists() and rep_txt.with_suffix(".json").exists()
        rep_json = json.loads(rep_txt.with_suffix(".json").read_text())
        assert rep_json["slices"]
        for sl in rep_json["slices"].values():
            assert "BEST" in sl["students"]
            if expect_mode_stride is not None:
                assert "mode_telemetry" in sl["best"]


def test_v4_log_marker_ls_best_export_and_rollout(tmp_path):
    """Verify legacy v4 log_marker_ls_best: unified <1><0>l0,l1& on GP-won BEST and <4> on NM-won BEST."""
    pytest.importorskip("sentencepiece")
    corpus = tmp_path / "v4_corpus"
    gp_extras = tmp_path / "v4_gp_extras"
    corpus.mkdir()
    gp_extras.mkdir()

    rng = np.random.default_rng(123)
    records = []
    ls_rows = []
    # 2 families: "gp" (GP wins) and "sector" (NM wins), 2 train + 1 val each
    for fam, winner in [("gp", "GP"), ("sector", "NM")]:
        for split, count in [("train", 2), ("val", 1)]:
            for idx in range(count):
                fid = f"{fam}-{split}-{idx}"
                n_init, budget = 6, 16
                for opt in ("GP", "NM", "RS"):
                    k = rng.integers(0, 1000, size=(budget, 2)).tolist()
                    y = rng.uniform(1.0, 10.0, size=budget).tolist()
                    lr = (-3.0 if opt == winner else -0.5)
                    records.append({
                        "fid": fid, "family": fam, "split": split, "seed": 0,
                        "opt": opt, "n_init": n_init, "budget": budget,
                        "k": k, "y": y, "lr": [lr] * budget, "mean_lr": lr, "final_lr": lr,
                    })
                    if opt == "GP":
                        ls_rows.append({
                            "kind": "alts",
                            "fid": fid,
                            "seed": 0,
                            "ls": [[400, 600] for _ in range(budget - n_init)],
                            "steps": {},
                        })

    (corpus / "traj_00000.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    (gp_extras / "config.json").write_text(json.dumps({
        "include_init_prefix": True,
        "n_prefixes": 1,
        "seed": 0,
        "shuffle_prefixes": 0,
        "k_samples": 0,
    }) + "\n")
    (gp_extras / "extras_00000.jsonl").write_text("\n".join(json.dumps(r) for r in ls_rows) + "\n")

    exp_dir = tmp_path / "exp_ls_best"
    compile_traces.main([
        "--corpus", str(corpus),
        "--output_path", str(exp_dir),
        "--marker",
        "--max_seq_length", "1024",
        "--include_init_prefix",
        "--n_prefixes", "1",
        "--scratch",
        "--scratch_on_best",
        "--gp_extras", str(gp_extras),
        "--workers", "1",
    ])

    train_lines = (exp_dir / "train.txt").read_text().splitlines()
    gp_lines = [l for l in train_lines if "algorithm:GP," in l]
    nm_lines = [l for l in train_lines if "algorithm:NM," in l]
    best_lines = [l for l in train_lines if "algorithm:BEST," in l]
    assert gp_lines and nm_lines and best_lines
    # GP lines have <0>...& scratchpad, no mode token
    assert all(f"{SCRATCH_OPEN}" in l and f"{SCRATCH_CLOSE}" in l for l in gp_lines)
    assert all("<1>" not in l and "<4>" not in l for l in gp_lines)
    # NM lines have neither mode token nor scratchpad
    assert all("<0>" not in l and "<1>" not in l and "<4>" not in l for l in nm_lines)
    # BEST lines have BOTH GP-won (<1><0>...&) and NM-won (<4> without <0>)
    best_gp_mode = [l for l in best_lines if "<1><0>" in l]
    best_nm_mode = [l for l in best_lines if "<4>" in l and "<0>" not in l]
    assert best_gp_mode and best_nm_mode

    # Train marker tokenizer and run Student(..., scratch=True, scratch_on_best=True) rollout
    tok_dir = _train_tok(train_lines, tmp_path / "tok_marker", SYMBOLS_MARKER, VOCAB_MARKER)
    ckpt_dir = tmp_path / "tiny_v4_ckpt"
    _make_tiny_ckpt(ckpt_dir, tok_dir, max_seq_length=1024)

    student = Student(
        ckpt_dir,
        marker=True,
        temperature=1.0,
        scratch=True,
        scratch_on_best=True,
        mode_temp=0.0,
    )
    from datagen.functions import Function
    from datagen.optimizers import TRIALS

    fn = Function("gp", 1000)
    res = student.run_batch([(fn, 0, "GP"), (fn, 0, "NM"), (fn, 0, "BEST")])
    assert len(res) == 3
    for k_out, y_out in res:
        assert len(k_out) == TRIALS and len(y_out) == TRIALS
