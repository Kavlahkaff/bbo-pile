"""End-to-end Stage-1 dataset verification & visual inspection across all 4 pipeline layers.

Usage:
    python -m datagen.verify_stage1_dataset --work /data/horse/ws/luth474h-fmbo/stage1_v1 \
        --out_json $WORK/dataset_verification.json --out_md $WORK/dataset_inspection.md

Audits (exits non-zero on any failure):
  1. Base corpus ($WORK/corpus + $WORK/check_report.json): all shards present, ok=True, zero BBOB leakage.
  2. Switching corpus ($WORK/switching/sw_*.jsonl): shard completeness, zero BBOB leakage, stride-5 switch_at,
     noloss exact range, state.ls integrity, exact prefix match spot-checks vs base corpus, and hybrid vs static gains.
  3. 6-variant exports ($WORK/export/<variant>/): manifest consistency, zero BBOB leakage, and strict factorial
     separation across train.txt & valid.txt (s1_base, s1_noprefix, s1_mode, s1_mode_ls, s1_switch, s1_switch_ls).
  4. Packed LitData chunks ($WORK/tokenized_dataset/stage1_v1/<variant>/): exact packed tokens/epoch vs planned
     Capella budgets, 8-worker load share, block structure, NOLOSS recovery masking, supervised switch mode tokens,
     and count_actions sanity.

Also renders a concise Markdown inspection report ($WORK/dataset_inspection.md) with summary tables,
annotated example trajectories per variant, and a token-level [MASK]/[LOSS] view of a packed recovery sequence.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evaluation.prompt import MODE_TOKENS, SCRATCH_CLOSE, SCRATCH_OPEN
from open_optformer.training.packing import NOLOSS, count_actions, mask_targets, runs_of, split_flags
from open_optformer.training.syne_tune_data import SyneTuneData

MODE_RE = re.compile(r"<[1-4]>")
SCRATCH_RE = re.compile(r"<0>[0-9,]+&")

VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "s1_base": {
        "seq_len": 1536, "bsz": 16, "planned_tokens_30m": 11.0e9,
        "has_prefix": True, "mode_mode": "none", "has_ls": False, "has_switch": False,
    },
    "s1_noprefix": {
        "seq_len": 1536, "bsz": 16, "planned_tokens_30m": 11.0e9,
        "has_prefix": False, "mode_mode": "none", "has_ls": False, "has_switch": False,
    },
    "s1_mode": {
        "seq_len": 1536, "bsz": 16, "planned_tokens_30m": 11.0e9,
        "has_prefix": True, "mode_mode": "move1", "has_ls": False, "has_switch": False,
    },
    "s1_mode_ls": {
        "seq_len": 2048, "bsz": 12, "planned_tokens_30m": 11.6e9,
        "has_prefix": True, "mode_mode": "move1", "has_ls": True, "has_switch": False,
    },
    "s1_switch": {
        "seq_len": 1536, "bsz": 16, "planned_tokens_30m": 12.8e9,
        "has_prefix": True, "mode_mode": "stride5", "has_ls": False, "has_switch": True,
    },
    "s1_switch_ls": {
        "seq_len": 2048, "bsz": 12, "planned_tokens_30m": 13.6e9,
        "has_prefix": True, "mode_mode": "stride5", "has_ls": True, "has_switch": True,
    },
}


def _litdata_worker_share(index_path: Path, block_size: int, bsz: int, n_workers: int = 8) -> tuple[int, float]:
    """Return (total_blocks, effective_loader_share) matching slurm/submit_stage1_gpu.sh."""
    idx = json.loads(index_path.read_text())
    sizes = [c["dim"] // block_size for c in idx.get("chunks", [])]
    total = sum(sizes)
    if total == 0:
        return 0, 0.0
    if len(sizes) < n_workers:
        return total, 1.0
    w, prefix, load, n = 0, 0, [0] * n_workers, [0] * n_workers
    for x in sizes:
        while w < n_workers - 1 and n[w] and prefix + x / 2 > (w + 1) * total / n_workers:
            w += 1
        load[w] += x
        n[w] += 1
        prefix += x
    nonzero = [v for v in load if v]
    if not nonzero:
        return total, 0.0
    eff_per_w = (min(nonzero) // bsz) * bsz if min(nonzero) >= bsz else min(nonzero)
    share = eff_per_w * len(nonzero) / total
    return total, float(share)


def _verify_base_corpus(work: Path, errors: list[str]) -> dict[str, Any]:
    corpus_dir = work / "corpus"
    spec_path = corpus_dir / "corpus_spec.json"
    check_path = work / "check_report.json"

    out: dict[str, Any] = {"corpus_dir": str(corpus_dir), "n_tasks": None, "n_shards_found": 0, "check_report_ok": None}
    if not corpus_dir.exists():
        errors.append(f"missing base corpus directory: {corpus_dir}")
        return out

    shards = sorted(corpus_dir.glob("traj_*.jsonl"))
    out["n_shards_found"] = len(shards)
    if spec_path.exists():
        meta = json.loads(spec_path.read_text())
        n_tasks = int(meta.get("n_tasks", len(shards)))
        out["n_tasks"] = n_tasks
        out["gp_search"] = meta.get("spec", {}).get("gp_search")
        out["seeds_train"] = meta.get("spec", {}).get("seeds_train")
        missing = [i for i in range(n_tasks) if not (corpus_dir / f"traj_{i:05d}.jsonl").exists()]
        empty = [p.name for p in shards if p.stat().st_size == 0]
        if missing:
            errors.append(f"base corpus missing {len(missing)}/{n_tasks} shards: {missing[:15]}")
        if empty:
            errors.append(f"base corpus has {len(empty)} empty shards: {empty[:10]}")
    else:
        errors.append(f"missing {spec_path}")

    if check_path.exists():
        chk = json.loads(check_path.read_text())
        out["check_report_ok"] = bool(chk.get("ok"))
        out["n_records"] = chk.get("n_records")
        out["bbob_leakage_count"] = chk.get("bbob_leakage_count")
        out["below_lo_rate"] = chk.get("below_lo_rate")
        out["state_summary"] = chk.get("state_summary")
        out["train_per_family"] = {
            dim: info.get("per_family", {})
            for dim, info in (chk.get("split_summaries") or {}).get("train", {}).items()
        }
        if not chk.get("ok"):
            errors.append(f"check_report.json reports ok=False: {chk.get('errors', [])[:5]}")
        if int(chk.get("bbob_leakage_count", 0)) != 0:
            errors.append(f"check_report.json reports bbob_leakage_count={chk['bbob_leakage_count']}")
    else:
        out["check_report_ok"] = None

    return out


def _verify_switching_corpus(
    work: Path,
    base_info: dict[str, Any],
    errors: list[str],
    prefix_spot_checks: int = 200,
) -> dict[str, Any]:
    sw_dir = work / "switching"
    out: dict[str, Any] = {"switching_dir": str(sw_dir), "present": sw_dir.exists()}
    if not sw_dir.exists():
        return out

    shards = sorted(sw_dir.glob("sw_*.jsonl"))
    out["n_shards_found"] = len(shards)
    n_tasks = base_info.get("n_tasks")
    if n_tasks is not None:
        missing = [i for i in range(int(n_tasks)) if not (sw_dir / f"sw_{i:05d}.jsonl").exists()]
        if missing:
            errors.append(f"switching corpus missing {len(missing)}/{n_tasks} shards: {missing[:15]}")
    empty = [p.name for p in shards if p.stat().st_size == 0]
    if empty:
        errors.append(f"switching corpus has {len(empty)} empty shards: {empty[:10]}")

    n_total = 0
    by_dim_kind: Counter[tuple[int, str]] = Counter()
    by_dim_hyb: Counter[tuple[int, str]] = Counter()
    hyb_scores: dict[tuple[int, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
    ls_total = 0
    ls_none = 0
    sw_errors = 0

    # Collect spot-check targets from the first few shards so prefix check only scans matching base shards
    spot_targets: dict[int, dict[tuple[str, int, str], dict[str, Any]]] = defaultdict(dict)
    n_spot = 0

    for sh_path in shards:
        sh_idx = int(sh_path.stem.split("_")[1])
        with open(sh_path) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                n_total += 1
                kind = r.get("kind")
                fam = r.get("family", "")
                dim = int(r["dim"])
                budget = int(r["budget"])
                n_init = int(r["n_init"])
                cut = int(r["switch_at"])
                k = r["k"]
                y = r["y"]
                lr = r["lr"]

                if fam.startswith("bbob_f") or r.get("split") != "train":
                    errors.append(f"switching leakage: split={r.get('split')!r} fam={fam!r} ({r.get('fid')})")
                    sw_errors += 1
                elif kind not in ("hybrid", "recovery"):
                    errors.append(f"switching unknown kind={kind!r} in {sh_path.name}")
                    sw_errors += 1
                elif not (len(k) == len(y) == len(lr) == budget):
                    errors.append(f"switching length mismatch in {sh_path.name} ({r.get('fid')}): budget={budget}")
                    sw_errors += 1
                elif not (cut > n_init and (cut - n_init) % 5 == 0):
                    errors.append(f"switching switch_at={cut} not stride-5 from n_init={n_init} ({r.get('fid')})")
                    sw_errors += 1

                noloss = r.get("noloss")
                if kind == "recovery":
                    want_nl = list(range(n_init, cut))
                    if noloss != want_nl:
                        errors.append(f"recovery noloss mismatch for {r.get('fid')}: got {noloss[:5] if isinstance(noloss, list) else noloss}")
                        sw_errors += 1
                else:
                    if noloss:
                        errors.append(f"hybrid should not carry noloss ({r.get('fid')})")
                        sw_errors += 1
                    if r.get("opt_to") != "BOBYQA":
                        errors.append(f"unexpected hybrid opt_to={r.get('opt_to')!r} ({r.get('fid')})")
                        sw_errors += 1

                ls = (r.get("state") or {}).get("ls")
                want_steps = budget - n_init
                if not isinstance(ls, list) or len(ls) != want_steps:
                    errors.append(f"switching state.ls length mismatch for {r.get('fid')}: want {want_steps}")
                    sw_errors += 1
                else:
                    ls_total += len(ls)
                    for entry in ls:
                        if entry is None:
                            ls_none += 1
                        elif (not isinstance(entry, list)) or len(entry) != dim or any((not math.isfinite(float(v))) or float(v) <= 0 for v in entry):
                            errors.append(f"switching invalid state.ls entry for {r.get('fid')}: {entry}")
                            sw_errors += 1
                            break

                by_dim_kind[(dim, kind)] += 1
                if kind == "hybrid":
                    hname = r.get("hybrid_name") or f"{r['opt_from']}->{r['opt_to']}"
                    by_dim_hyb[(dim, hname)] += 1
                    acc = hyb_scores[(dim, fam, hname)]
                    acc[0] += float(r.get("mean_lr", float(np.mean(lr))))
                    acc[1] += 1.0

                if n_spot < prefix_spot_checks and sh_idx < 4:
                    key = (r["fid"], int(r["seed"]), r["opt_from"])
                    if key not in spot_targets[sh_idx]:
                        spot_targets[sh_idx][key] = {"cut": cut, "k": k[:cut], "y": y[:cut]}
                        n_spot += 1

                if sw_errors >= 25:
                    break
        if sw_errors >= 25:
            break

    # Verify exact prefix match on spot-checked switching records against corresponding traj_NNNNN.jsonl
    matched_prefixes = 0
    mismatched_prefixes = 0
    for sh_idx, targets in sorted(spot_targets.items()):
        traj_path = work / "corpus" / f"traj_{sh_idx:05d}.jsonl"
        if not traj_path.exists():
            continue
        remaining = dict(targets)
        with open(traj_path) as fh:
            for line in fh:
                if not remaining:
                    break
                if '"split": "train"' not in line and '"split":"train"' not in line:
                    continue
                rec = json.loads(line)
                key = (rec["fid"], int(rec["seed"]), rec["opt"])
                if key in remaining:
                    exp = remaining.pop(key)
                    cut = exp["cut"]
                    if rec["k"][:cut] == exp["k"] and np.allclose(rec["y"][:cut], exp["y"], atol=1e-6):
                        matched_prefixes += 1
                    else:
                        mismatched_prefixes += 1
                        errors.append(f"switching prefix mismatch vs base corpus for {key} cut={cut}")

    if mismatched_prefixes == 0 and matched_prefixes < n_spot:
        errors.append(f"switching prefix check only matched {matched_prefixes}/{n_spot} spot targets")

    # Build hybrid vs static gain table using train_per_family from check_report.json
    train_pf = base_info.get("train_per_family") or {}
    hyb_by_df: dict[tuple[int, str], dict[str, float]] = defaultdict(dict)
    for (dim, fam, hname), (tot, cnt) in hyb_scores.items():
        hyb_by_df[(dim, fam)][hname] = round(tot / max(cnt, 1.0), 4)

    hybrid_gains: dict[str, dict[str, Any]] = {}
    for (dim, fam), hmap in sorted(hyb_by_df.items()):
        best_h = min(hmap, key=hmap.get)
        best_h_lr = hmap[best_h]
        st_info = (train_pf.get(str(dim)) or {}).get(fam)
        st_w = st_info["winner"] if st_info else None
        st_lr = st_info["mean_lr"][st_w] if (st_info and st_w and st_w in st_info.get("mean_lr", {})) else None
        gain = round(st_lr - best_h_lr, 4) if st_lr is not None else None
        hybrid_gains[f"d{dim}:{fam}"] = {
            "static_winner": st_w,
            "static_lr": st_lr,
            "best_hybrid": best_h,
            "hybrid_lr": best_h_lr,
            "gain_over_static": gain,
            "all_hybrids": hmap,
        }

    out.update({
        "n_records": n_total,
        "counts_by_dim_kind": {f"d{d}:{k}": c for (d, k), c in sorted(by_dim_kind.items())},
        "counts_by_dim_hybrid": {f"d{d}:{h}": c for (d, h), c in sorted(by_dim_hyb.items())},
        "ls_steps_total": ls_total,
        "ls_none_rate": round(ls_none / ls_total, 4) if ls_total else None,
        "prefix_spot_checked": matched_prefixes,
        "prefix_spot_mismatches": mismatched_prefixes,
        "hybrid_vs_static": hybrid_gains,
    })
    return out


def _shorten_line(line: str, max_chars: int = 240) -> str:
    text, _, meta = line.partition("\t")
    if len(text) > max_chars:
        text = text[: max_chars - 50] + " ... " + text[-45:]
    return f"{text}\t{meta}" if meta else text


def _verify_export_variant(
    work: Path,
    variant: str,
    spec: dict[str, Any],
    errors: list[str],
    max_scan_lines: int = 200_000,
) -> tuple[dict[str, Any], dict[str, str]]:
    exp_dir = work / "export" / variant
    man_path = exp_dir / "manifest.json"
    out: dict[str, Any] = {"export_dir": str(exp_dir), "present": exp_dir.exists()}
    samples: dict[str, str] = {}
    if not man_path.exists():
        errors.append(f"[{variant}] missing {man_path}")
        return out, samples

    man = json.loads(man_path.read_text())
    lc = man.get("line_counts", {})
    out["line_counts"] = lc
    out["best_policy_hybrid_count"] = sum(
        1 for v in (man.get("family_winners") or {}).values() if isinstance(v, dict) and "->" in str(v.get("best_policy", ""))
    )

    if lc.get("train", 0) <= 0 or lc.get("val", 0) <= 0:
        errors.append(f"[{variant}] empty train/val in manifest: {lc}")

    # Manifest-level factorial assertions
    if not spec["has_prefix"] and lc.get("train_prefix", 0) != 0:
        errors.append(f"[{variant}] expected 0 prefix lines, manifest has {lc.get('train_prefix')}")
    if spec["has_prefix"] and lc.get("train_prefix", 0) <= 0:
        errors.append(f"[{variant}] expected prefix lines, manifest has 0")
    if not spec["has_ls"] and lc.get("train_scratch", 0) != 0:
        errors.append(f"[{variant}] expected 0 scratch lines, manifest has {lc.get('train_scratch')}")
    if spec["has_ls"] and lc.get("train_scratch", 0) <= 0:
        errors.append(f"[{variant}] expected scratch lines, manifest has 0")
    if not spec["has_switch"] and (lc.get("train_hybrid_runs", 0) != 0 or lc.get("train_recovery_runs", 0) != 0):
        errors.append(f"[{variant}] non-switch variant contains hybrid/recovery runs in manifest")
    if spec["has_switch"] and lc.get("train_recovery_runs", 0) <= 0:
        errors.append(f"[{variant}] switch variant has 0 recovery runs in manifest")

    split_stats: dict[str, dict[str, Any]] = {}
    for split, fname in (("train", "train.txt"), ("val", "valid.txt")):
        p = exp_dir / fname
        if not p.exists():
            errors.append(f"[{variant}] missing {p}")
            continue
        n_scanned = 0
        n_bbob = 0
        n_scratch = 0
        n_mode = 0
        n_multi_mode = 0
        n_noloss = 0
        n_prefix = 0
        n_best = 0
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if n_scanned >= max_scan_lines:
                    break
                line = line.rstrip("\n")
                if not line:
                    continue
                n_scanned += 1
                text, sep, meta_s = line.partition("\t")
                if "bbob_f" in text:
                    n_bbob += 1
                has_sc = SCRATCH_OPEN in text
                if has_sc:
                    n_scratch += 1
                modes = MODE_RE.findall(text)
                if modes:
                    n_mode += 1
                    if len(modes) > 1:
                        n_multi_mode += 1
                if sep and '"noloss"' in meta_s:
                    n_noloss += 1
                is_pref = not text.endswith("|")
                if is_pref:
                    n_prefix += 1
                is_best = "algorithm:BEST," in text
                if is_best:
                    n_best += 1

                # Collect readable samples from train.txt
                if split == "train":
                    if "algorithm:GP," in text and not is_pref and "GP_full" not in samples:
                        samples["GP_full"] = _shorten_line(line)
                    elif "algorithm:BOBYQA," in text and not is_pref and "BOBYQA_full" not in samples:
                        samples["BOBYQA_full"] = _shorten_line(line)
                    elif is_best and not is_pref and not sep and "BEST_full" not in samples:
                        samples["BEST_full"] = _shorten_line(line)
                    elif is_best and is_pref and not sep and "BEST_prefix" not in samples:
                        samples["BEST_prefix"] = _shorten_line(line)
                    elif is_best and sep and '"noloss"' in meta_s and not is_pref and "BEST_recovery" not in samples:
                        samples["BEST_recovery"] = _shorten_line(line)
                    elif is_best and not is_pref and not sep and len(set(modes)) >= 2 and "BEST_hybrid" not in samples:
                        samples["BEST_hybrid"] = _shorten_line(line)

        split_stats[split] = {
            "scanned": n_scanned,
            "bbob": n_bbob,
            "with_scratch": n_scratch,
            "with_mode": n_mode,
            "with_multi_mode": n_multi_mode,
            "with_noloss": n_noloss,
            "prefix_lines": n_prefix,
        }

        if n_bbob > 0:
            errors.append(f"[{variant}:{split}] BBOB leakage detected ({n_bbob} lines)")
        if not spec["has_ls"] and n_scratch > 0:
            errors.append(f"[{variant}:{split}] unexpected <0> scratchpad in {n_scratch} lines")
        if spec["has_ls"] and n_scratch == 0:
            errors.append(f"[{variant}:{split}] expected <0> scratchpad, found 0")
        if spec["mode_mode"] == "none" and n_mode > 0:
            errors.append(f"[{variant}:{split}] unexpected <1>..<4> mode tokens in {n_mode} lines")
        if spec["mode_mode"] == "move1":
            if n_best > 0 and n_mode == 0:
                errors.append(f"[{variant}:{split}] expected move-1 mode tokens on BEST, found 0")
            if n_multi_mode > 0:
                errors.append(f"[{variant}:{split}] move1 variant has >1 mode token on {n_multi_mode} lines")
        if spec["mode_mode"] == "stride5":
            if n_best > 0 and n_mode == 0:
                errors.append(f"[{variant}:{split}] expected stride-5 mode tokens on BEST, found 0")
            if split == "train" and n_best > 0 and n_multi_mode == 0:
                errors.append(f"[{variant}:{split}] stride-5 variant never emitted >1 mode token in a trajectory")
        if not spec["has_switch"] and n_noloss > 0:
            errors.append(f"[{variant}:{split}] non-switch variant contains noloss metadata in {n_noloss} lines")
        if spec["has_switch"] and split == "train" and n_noloss == 0:
            errors.append(f"[{variant}:{split}] switch variant has 0 noloss recovery lines in scanned sample")
        if split == "val" and n_prefix > 0:
            errors.append(f"[{variant}:val] valid.txt should contain full lines only, found {n_prefix} prefix lines")
        if split == "train" and not spec["has_prefix"] and n_prefix > 0:
            errors.append(f"[{variant}:train] noprefix variant contains {n_prefix} prefix lines")

    out["splits"] = split_stats
    return out, samples


def _decode_mask_snippet(
    tok,
    inp_row: torch.Tensor,
    tgt_row: torch.Tensor,
    flags_row: torch.Tensor,
    init_id: int,
    bar_id: int,
    max_tokens: int = 80,
) -> str:
    """Render a compact token-level [MASK] vs [LOSS] view around the first NOLOSS -> LOSS switch boundary."""
    nl_pos = (flags_row & NOLOSS).nonzero(as_tuple=False).flatten().tolist()
    if not nl_pos:
        return ""
    # Find the transition from NOLOSS to supervised (end of wrong prefix -> switch token)
    end_nl = nl_pos[0]
    for p in nl_pos[1:]:
        if p == end_nl + 1:
            end_nl = p
        else:
            break
    lo = max(0, end_nl - 22)
    hi = min(len(inp_row), end_nl + max_tokens - 22)
    parts: list[str] = []
    cur_state = None
    buf: list[str] = []

    def flush():
        if buf and cur_state is not None:
            parts.append(f"[{cur_state}: {' '.join(buf)}]")
            buf.clear()

    for idx in range(lo, hi):
        # tgt_row[idx] is the supervision target for token at position idx+1 (predicted from inp_row[idx])
        tid = int(inp_row[idx + 1]) if idx + 1 < len(inp_row) else int(tgt_row[idx])
        tval = int(tgt_row[idx])
        piece = tok.processor.id_to_piece(tid).replace("\u2581", "")
        state = "MASK" if tval == -100 else "LOSS"
        if state != cur_state:
            flush()
            cur_state = state
        buf.append(piece or "▁")
    flush()
    return " ".join(parts)


def _verify_packed_variant(
    work: Path,
    tok_dir: Path,
    variant: str,
    spec: dict[str, Any],
    errors: list[str],
    n_blocks_check: int = 32,
) -> tuple[dict[str, Any], str]:
    from litdata.streaming import StreamingDataset, TokensLoader
    from litgpt.tokenizer import Tokenizer

    data_root = work / "tokenized_dataset" / "stage1_v1" / variant
    seq_len = int(spec["seq_len"])
    block_size = seq_len + 1
    bsz = int(spec["bsz"])
    out: dict[str, Any] = {"data_dir": str(data_root), "seq_len": seq_len, "block_size": block_size}
    mask_snippet = ""

    for split in ("train", "valid"):
        idx_path = data_root / split / "index.json"
        if not idx_path.exists():
            errors.append(f"[{variant}] missing packed LitData {idx_path}")
            return out, mask_snippet

    train_blocks, share_8w = _litdata_worker_share(data_root / "train" / "index.json", block_size, bsz, n_workers=8)
    val_blocks, _ = _litdata_worker_share(data_root / "valid" / "index.json", block_size, bsz, n_workers=8)
    epoch_tokens = train_blocks * seq_len
    planned_passes = round(spec["planned_tokens_30m"] / epoch_tokens, 2) if epoch_tokens > 0 else None

    out.update({
        "train_blocks": train_blocks,
        "valid_blocks": val_blocks,
        "epoch_tokens_exact": epoch_tokens,
        "epoch_tokens_B": round(epoch_tokens / 1e9, 3),
        "planned_tokens_30m_B": round(spec["planned_tokens_30m"] / 1e9, 2),
        "planned_passes_30m": planned_passes,
        "litdata_8worker_share": round(share_8w, 4),
    })
    if share_8w < 0.90:
        errors.append(f"[{variant}] 8-worker LitData share {share_8w:.1%} < 90%")

    tok = Tokenizer(tok_dir)
    dm = SyneTuneData(data_path=data_root, mask_until_token="INIT", pad_token_id=2, packed=True)
    dm.connect(tokenizer=tok, batch_size=1, max_seq_length=seq_len)
    masking = dm.masking()
    sids = dm.scratch_ids()
    mode_id_set = set(sids.get("mode_ids", ()))

    ds = StreamingDataset(
        input_dir=str(data_root / "train"),
        item_loader=TokensLoader(block_size=block_size),
        shuffle=False,
    )
    n_avail = len(ds)
    # Scan enough blocks to find NOLOSS examples on switch variants
    scan_limit = min(n_avail, max(n_blocks_check, 256 if spec["has_switch"] else n_blocks_check))
    non_pad_fracs: list[float] = []
    runs_per_block: list[int] = []
    actions_per_block: list[int] = []
    noloss_tokens_seen = 0
    switch_mode_supervised = 0
    switch_mode_masked_bad = 0
    bad_start = 0
    bad_vocab = 0

    for bi in range(scan_limit):
        raw = ds[bi].long().unsqueeze(0)
        ids, flags = split_flags(raw)
        if int(ids[0, 0]) != dm.start_id:
            bad_start += 1
        if int(ids.max()) >= tok.vocab_size or int(ids.min()) < 0:
            bad_vocab += 1

        inp, tgt = ids[:, :-1], ids[:, 1:]
        tgt_flags = flags[:, 1:]
        masked = mask_targets(inp, tgt, flags=tgt_flags, **masking)

        if bi < n_blocks_check:
            non_pad_fracs.append(float((ids != 2).float().mean()))
            run_ids, _ = runs_of(inp, dm.start_id)
            runs_per_block.append(int(run_ids.max()))
            act = int(count_actions(inp, masked, bar_id=dm.bar_id, mask_until_id=dm.mask_until_id, **sids))
            actions_per_block.append(act)

        nl_mask = (tgt_flags & NOLOSS) != 0
        if nl_mask.any():
            noloss_tokens_seen += int(nl_mask.sum())
            # Every NOLOSS target must be -100
            if not bool((masked[nl_mask] == -100).all()):
                errors.append(f"[{variant}] packed block {bi} has NOLOSS target not masked to -100")
                break
            # Check transition right after last contiguous NOLOSS bar -> switch mode token must be supervised
            nl_indices = nl_mask[0].nonzero(as_tuple=False).flatten().tolist()
            # Find end of each contiguous NOLOSS span
            for k_i, pos in enumerate(nl_indices):
                is_span_end = (k_i + 1 == len(nl_indices)) or (nl_indices[k_i + 1] != pos + 1)
                if is_span_end and pos + 1 < tgt.size(1):
                    next_tid = int(tgt[0, pos + 1])
                    if next_tid in mode_id_set:
                        if int(masked[0, pos + 1]) == next_tid:
                            switch_mode_supervised += 1
                        else:
                            switch_mode_masked_bad += 1
            if not mask_snippet:
                mask_snippet = _decode_mask_snippet(tok, inp[0], masked[0], tgt_flags[0], dm.mask_until_id, dm.bar_id)
        if bi >= n_blocks_check and (not spec["has_switch"] or (noloss_tokens_seen > 0 and switch_mode_supervised > 0)):
            break

    if bad_start > 0:
        errors.append(f"[{variant}] {bad_start} packed blocks did not start with search-space token")
    if bad_vocab > 0:
        errors.append(f"[{variant}] {bad_vocab} packed blocks contained out-of-range token IDs")
    if actions_per_block and sum(actions_per_block) == 0:
        errors.append(f"[{variant}] count_actions returned 0 across all checked blocks")
    if spec["has_switch"] and noloss_tokens_seen == 0:
        errors.append(f"[{variant}] found 0 NOLOSS tokens in first {scan_limit} packed train blocks")
    if not spec["has_switch"] and noloss_tokens_seen > 0:
        errors.append(f"[{variant}] non-switch variant has {noloss_tokens_seen} NOLOSS tokens in packed blocks")
    if switch_mode_masked_bad > 0:
        errors.append(f"[{variant}] {switch_mode_masked_bad} switch-step mode tokens were erroneously masked to -100")

    out.update({
        "blocks_sampled": min(n_blocks_check, n_avail),
        "mean_non_pad_frac": round(float(np.mean(non_pad_fracs)), 4) if non_pad_fracs else None,
        "mean_runs_per_block": round(float(np.mean(runs_per_block)), 2) if runs_per_block else None,
        "mean_actions_per_block": round(float(np.mean(actions_per_block)), 1) if actions_per_block else None,
        "noloss_tokens_seen": noloss_tokens_seen,
        "switch_mode_tokens_supervised": switch_mode_supervised,
    })
    return out, mask_snippet


def _render_markdown(report: dict[str, Any], sample_lines: dict[str, dict[str, str]], mask_snippets: dict[str, str]) -> str:
    md: list[str] = []
    status = "PASS" if report["ok"] else "FAILED"
    md.append(f"# Stage-1 Dataset Verification & Inspection (`{status}`)")
    md.append("")
    md.append(f"- **Workspace**: `{report['work']}`")
    md.append(f"- **Errors**: `{len(report['errors'])}`")
    if report["errors"]:
        md.append("")
        md.append("## Errors")
        for e in report["errors"]:
            md.append(f"- {e}")

    base = report["base_corpus"]
    md.append("")
    md.append("## 1. Base Corpus")
    md.append(
        f"- Shards: `{base.get('n_shards_found')}/{base.get('n_tasks')}` | "
        f"`check_report.json ok={base.get('check_report_ok')}` | "
        f"records=`{base.get('n_records')}` | BBOB leakage=`{base.get('bbob_leakage_count')}` | "
        f"`gp_search={base.get('gp_search')}` | `seeds_train={base.get('seeds_train')}`"
    )

    sw = report["switching_corpus"]
    if sw.get("present"):
        md.append("")
        md.append("## 2. Companion Switching Corpus")
        md.append(
            f"- Shards: `{sw.get('n_shards_found')}/{base.get('n_tasks')}` | records=`{sw.get('n_records')}` | "
            f"prefix spot-check=`{sw.get('prefix_spot_checked')}` matched, `{sw.get('prefix_spot_mismatches')}` mismatched | "
            f"`ls_none_rate={sw.get('ls_none_rate')}`"
        )
        md.append(f"- Counts by dim & kind: `{sw.get('counts_by_dim_kind')}`")
        md.append(f"- Hybrid counts: `{sw.get('counts_by_dim_hybrid')}`")
        hvs = sw.get("hybrid_vs_static") or {}
        if hvs:
            md.append("")
            md.append("### Per-(dim, family) Hybrid vs Static Teacher Winner (train)")
            md.append("| Slice | Static Winner | Static `mean_lr` | Best Hybrid | Hybrid `mean_lr` | Gain (Static - Hybrid) |")
            md.append("|---|---|---:|---|---:|---:|")
            for k, v in hvs.items():
                st_lr = f"{v['static_lr']:+.4f}" if v["static_lr"] is not None else "-"
                gn = f"{v['gain_over_static']:+.4f}" if v["gain_over_static"] is not None else "-"
                md.append(f"| `{k}` | `{v['static_winner']}` | {st_lr} | `{v['best_hybrid']}` | {v['hybrid_lr']:+.4f} | {gn} |")

    md.append("")
    md.append("## 3. Six-Variant Exports & Packed LitData Summary")
    md.append("| Variant | Seq | Train Lines | Val Lines | Packed Epoch (B) | Planned 30M (B) | Exact Passes | 8w Share | Non-Pad | Runs/Blk | Acts/Blk | NOLOSS Toks |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for v, info in report["variants"].items():
        lc = info["export"].get("line_counts", {})
        pk = info["packed"]
        md.append(
            f"| `{v}` | {pk.get('seq_len', '-')} | {lc.get('train', 0):,} | {lc.get('val', 0):,} | "
            f"{pk.get('epoch_tokens_B', '-')} | {pk.get('planned_tokens_30m_B', '-')} | "
            f"{pk.get('planned_passes_30m', '-')} | {pk.get('litdata_8worker_share', '-')} | "
            f"{pk.get('mean_non_pad_frac', '-')} | {pk.get('mean_runs_per_block', '-')} | "
            f"{pk.get('mean_actions_per_block', '-')} | {pk.get('noloss_tokens_seen', 0)} |"
        )

    md.append("")
    md.append("## 4. Sample Exported Trajectories (Visual Spot-Check)")
    for v, sl in sample_lines.items():
        if not sl:
            continue
        md.append(f"### `{v}`")
        for kind, text in sl.items():
            md.append(f"- **{kind}**:")
            md.append(f"  ```text\n  {text}\n  ```")

    if mask_snippets:
        md.append("")
        md.append("## 5. Packed Recovery Block Token-Level Loss Masking")
        for v, snip in mask_snippets.items():
            md.append(f"### `{v}` (boundary around wrong-prefix `NOLOSS` -> switch `<1>..<4>` `LOSS`)")
            md.append(f"```text\n{snip}\n```")

    return "\n".join(md) + "\n"


def verify_workspace(
    work: Path,
    variants: list[str],
    *,
    max_scan_lines: int = 200_000,
    n_blocks_check: int = 32,
    prefix_spot_checks: int = 200,
) -> tuple[dict[str, Any], str]:
    errors: list[str] = []
    base_info = _verify_base_corpus(work, errors)
    sw_info = _verify_switching_corpus(work, base_info, errors, prefix_spot_checks=prefix_spot_checks)

    tok_dir = work / "tokenizer_stage1"
    if not (tok_dir / "tokenizer.model").exists():
        errors.append(f"missing Stage-1 tokenizer: {tok_dir / 'tokenizer.model'}")

    var_reports: dict[str, Any] = {}
    sample_lines: dict[str, dict[str, str]] = {}
    mask_snippets: dict[str, str] = {}
    for v in variants:
        if v not in VARIANT_SPECS:
            errors.append(f"unknown variant {v!r}")
            continue
        spec = VARIANT_SPECS[v]
        if spec["has_switch"] and not sw_info.get("present"):
            errors.append(f"[{v}] requires switching corpus at {work / 'switching'}")
        exp_rep, samples = _verify_export_variant(work, v, spec, errors, max_scan_lines=max_scan_lines)
        sample_lines[v] = samples
        pk_rep: dict[str, Any] = {}
        if (tok_dir / "tokenizer.model").exists():
            pk_rep, snip = _verify_packed_variant(work, tok_dir, v, spec, errors, n_blocks_check=n_blocks_check)
            if snip:
                mask_snippets[v] = snip
        var_reports[v] = {"export": exp_rep, "packed": pk_rep}

    report: dict[str, Any] = {
        "ok": len(errors) == 0,
        "work": str(work),
        "errors": errors,
        "base_corpus": base_info,
        "switching_corpus": sw_info,
        "variants": var_reports,
    }
    md = _render_markdown(report, sample_lines, mask_snippets)
    return report, md


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="Stage-1 workspace directory ($WORK)")
    ap.add_argument("--variants", nargs="+", default=list(VARIANT_SPECS.keys()), help="Variants to verify")
    ap.add_argument("--max_scan_lines", type=int, default=200_000, help="Max export lines scanned per split")
    ap.add_argument("--n_blocks_check", type=int, default=32, help="Packed train blocks decoded per variant")
    ap.add_argument("--prefix_spot_checks", type=int, default=200, help="Switching prefix matches to verify vs base corpus")
    ap.add_argument("--out_json", default=None, help="Output JSON report path")
    ap.add_argument("--out_md", default=None, help="Output Markdown visual inspection path")
    a = ap.parse_args(argv)

    work = Path(a.work)
    report, md = verify_workspace(
        work,
        a.variants,
        max_scan_lines=a.max_scan_lines,
        n_blocks_check=a.n_blocks_check,
        prefix_spot_checks=a.prefix_spot_checks,
    )
    if a.out_json:
        p = Path(a.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n")
    if a.out_md:
        p = Path(a.out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md)

    print(f"Stage-1 Dataset Verification: {'OK' if report['ok'] else 'FAILED'} (errors={len(report['errors'])})")
    for e in report["errors"]:
        print(f"  - {e}")
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
