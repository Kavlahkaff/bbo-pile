"""Validate Stage-1 multi-dimensional corpus before export/tokenization.

Usage:
    python -m datagen.check_stage1 $WORK/corpus --out $WORK/check_report.json
    python -m datagen.check_stage1 /tmp/stage1_smoke --smoke

Checks (exits non-zero on any failure):
  1. 100% completeness for every expected (split, dim, budget, family, opt) and zero duplicate keys.
  2. Strict zero BBOB leakage (no bbob_f* in train/val/test_id) and disjoint indices across train/val/test_id.
  3. Trajectory integrity: lengths, coordinate bounds [0..999], n_init bounds, finite y/lr, below_lo_rate < 0.01.

Diagnostics reported (stdout + JSON):
  - Per-dimension winner shares and best fixed optimizer (SBS) per dimension on train/val/test_id.
  - Per-(dim, family) winner and mean_lr on val and test_id.
  - Cross-seed unbiased VBS-SBS gain and per-teacher LOO marginal drop on val and test_id.
  - Held-out BBOB-24 teacher baselines, separating in-budget slices from (4, 100) budget extrapolation.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from datagen.corpus import read
from datagen.generate_stage1 import STAGE1_COMPETING_TAGS, stage1_spec


def _compute_sbs_and_win_shares(
    by_fid_seed: dict[tuple[int, str, str], dict[str, dict[int, float]]],
    competing: list[str],
) -> dict[str, Any]:
    """Compute per-dimension SBS (best fixed optimizer), mean_lr table, and per-function winner shares."""
    by_dim: dict[int, list[tuple[str, str, dict[str, dict[int, float]]]]] = defaultdict(list)
    for (dim, fam, fid), opt_seeds in by_fid_seed.items():
        by_dim[dim].append((fam, fid, opt_seeds))

    out: dict[str, Any] = {}
    for dim in sorted(by_dim):
        items = by_dim[dim]
        opt_vals: dict[str, list[float]] = defaultdict(list)
        win_counts: Counter[str] = Counter()
        fam_opt_vals: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

        for fam, _fid, opt_seeds in items:
            fid_means: dict[str, float] = {}
            for o in competing:
                if o in opt_seeds and opt_seeds[o]:
                    vals = list(opt_seeds[o].values())
                    m = float(np.mean(vals))
                    fid_means[o] = m
                    opt_vals[o].extend(vals)
                    fam_opt_vals[fam][o].extend(vals)
            if len(fid_means) == len(competing):
                winner = min(competing, key=lambda o: fid_means[o])
                win_counts[winner] += 1

        mean_lr_by_opt = {o: round(float(np.mean(opt_vals[o])), 4) for o in competing if opt_vals[o]}
        sbs_opt = min(mean_lr_by_opt, key=lambda o: mean_lr_by_opt[o]) if mean_lr_by_opt else None
        n_wins = sum(win_counts.values())
        win_shares = {
            o: round(win_counts[o] / n_wins, 4) if n_wins > 0 else 0.0
            for o in competing
        }

        # Unbiased cross-seed VBS vs SBS and leave-one-out drop (when >= 2 seeds)
        xseed_vbs_vals: list[float] = []
        xseed_loo_vals: dict[str, list[float]] = {o: [] for o in competing}
        for _fam, _fid, opt_seeds in items:
            if not all(o in opt_seeds for o in competing):
                continue
            common_seeds = sorted(set.intersection(*(set(opt_seeds[o].keys()) for o in competing)))
            if len(common_seeds) < 2:
                continue
            for eval_s in common_seeds:
                train_s = [s for s in common_seeds if s != eval_s]
                tr_means = {o: float(np.mean([opt_seeds[o][s] for s in train_s])) for o in competing}
                w_all = min(competing, key=lambda o: tr_means[o])
                xseed_vbs_vals.append(opt_seeds[w_all][eval_s])
                for drop_o in competing:
                    rem = [o for o in competing if o != drop_o]
                    if rem:
                        w_rem = min(rem, key=lambda o: tr_means[o])
                        xseed_loo_vals[drop_o].append(opt_seeds[w_rem][eval_s])

        xseed_vbs = round(float(np.mean(xseed_vbs_vals)), 4) if xseed_vbs_vals else None
        sbs_val = mean_lr_by_opt[sbs_opt] if sbs_opt is not None else None
        vbs_gain = round(float(sbs_val - xseed_vbs), 4) if (sbs_val is not None and xseed_vbs is not None) else None
        loo_drop = {
            o: round(float(np.mean(xseed_loo_vals[o]) - xseed_vbs), 4)
            for o in competing
            if xseed_loo_vals[o] and xseed_vbs is not None
        }

        per_family = {}
        for fam in sorted(fam_opt_vals):
            fm = {o: round(float(np.mean(fam_opt_vals[fam][o])), 4) for o in competing if fam_opt_vals[fam][o]}
            fw = min(fm, key=lambda o: fm[o]) if fm else None
            per_family[fam] = {"winner": fw, "mean_lr": fm}

        out[str(dim)] = {
            "n_functions": len(items),
            "sbs_opt": sbs_opt,
            "sbs_mean_lr": sbs_val,
            "mean_lr_by_opt": mean_lr_by_opt,
            "winner_shares": win_shares,
            "xseed_vbs_mean_lr": xseed_vbs,
            "xseed_vbs_gain_over_sbs": vbs_gain,
            "loo_marginal_drop": loo_drop,
            "per_family": per_family,
        }
    return out


def _compute_bbob_summary(
    bbob_rows: dict[tuple[int, int], dict[str, list[float]]],
    extrap_slices: set[tuple[int, int]],
    all_tags: list[str],
) -> dict[str, Any]:
    """Summarize held-out BBOB-24 teacher baselines, separating in-budget vs budget-extrapolation slices."""
    in_budget: dict[str, Any] = {}
    budget_extrap: dict[str, Any] = {}

    for dim, budget in sorted(bbob_rows):
        opt_map = bbob_rows[(dim, budget)]
        means = {o: round(float(np.mean(opt_map[o])), 4) for o in all_tags if opt_map.get(o)}
        comp = {o: v for o, v in means.items() if o != "RS"}
        sbs_opt = min(comp, key=lambda o: comp[o]) if comp else None
        entry = {
            "dim": dim,
            "budget": budget,
            "n_runs_per_opt": {o: len(opt_map[o]) for o in all_tags if opt_map.get(o)},
            "sbs_opt": sbs_opt,
            "sbs_mean_lr": comp[sbs_opt] if sbs_opt else None,
            "mean_lr_by_opt": means,
        }
        key = f"d{dim}_b{budget}"
        if (dim, budget) in extrap_slices:
            entry["note"] = "budget extrapolation (exceeds trained d=4 budget of 75)"
            budget_extrap[key] = entry
        else:
            in_budget[key] = entry

    return {"in_budget": in_budget, "budget_extrapolation": budget_extrap}


def check_corpus(
    corpus_dir: str | Path,
    *,
    spec: dict[str, Any] | None = None,
    max_below_lo_rate: float = 0.01,
) -> dict[str, Any]:
    """Validate Stage-1 corpus and return full structured report."""
    corpus_path = Path(corpus_dir)
    if spec is None:
        spec_file = corpus_path / "corpus_spec.json"
        if spec_file.exists():
            spec = json.loads(spec_file.read_text())["spec"]
        else:
            spec = stage1_spec()

    expected_tags = list(spec["tags"])
    competing_tags = [t for t in STAGE1_COMPETING_TAGS if t in expected_tags]
    extrap_slices = {(int(d), int(b)) for d, b in spec.get("bbob_extrap_slices", [(4, 100)])}

    counts: Counter[tuple[str, int, int, str, str]] = Counter()
    seen_keys: set[tuple[str, str, int, int, str]] = set()
    indices_by_split: dict[str, set[tuple[int, str, int]]] = defaultdict(set)

    # Split -> (dim, fam, fid) -> opt -> seed -> mean_lr
    by_split_fid: dict[str, dict[tuple[int, str, str], dict[str, dict[int, float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )
    bbob_rows: dict[tuple[int, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    errors: list[str] = []
    n_total = 0
    n_below_lo = 0
    n_bbob_leakage = 0
    state_counts: Counter[str] = Counter()
    ls_steps_total: Counter[str] = Counter()
    ls_steps_none: Counter[str] = Counter()

    for rec in read(corpus_path):
        n_total += 1
        split = rec["split"]
        fam = rec["family"]
        fid = rec["fid"]
        dim = int(rec["dim"])
        budget = int(rec["budget"])
        seed = int(rec["seed"])
        opt = rec["opt"]
        idx = int(rec["i"])

        key = (split, fid, budget, seed, opt)
        if key in seen_keys:
            errors.append(f"duplicate record key {key}")
            if len(errors) >= 50:
                break
            continue
        seen_keys.add(key)

        if fam.startswith("bbob_f") and split != "test_bbob":
            n_bbob_leakage += 1
            errors.append(f"BBOB leakage: {fam} found in split={split!r} ({fid})")

        counts[(split, dim, budget, fam, opt)] += 1
        indices_by_split[split].add((dim, fam, idx))

        # Integrity checks
        k = rec["k"]
        y = rec["y"]
        lr = rec["lr"]
        n_init = int(rec["n_init"])
        n_lo, n_hi = dim + 3, min(2 * dim + 6, 20)
        if not (len(k) == len(y) == len(lr) == budget):
            errors.append(f"length mismatch for {key}: len(k)={len(k)}, len(y)={len(y)}, len(lr)={len(lr)}, budget={budget}")
        elif any(len(pt) != dim for pt in k):
            errors.append(f"coordinate dim mismatch for {key}")
        elif any((not isinstance(c, int)) or c < 0 or c > 999 for pt in k for c in pt):
            errors.append(f"coordinate out of [0, 999] for {key}")
        if not (n_lo <= n_init <= n_hi):
            errors.append(f"n_init={n_init} outside [{n_lo}, {n_hi}] for {key}")
        if not all(math.isfinite(float(v)) for v in y) or not all(math.isfinite(float(v)) for v in lr):
            errors.append(f"non-finite y or lr for {key}")

        state = rec.get("state")
        if isinstance(state, dict):
            state_counts[opt] += 1
            want_steps = budget - n_init
            for s_key in ("ls", "tr_len", "yj_lambda"):
                if s_key in state:
                    seq = state[s_key]
                    if not isinstance(seq, list) or len(seq) != want_steps:
                        errors.append(f"state.{s_key} length mismatch for {key}: got {len(seq) if isinstance(seq, list) else type(seq).__name__}, want {want_steps}")
                    elif s_key == "ls":
                        ls_steps_total[opt] += len(seq)
                        for entry in seq:
                            if entry is None:
                                ls_steps_none[opt] += 1
                            elif not isinstance(entry, list) or len(entry) != dim or any((not math.isfinite(float(v))) or float(v) <= 0 for v in entry):
                                errors.append(f"invalid state.ls entry for {key}: {entry}")
                                break
                    elif s_key == "tr_len":
                        for entry in seq:
                            if entry is not None and ((not math.isfinite(float(entry))) or float(entry) <= 0):
                                errors.append(f"invalid state.tr_len entry for {key}: {entry}")
                                break

        if rec.get("below_lo", False):
            n_below_lo += 1

        mean_lr = float(rec.get("mean_lr", float(np.mean(lr))))
        if split in ("train", "val", "test_id"):
            by_split_fid[split][(dim, fam, fid)][opt][seed] = mean_lr
        elif split == "test_bbob":
            bbob_rows[(dim, budget)][opt].append(mean_lr)

    # 1. Disjoint index check across train / val / test_id
    for s1, s2 in (("train", "val"), ("train", "test_id"), ("val", "test_id")):
        overlap = indices_by_split[s1] & indices_by_split[s2]
        if overlap:
            errors.append(f"index overlap between {s1} and {s2}: {len(overlap)} shared instances (e.g. {next(iter(overlap))})")

    # 2. Completeness check against spec
    missing_entries: list[str] = []
    s_tr, s_ev, n_ev = int(spec["seeds_train"]), int(spec["seeds_eval"]), int(spec["n_eval"])

    expected_counts: dict[tuple[str, int, int, str, str], int] = {}
    for dim, budget in spec["bbob_slices"]:
        for fam in spec["bbob_families"]:
            for tag in expected_tags:
                expected_counts[("test_bbob", int(dim), int(budget), fam, tag)] = n_ev * s_ev
    for split in ("test_id", "val"):
        for dim, budget in spec["eval_slices"]:
            for fam in spec["proc_families"]:
                for tag in expected_tags:
                    expected_counts[(split, int(dim), int(budget), fam, tag)] = n_ev * s_ev
    for dim, budget, n_fn in spec["train_slices"]:
        for fam in spec["proc_families"]:
            for tag in expected_tags:
                expected_counts[("train", int(dim), int(budget), fam, tag)] = int(n_fn) * s_tr

    for k_exp, want in expected_counts.items():
        got = counts.get(k_exp, 0)
        if got != want:
            missing_entries.append(f"{k_exp}: got {got}, expected {want}")
    extra_keys = set(counts.keys()) - set(expected_counts.keys())
    for k_extra in sorted(extra_keys):
        missing_entries.append(f"unexpected slice {k_extra}: count={counts[k_extra]}")

    if missing_entries:
        errors.append(f"{len(missing_entries)} completeness mismatches (first 10: {missing_entries[:10]})")

    below_lo_rate = (n_below_lo / n_total) if n_total > 0 else 0.0
    if below_lo_rate >= max_below_lo_rate:
        errors.append(f"below_lo_rate={below_lo_rate:.4f} >= threshold {max_below_lo_rate}")

    split_summaries = {
        split: _compute_sbs_and_win_shares(by_split_fid[split], competing_tags)
        for split in ("train", "val", "test_id")
        if by_split_fid.get(split)
    }
    bbob_summary = _compute_bbob_summary(bbob_rows, extrap_slices, expected_tags)

    state_summary = {
        opt: {
            "records_with_state": int(state_counts[opt]),
            "ls_steps": int(ls_steps_total[opt]),
            "ls_none_rate": round(ls_steps_none[opt] / ls_steps_total[opt], 5) if ls_steps_total[opt] else None,
        }
        for opt in sorted(state_counts)
    }

    ok = len(errors) == 0 and n_total > 0
    return {
        "ok": ok,
        "corpus": str(corpus_path),
        "n_records": n_total,
        "bbob_leakage_count": n_bbob_leakage,
        "below_lo_rate": round(below_lo_rate, 6),
        "state_summary": state_summary,
        "errors": errors,
        "split_summaries": split_summaries,
        "held_out_bbob": bbob_summary,
    }


def _print_summary(report: dict[str, Any]) -> None:
    print(f"Stage-1 Corpus Check: {'OK' if report['ok'] else 'FAILED'} "
          f"(records={report['n_records']:,}, bbob_leakage={report['bbob_leakage_count']}, "
          f"below_lo_rate={report['below_lo_rate']:.5f})")
    if report["errors"]:
        print("ERRORS:")
        for e in report["errors"]:
            print(f"  - {e}")

    for split in ("train", "val", "test_id"):
        if split not in report["split_summaries"]:
            continue
        print(f"\n=== Split: {split} (per-dimension SBS & winner shares) ===")
        for dim, info in report["split_summaries"][split].items():
            shares_str = ", ".join(f"{o}:{100*v:.1f}%" for o, v in info["winner_shares"].items())
            means_str = ", ".join(f"{o}:{v:+.3f}" for o, v in info["mean_lr_by_opt"].items())
            print(
                f"  d={dim} (n={info['n_functions']}): SBS={info['sbs_opt']} ({info['sbs_mean_lr']:+.3f}) | "
                f"xseed_VBS={info['xseed_vbs_mean_lr']} (gain={info['xseed_vbs_gain_over_sbs']}) | "
                f"win_shares=[{shares_str}] | mean_lr=[{means_str}]"
            )
            if info["loo_marginal_drop"]:
                loo_str = ", ".join(f"{o}:{v:+.4f}" for o, v in info["loo_marginal_drop"].items())
                print(f"    LOO drop: [{loo_str}]")

    bbob = report["held_out_bbob"]
    if bbob["in_budget"] or bbob["budget_extrapolation"]:
        print("\n=== Held-out BBOB-24 Functions (in-budget) ===")
        for key, info in bbob["in_budget"].items():
            means_str = ", ".join(f"{o}:{v:+.3f}" for o, v in info["mean_lr_by_opt"].items())
            print(f"  {key}: SBS={info['sbs_opt']} ({info['sbs_mean_lr']:+.3f}) | mean_lr=[{means_str}]")
        if bbob["budget_extrapolation"]:
            print("\n=== Held-out BBOB-24 Functions (BUDGET EXTRAPOLATION — reported separately) ===")
            for key, info in bbob["budget_extrapolation"].items():
                means_str = ", ".join(f"{o}:{v:+.3f}" for o, v in info["mean_lr_by_opt"].items())
                print(f"  {key} [{info['note']}]: SBS={info['sbs_opt']} ({info['sbs_mean_lr']:+.3f}) | mean_lr=[{means_str}]")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", help="Path to Stage-1 corpus directory")
    ap.add_argument("--smoke", action="store_true", help="Validate against smoke spec if corpus_spec.json is absent")
    ap.add_argument("--seeds_train", type=int, default=2)
    ap.add_argument("--seeds_eval", type=int, default=3)
    ap.add_argument("--no_bbob", action="store_true")
    ap.add_argument("--max_below_lo_rate", type=float, default=0.01)
    ap.add_argument("--out", default=None, help="Optional JSON path to save full check report")
    a = ap.parse_args(argv)

    corpus_path = Path(a.corpus)
    spec = None
    if not (corpus_path / "corpus_spec.json").exists():
        spec = stage1_spec(
            smoke=a.smoke,
            seeds_train=a.seeds_train,
            seeds_eval=a.seeds_eval,
            include_bbob=not a.no_bbob,
        )

    report = check_corpus(corpus_path, spec=spec, max_below_lo_rate=a.max_below_lo_rate)
    _print_summary(report)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=2) + "\n")
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
