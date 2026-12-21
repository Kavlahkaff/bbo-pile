"""Automated evaluation report for Stage-1 multi-dimensional rollouts (test_id & zero-shot BBOB-24).

Usage:
    python -m evaluation.analyze_stage1 --corpus $CORPUS --rollouts "$WORK/rollouts_stage1/RUN_*.jsonl" \
        [--manifest $WORK/export/VARIANT/manifest.json] [--out $WORK/reports_stage1/RUN.txt]

Reports per split (test_id, test_bbob in-budget, test_bbob (4,100) extrapolation) and per dimension:
  - Student vs Teacher mean_lr, final_lr, imitation gap per optimizer (95% bootstrap CI over functions)
  - Selection gap (BEST vs student winner), VBSO gap, Family Oracle gap, Instance Oracle gap
  - Zero-shot BBOB-24 breakdown across the 5 BBOB landscape groups
  - Mode & switching telemetry (move-1 distribution, switch rate, regret of switched vs non-switched runs)
  - Wall-clock latency (ms/trial)
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from datagen.generate_stage1 import STAGE1_COMPETING_TAGS, STAGE1_TAGS


def _boot_ci(vals: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    a = np.asarray(vals, float)
    if len(a) == 0:
        return (float("nan"), float("nan"), float("nan"))
    if len(a) == 1:
        return (float(a[0]), float(a[0]), float(a[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    bm = a[idx].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return float(a.mean()), float(lo), float(hi)


def _load_teachers(corpus: Path, splits: set[str]) -> dict[tuple[str, int, int], dict[tuple[str, int, str], dict[str, Any]]]:
    """Load teacher records for requested splits -> {(split, dim, budget): {(fid, seed, opt): rec}}."""
    out: dict[tuple[str, int, int], dict[tuple[str, int, str], dict[str, Any]]] = defaultdict(dict)
    skip_train = "train" not in splits
    for f in sorted(corpus.glob("traj_*.jsonl")):
        with open(f) as fh:
            for line in fh:
                if skip_train and ('"split": "train"' in line or '"split":"train"' in line):
                    continue
                r = json.loads(line)
                sp = r.get("split")
                if sp not in splits:
                    continue
                key_slice = (sp, int(r["dim"]), int(r["budget"]))
                out[key_slice][(r["fid"], int(r["seed"]), r["opt"])] = {
                    "family": r["family"],
                    "group": r.get("group", r["family"]),
                    "n_init": int(r["n_init"]),
                    "mean_lr": float(r.get("mean_lr", float(np.mean(r["lr"])))),
                    "final_lr": float(r.get("final_lr", r["lr"][-1])),
                }
    return out


def _load_rollouts(patterns: list[str]) -> dict[tuple[str, int, int], dict[tuple[str, int, str], dict[str, Any]]]:
    files: list[str] = []
    for pat in patterns:
        matched = sorted(glob.glob(pat))
        files.extend(matched if matched else ([pat] if Path(pat).exists() else []))
    out: dict[tuple[str, int, int], dict[tuple[str, int, str], dict[str, Any]]] = defaultdict(dict)
    for f in files:
        with open(f) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                sp = r.get("split", "test_bbob" if r["family"].startswith("bbob_f") else "test_id")
                key_slice = (sp, int(r["dim"]), int(r["budget"]))
                out[key_slice][(r["fid"], int(r["seed"]), r["tag"])] = r
    return out


def analyze(
    corpus: Path,
    rollout_patterns: list[str],
    manifest_path: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    rollouts = _load_rollouts(rollout_patterns)
    if not rollouts:
        raise SystemExit(f"No rollout records found for patterns: {rollout_patterns}")

    needed_splits = {sp for sp, _, _ in rollouts.keys()}
    teachers = _load_teachers(corpus, needed_splits)

    fam_winners: dict[tuple[int, str], str] = {}
    if manifest_path is not None and manifest_path.exists():
        man = json.loads(manifest_path.read_text())
        for k, v in (man.get("family_winners") or {}).items():
            # key format "d2:gp_rff"
            d_s, fam = k.split(":", 1)
            fam_winners[(int(d_s.lstrip("d")), fam)] = str(v["winner"])

    lines: list[str] = []
    report: dict[str, Any] = {"slices": {}}

    for sl_key in sorted(rollouts.keys()):
        split, dim, budget = sl_key
        s_map = rollouts[sl_key]
        t_map = teachers.get(sl_key, {})
        label = f"{split} d={dim} B={budget}"
        if split == "test_bbob" and dim == 4 and budget == 100:
            label += " [BUDGET EXTRAPOLATION]"
        lines.append("=" * 96)
        lines.append(label)
        lines.append("=" * 96)

        # Pair (fid, seed) instances present in student:BEST (or any student tag)
        pairs = sorted({(fid, sd) for fid, sd, _ in s_map.keys()})
        tags_present = sorted({tag for _, _, tag in s_map.keys()})
        competing = [o for o in STAGE1_COMPETING_TAGS if any((fid, sd, o) in t_map for fid, sd in pairs)]

        # Teacher summary & oracles on matched pairs
        t_means: dict[str, float] = {}
        for o in STAGE1_TAGS:
            vs = [t_map[(fid, sd, o)]["mean_lr"] for fid, sd in pairs if (fid, sd, o) in t_map]
            if vs:
                t_means[o] = float(np.mean(vs))
        vbso_opt = min(competing, key=lambda o: t_means[o]) if competing else None
        vbso_lr = t_means[vbso_opt] if vbso_opt else float("nan")

        inst_oracle_map: dict[tuple[str, int], tuple[str, float]] = {}
        by_fam_t: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for fid, sd in pairs:
            avail = {o: t_map[(fid, sd, o)]["mean_lr"] for o in competing if (fid, sd, o) in t_map}
            if len(avail) == len(competing) and avail:
                w = min(avail, key=avail.get)
                inst_oracle_map[(fid, sd)] = (w, avail[w])
                fam = t_map[(fid, sd, w)]["family"]
                for o, v in avail.items():
                    by_fam_t[fam][o].append(v)

        # Determine family winner (from manifest for test_id, or empirical teacher winner for BBOB/fallback)
        slice_fam_win = {}
        for fam, od in by_fam_t.items():
            if (dim, fam) in fam_winners:
                slice_fam_win[fam] = fam_winners[(dim, fam)]
            else:
                slice_fam_win[fam] = min(od, key=lambda o: float(np.mean(od[o])))

        inst_oracle_lr = float(np.mean([v for _, v in inst_oracle_map.values()])) if inst_oracle_map else float("nan")
        fam_oracle_vals = [
            t_map[(fid, sd, slice_fam_win[t_map[(fid, sd, competing[0])]["family"]])]["mean_lr"]
            for fid, sd in pairs
            if (fid, sd) in inst_oracle_map and t_map[(fid, sd, competing[0])]["family"] in slice_fam_win
        ]
        fam_oracle_lr = float(np.mean(fam_oracle_vals)) if fam_oracle_vals else float("nan")

        # Student summary per tag
        s_summary: dict[str, dict[str, Any]] = {}
        lines.append(f"{'Tag':<10} {'N':>5} {'Student':>9} {'Teacher':>9} {'ImitGap [95% CI]':>26} {'Final':>8} {'ms/tr':>7}")
        lines.append("-" * 80)
        for tag in tags_present:
            recs = [s_map[(fid, sd, tag)] for fid, sd in pairs if (fid, sd, tag) in s_map]
            s_mean = float(np.mean([r["mean_lr"] for r in recs]))
            s_final = float(np.mean([r["final_lr"] for r in recs]))
            ms_tr = float(np.mean([r.get("elapsed_ms", 0.0) / max(budget - r["n_init"], 1) for r in recs]))
            t_val = t_means.get(tag, float("nan"))
            ci_str = "-"
            gap_ci = None
            if tag in t_means:
                by_fid: dict[str, list[float]] = defaultdict(list)
                for fid, sd in pairs:
                    if (fid, sd, tag) in s_map and (fid, sd, tag) in t_map:
                        by_fid[fid].append(s_map[(fid, sd, tag)]["mean_lr"] - t_map[(fid, sd, tag)]["mean_lr"])
                if by_fid:
                    m, lo, hi = _boot_ci([float(np.mean(v)) for v in by_fid.values()])
                    gap_ci = [round(m, 4), round(lo, 4), round(hi, 4)]
                    ci_str = f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            s_summary[tag] = {"n": len(recs), "mean_lr": round(s_mean, 4), "final_lr": round(s_final, 4), "gap_ci": gap_ci, "ms_per_trial": round(ms_tr, 2)}
            t_str = f"{t_val:+.3f}" if np.isfinite(t_val) else "    -"
            lines.append(f"{tag:<10} {len(recs):5d} {s_mean:+9.3f} {t_str:>9} {ci_str:>26} {s_final:+8.3f} {ms_tr:7.2f}")

        # BEST selection vs VBSO / FamOracle / InstOracle / student:<fam_winner>
        best_summary: dict[str, Any] = {}
        if "BEST" in s_summary:
            best_lr = s_summary["BEST"]["mean_lr"]
            best_summary["vs_vbso"] = round(best_lr - vbso_lr, 4) if np.isfinite(vbso_lr) else None
            best_summary["vs_fam_oracle"] = round(best_lr - fam_oracle_lr, 4) if np.isfinite(fam_oracle_lr) else None
            best_summary["vs_inst_oracle"] = round(best_lr - inst_oracle_lr, 4) if np.isfinite(inst_oracle_lr) else None

            # Paired selection gap (BEST - student:fam_winner)
            sel_by_fid: dict[str, list[float]] = defaultdict(list)
            for fid, sd in pairs:
                if (fid, sd, "BEST") not in s_map:
                    continue
                fam = s_map[(fid, sd, "BEST")]["family"]
                fw = slice_fam_win.get(fam)
                if fw and (fid, sd, fw) in s_map:
                    sel_by_fid[fid].append(s_map[(fid, sd, "BEST")]["mean_lr"] - s_map[(fid, sd, fw)]["mean_lr"])
            if sel_by_fid:
                sm, slo, shi = _boot_ci([float(np.mean(v)) for v in sel_by_fid.values()])
                best_summary["selection_gap_ci"] = [round(sm, 4), round(slo, 4), round(shi, 4)]

            lines.append("")
            lines.append(
                f"  BEST={best_lr:+.3f} | VBSO({vbso_opt})={vbso_lr:+.3f} (BEST-VBSO={best_lr - vbso_lr:+.3f}) | "
                f"FamOracle={fam_oracle_lr:+.3f} (gap {best_lr - fam_oracle_lr:+.3f}) | "
                f"InstOracle={inst_oracle_lr:+.3f} (gap {best_lr - inst_oracle_lr:+.3f})"
            )
            if "selection_gap_ci" in best_summary:
                sm, slo, shi = best_summary["selection_gap_ci"]
                lines.append(f"  Selection gap (student:BEST - student:fam_winner): {sm:+.3f} [{slo:+.3f}, {shi:+.3f}]")

            # Mode & switching telemetry
            best_recs = [s_map[(fid, sd, "BEST")] for fid, sd in pairs if (fid, sd, "BEST") in s_map]
            mode_recs = [r for r in best_recs if r.get("modes")]
            if mode_recs:
                first_modes: Counter[str] = Counter()
                acc_fam, acc_inst = [], []
                switched_lrs, unswitched_lrs = [], []
                n_switches_list = []
                for r in mode_recs:
                    ordered = [m for _, m in sorted(((int(k), v) for k, v in r["modes"].items()))]
                    m0 = ordered[0]
                    first_modes[m0] += 1
                    fw = slice_fam_win.get(r["family"])
                    if fw:
                        acc_fam.append(m0 == fw)
                    iw = inst_oracle_map.get((r["fid"], int(r["seed"])))
                    if iw:
                        acc_inst.append(m0 == iw[0])
                    n_sw = sum(1 for a, b in zip(ordered, ordered[1:]) if a != b)
                    n_switches_list.append(n_sw)
                    if n_sw > 0:
                        switched_lrs.append(r["mean_lr"])
                    else:
                        unswitched_lrs.append(r["mean_lr"])
                sw_rate = float(np.mean([x > 0 for x in n_switches_list]))
                m_dist = {k: round(v / len(mode_recs), 4) for k, v in sorted(first_modes.items())}
                best_summary["mode_telemetry"] = {
                    "n": len(mode_recs),
                    "first_mode_dist": m_dist,
                    "acc_vs_fam_winner": round(float(np.mean(acc_fam)), 4) if acc_fam else None,
                    "acc_vs_inst_winner": round(float(np.mean(acc_inst)), 4) if acc_inst else None,
                    "switch_rate": round(sw_rate, 4),
                    "mean_switches": round(float(np.mean(n_switches_list)), 3),
                    "mean_lr_switched": round(float(np.mean(switched_lrs)), 4) if switched_lrs else None,
                    "mean_lr_unswitched": round(float(np.mean(unswitched_lrs)), 4) if unswitched_lrs else None,
                }
                dist_s = ", ".join(f"{k}:{v*100:.1f}%" for k, v in m_dist.items())
                lines.append(
                    f"  Mode telemetry: first=[{dist_s}] | acc_fam={best_summary['mode_telemetry']['acc_vs_fam_winner']} "
                    f"| acc_inst={best_summary['mode_telemetry']['acc_vs_inst_winner']} | switch_rate={sw_rate*100:.1f}%"
                )

            # BBOB group breakdown
            if split == "test_bbob":
                by_grp: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
                for fid, sd in pairs:
                    if (fid, sd, "BEST") not in s_map:
                        continue
                    grp = s_map[(fid, sd, "BEST")]["group"]
                    by_grp[grp]["BEST"].append(s_map[(fid, sd, "BEST")]["mean_lr"])
                    for o in competing:
                        if (fid, sd, o) in t_map:
                            by_grp[grp][f"t:{o}"].append(t_map[(fid, sd, o)]["mean_lr"])
                lines.append("  BBOB-24 by group (student:BEST vs real teachers):")
                grp_out = {}
                for grp in ("separable", "low_mod_cond", "high_cond_uni", "multi_global", "multi_weak"):
                    if grp not in by_grp:
                        continue
                    bm = float(np.mean(by_grp[grp]["BEST"]))
                    ts = {o: float(np.mean(by_grp[grp][f"t:{o}"])) for o in competing if by_grp[grp][f"t:{o}"]}
                    best_t = min(ts, key=ts.get) if ts else "-"
                    best_tv = ts[best_t] if ts else float("nan")
                    grp_out[grp] = {"BEST": round(bm, 4), "best_teacher": best_t, "best_teacher_lr": round(best_tv, 4)}
                    lines.append(f"    {grp:<14s}: BEST={bm:+.3f} | best teacher {best_t}={best_tv:+.3f} (gap {bm - best_tv:+.3f})")
                best_summary["bbob_groups"] = grp_out

        report["slices"][f"{split}|d{dim}|b{budget}"] = {
            "n_pairs": len(pairs),
            "teachers": {o: round(v, 4) for o, v in t_means.items()},
            "vbso": {"opt": vbso_opt, "mean_lr": round(vbso_lr, 4) if np.isfinite(vbso_lr) else None},
            "fam_oracle": round(fam_oracle_lr, 4) if np.isfinite(fam_oracle_lr) else None,
            "inst_oracle": round(inst_oracle_lr, 4) if np.isfinite(inst_oracle_lr) else None,
            "students": s_summary,
            "best": best_summary,
        }

    return "\n".join(lines) + "\n", report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="Stage-1 corpus directory containing teacher traj_*.jsonl")
    ap.add_argument("--rollouts", nargs="+", required=True, help="Rollout jsonl file(s) or glob pattern(s)")
    ap.add_argument("--manifest", default=None, help="Optional export manifest.json for train family winners")
    ap.add_argument("--out", default=None, help="Optional output path for .txt report (.json written alongside)")
    a = ap.parse_args(argv)

    txt, rep = analyze(Path(a.corpus), a.rollouts, Path(a.manifest) if a.manifest else None)
    print(txt)
    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)
        p.with_suffix(".json").write_text(json.dumps(rep, indent=2) + "\n")


if __name__ == "__main__":
    main()
