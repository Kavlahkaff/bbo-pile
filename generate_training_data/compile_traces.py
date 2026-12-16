"""Export corpus trajectories to text lines (train.txt, valid.txt). Test functions are never exported.

    python generate_training_data/compile_traces.py --corpus CORPUS --output_path exp/stage1_hybrid \
        --marker --best_mode hybrid --best_margin 0.20 --include_init_prefix --n_prefixes 2 --max_seq_length 1536

One line per trajectory: search-space:{...}...{...},algorithm:<tag>,history:x0,...,x{d-1}*y|...
Lines: every optimizer under its own tag, plus a copy of the selected winner under BEST:
  --best_mode family           empirical (dim, family) winner (or legacy WINNER[family] on 2D v3/v4 corpora)
  --best_mode instance         per-function winner by mean log regret averaged over seeds
  --best_mode hybrid           per-function winner when (runner_up - best) >= --best_margin, else train (dim, family) winner
  --best_mode instance_margin  per-function winner when (runner_up - best) >= --best_margin, else no BEST line
--marker writes the end of the initial design (INIT) into every line.
--include_init_prefix / --n_prefixes add exact inference-matched prefix lines `prompt(y[:m]) + k[m]`
for train trajectories so the model trains on online-normalized prefixes (min(y[:m]) == 0, zero future leakage).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datagen.functions import HELD_OUT, seed_of  # noqa: E402
from datagen.optimizers import WINNER  # noqa: E402
from evaluation.prompt import make_history  # noqa: E402

FILES = {"train": "train", "val": "valid"}
STAGE1_COMPETING_OPTS = ("GP", "BOBYQA", "TURBO", "NM")


def _record_dim(t: dict[str, Any]) -> int:
    if "dim" in t:
        return int(t["dim"])
    if t.get("k"):
        return len(t["k"][0])
    return 2


def tags(t: dict[str, Any], winner: str | None = None) -> list[str]:
    """Return prompt algorithm tags for record `t`.

    winner=None falls back to legacy WINNER[family]; winner="" suppresses the BEST line.
    """
    if winner is None:
        w = WINNER[t["family"]]
    else:
        w = winner
    return [t["opt"]] + (["BEST"] if (w and t["opt"] == w) else [])


def prefix_line(tag: str, k, y, m: int, n_init: int | None, dim: int | None = None) -> str:
    """Exact inference-matched prefix: history 0..m-1 normalized on y[:m], followed by target action k[m]."""
    d = int(dim) if dim is not None else len(k[0])
    target = ",".join(str(v) for v in k[m])
    return make_history(tag, k[:m], y[:m], n_init, dim=d).get_prompt() + target


def lines_of(t: dict[str, Any], a, winner: str | None = None) -> list[str]:
    """Emit full trajectory lines + optional inference-matched prefix lines (train split only)."""
    n_init = t["n_init"] if a.marker else None
    d = _record_dim(t)
    out = [make_history(tag, t["k"], t["y"], n_init, dim=d).get_prompt() for tag in tags(t, winner)]
    include_init = getattr(a, "include_init_prefix", False)
    n_prefixes = getattr(a, "n_prefixes", 0)
    if (include_init or n_prefixes > 0) and t.get("split", "train") == "train":
        n = len(t["y"])
        ms: list[int] = []
        if include_init and t["n_init"] < n:
            ms.append(t["n_init"])
        if n_prefixes > 0 and t["n_init"] + 1 < n:
            pool = np.arange(t["n_init"] + 1, n)
            r = np.random.default_rng(
                seed_of("prefix", getattr(a, "seed", 0), t.get("fid", ""), t.get("seed", 0), t["opt"])
            )
            ms += sorted(r.choice(pool, min(n_prefixes, len(pool)), replace=False).tolist())
        for tag in tags(t, winner):
            for m in ms:
                out.append(prefix_line(tag, t["k"], t["y"], m, n_init, dim=d))
    return out


def instance_winners(records: list[dict[str, Any]]) -> dict[str, str]:
    """Legacy 2D per-fid winner between GP and NM by mean log regret averaged over seeds."""
    by: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for t in records:
        if t["opt"] in ("GP", "NM"):
            by[t["fid"]][t["opt"]].append(float(np.mean(t["lr"])))
    winners = {}
    for fid, opts in by.items():
        assert "GP" in opts and "NM" in opts, f"incomplete GP/NM runs for {fid}"
        winners[fid] = "GP" if np.mean(opts["GP"]) < np.mean(opts["NM"]) else "NM"
    return winners


def _scan_shard_meta(path: Path) -> dict[str, Any]:
    """Pass-1 worker: extract lightweight scoring metadata for train/val records."""
    train_fam: dict[tuple[int, str, str], list[float]] = defaultdict(list)
    fid_scores: dict[tuple[str, int, str, str, str], list[float]] = defaultdict(list)
    is_stage1 = False
    for line in open(path):
        t = json.loads(line)
        split = t["split"]
        if split not in FILES:
            continue
        fam = t["family"]
        assert fam not in HELD_OUT, f"held-out family {fam!r} in {split}"
        assert not fam.startswith("bbob_f"), f"BBOB leakage: {fam!r} in {split}"
        if "dim" in t or t["opt"] in ("BOBYQA", "TURBO"):
            is_stage1 = True
        dim = _record_dim(t)
        opt = t["opt"]
        if opt == "RS":
            continue
        mean_lr = float(t["mean_lr"]) if "mean_lr" in t else float(np.mean(t["lr"]))
        if split == "train":
            train_fam[(dim, fam, opt)].append(mean_lr)
        fid_scores[(split, dim, fam, t["fid"], opt)].append(mean_lr)
    return {
        "is_stage1": is_stage1,
        "train_fam": {k: (float(sum(v)), len(v)) for k, v in train_fam.items()},
        "fid_scores": dict(fid_scores),
    }


def compute_global_labels(
    files: list[Path],
    best_mode: str,
    best_margin: float,
    workers: int,
) -> dict[str, Any]:
    """Pass 1 across all shards: compute train-only (dim, family) winners and per-(split, fid) BEST labels."""
    if workers <= 1 or len(files) <= 1:
        partials = [_scan_shard_meta(f) for f in files]
    else:
        with mp.get_context("spawn").Pool(min(workers, len(files))) as pool:
            partials = pool.map(_scan_shard_meta, files, chunksize=1)

    is_stage1 = any(p["is_stage1"] for p in partials)
    fam_sum: dict[tuple[int, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    fid_map: dict[tuple[str, int, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for p in partials:
        for (dim, fam, opt), (s_val, cnt) in p["train_fam"].items():
            fam_sum[(dim, fam)][opt][0] += s_val
            fam_sum[(dim, fam)][opt][1] += cnt
        for (split, dim, fam, fid, opt), vals in p["fid_scores"].items():
            fid_map[(split, dim, fam, fid)][opt].extend(vals)

    # Empirical (dim, family) winners strictly from train split
    family_winners: dict[tuple[int, str], str] = {}
    for (dim, fam), opt_stats in sorted(fam_sum.items()):
        comp = [o for o in STAGE1_COMPETING_OPTS if o in opt_stats and opt_stats[o][1] > 0]
        if not comp:
            comp = sorted(opt_stats.keys())
        family_winners[(dim, fam)] = min(comp, key=lambda o: opt_stats[o][0] / opt_stats[o][1])

    # Determine per-(split, fid) winner
    fid_winners: dict[tuple[str, str], str] = {}
    label_counts_by_fn: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    margin_kept: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))

    for (split, dim, fam, fid), opt_vals in sorted(fid_map.items()):
        comp = [o for o in STAGE1_COMPETING_OPTS if o in opt_vals]
        if not comp:
            comp = sorted(opt_vals.keys())
        means = {o: float(np.mean(opt_vals[o])) for o in comp}
        ranked = sorted(comp, key=lambda o: means[o])
        best_opt = ranked[0]
        margin = (means[ranked[1]] - means[ranked[0]]) if len(ranked) >= 2 else float("inf")
        kept = margin >= best_margin
        margin_kept[split][str(dim)][0] += int(kept)
        margin_kept[split][str(dim)][1] += 1

        if best_mode == "family":
            w = family_winners[(dim, fam)] if (is_stage1 or fam not in WINNER) else WINNER[fam]
        elif best_mode == "instance":
            w = best_opt
        elif best_mode == "hybrid":
            fallback = family_winners[(dim, fam)] if (dim, fam) in family_winners else WINNER[fam]
            w = best_opt if kept else fallback
        elif best_mode == "instance_margin":
            w = best_opt if kept else ""
        else:
            raise ValueError(f"Unknown best_mode: {best_mode!r}")

        fid_winners[(split, fid)] = w
        label_counts_by_fn[split][str(dim)][w or "OMITTED"] += 1

    label_shares_per_dim: dict[str, dict[str, Any]] = {}
    for split, dim_map in sorted(label_counts_by_fn.items()):
        label_shares_per_dim[split] = {}
        for dim_s, ctr in sorted(dim_map.items(), key=lambda kv: int(kv[0])):
            tot = sum(ctr.values())
            label_shares_per_dim[split][dim_s] = {
                "n_functions": tot,
                "counts": dict(sorted(ctr.items())),
                "shares": {k: round(v / tot, 4) for k, v in sorted(ctr.items())} if tot else {},
            }

    hybrid_kept_rate: dict[str, dict[str, float]] = {}
    for split, dim_map in sorted(margin_kept.items()):
        hybrid_kept_rate[split] = {
            dim_s: round(k_cnt / tot, 4) if tot else 0.0
            for dim_s, (k_cnt, tot) in sorted(dim_map.items(), key=lambda kv: int(kv[0]))
        }

    return {
        "is_stage1": is_stage1,
        "family_winners": {f"d{d}:{fam}": opt for (d, fam), opt in sorted(family_winners.items())},
        "fid_winners": fid_winners,
        "label_shares_per_dim": label_shares_per_dim,
        "margin_kept_rate_per_dim": hybrid_kept_rate,
    }


def process(job):
    """Pass-2 worker: write train/val text lines for one shard using precomputed global winners."""
    path, part, a, fid_winners = job
    n: Counter[str] = Counter()
    line_stats: Counter[str] = Counter()
    with open(f"{part}.train", "w") as tr, open(f"{part}.val", "w") as va:
        for line in open(path):
            t = json.loads(line)
            split = t["split"]
            if split not in FILES:
                continue
            fam = t["family"]
            assert fam not in HELD_OUT, "held-out family in train / val"
            assert not fam.startswith("bbob_f"), "BBOB family in train / val"
            dim = _record_dim(t)
            w = fid_winners[(split, t["fid"])]
            emitted = lines_of(t, a, winner=w)
            n_full = len(tags(t, w))
            fh = tr if split == "train" else va
            for idx_l, l in enumerate(emitted):
                fh.write(l + "\n")
                tag = l.split("algorithm:")[1].split(",")[0]
                n[f"{split}_{fam}_{tag}"] += 1
                if tag == "BEST":
                    n[f"{split}_{fam}_BEST_from_{t['opt']}"] += 1
                line_stats[f"{split}_d{dim}"] += 1
                if split == "train":
                    line_stats["train_full" if idx_l < n_full else "train_prefix"] += 1
    return n, line_stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--output_path", required=True)
    ap.add_argument("--marker", action="store_true", help="mark the end of the initial design")
    ap.add_argument("--include_init_prefix", action="store_true",
                    help="always emit the exact inference-matched prefix at m = n_init (train only)")
    ap.add_argument("--n_prefixes", type=int, default=0,
                    help="number of additional random inference-matched prefixes per train trajectory")
    ap.add_argument("--best_mode", choices=["family", "instance", "hybrid", "instance_margin"], default="family",
                    help="how BEST is labelled: family, instance, hybrid (margin + train family fallback), or instance_margin")
    ap.add_argument("--best_margin", type=float, default=0.20,
                    help="minimum mean_lr margin (runner_up - best) for hybrid / instance_margin modes (default: 0.20)")
    ap.add_argument("--max_seq_length", type=int, default=1536,
                    help="sequence length used for block-token-per-epoch accounting in manifest.json (default: 1536)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    a = ap.parse_args(argv)

    out = Path(a.output_path)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.corpus).glob("traj_*.jsonl"))
    if not files:
        sys.exit(f"no traj_*.jsonl in {a.corpus}")

    # Pass 1: global labels across all shards
    label_info = compute_global_labels(files, a.best_mode, a.best_margin, a.workers)
    fid_winners = label_info["fid_winners"]

    # Pass 2: parallel shard export
    parts = [out / f"_part{n:05d}" for n in range(len(files))]
    jobs = [(f, p, a, fid_winners) for f, p in zip(files, parts)]
    if a.workers <= 1 or len(files) <= 1:
        results = [process(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(min(a.workers, len(files))) as pool:
            results = pool.map(process, jobs, chunksize=1)

    counts = sum((r[0] for r in results), Counter())
    line_stats = sum((r[1] for r in results), Counter())

    rng = np.random.default_rng(a.seed)
    split_line_counts: dict[str, int] = {}
    for split, name in FILES.items():
        lines: list[str] = []
        for p in parts:
            lines += open(f"{p}.{split}").read().splitlines()
            Path(f"{p}.{split}").unlink()
        split_line_counts[split] = len(lines)
        order = rng.permutation(len(lines))
        with open(out / f"{name}.txt", "w") as fh:
            fh.writelines(lines[j] + "\n" for j in order)

    train_lines = split_line_counts.get("train", 0)
    block_tokens = train_lines * int(a.max_seq_length)
    manifest = {
        "args": vars(a),
        "is_stage1": label_info["is_stage1"],
        "family_winners": label_info["family_winners"],
        "label_shares_per_dim": label_info["label_shares_per_dim"],
        "margin_kept_rate_per_dim": label_info["margin_kept_rate_per_dim"],
        "line_counts": {
            "train": train_lines,
            "val": split_line_counts.get("val", 0),
            "train_full": int(line_stats.get("train_full", 0)),
            "train_prefix": int(line_stats.get("train_prefix", 0)),
            "by_split_dim": {
                k: int(v) for k, v in sorted(line_stats.items()) if k not in ("train_full", "train_prefix")
            },
        },
        "block_tokens_per_epoch": {
            "max_seq_length": int(a.max_seq_length),
            "train_block_tokens": int(block_tokens),
            "epochs_at_4_8B": round(4.8e9 / block_tokens, 4) if block_tokens > 0 else 0.0,
            "epochs_at_2_4B": round(2.4e9 / block_tokens, 4) if block_tokens > 0 else 0.0,
        },
        "counts": dict(sorted(counts.items())),
    }
    json.dump(manifest, open(out / "manifest.json", "w"), indent=1)
    print(json.dumps({
        "line_counts": manifest["line_counts"],
        "block_tokens_per_epoch": manifest["block_tokens_per_epoch"],
        "label_shares_per_dim": manifest["label_shares_per_dim"],
    }, indent=1))


if __name__ == "__main__":
    main()
