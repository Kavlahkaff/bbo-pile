"""Export corpus trajectories to text lines (train.txt, valid.txt). Test functions are never exported.

    python generate_training_data/compile_traces.py --corpus CORPUS --output_path exp/stage1 \
        --marker --include_init_prefix --n_prefixes 2 --max_seq_length 1536

One line per trajectory: search-space:{...}...{...},algorithm:<tag>,history:x0,...,x{d-1}*y|...
Lines: every optimizer under its own tag, plus a copy of the family winner's run under BEST. The winner of a (dim, family)
is the optimizer with the lowest mean log regret over the train functions; its lead over the runner-up is in manifest.json.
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


def _record_dim(t: dict[str, Any]) -> int:
    if "dim" in t:
        return int(t["dim"])
    if t.get("k"):
        return len(t["k"][0])
    return 2


def tags(t: dict[str, Any], winner: str | None = None) -> list[str]:
    """Return prompt algorithm tags for record `t`.

    winner=None uses WINNER[family] of the 2D v3/v4 corpora.
    """
    if winner is None:
        w = WINNER[t["family"]]
    else:
        w = winner
    return [t["opt"]] + (["BEST"] if t["opt"] == w else [])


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


def _scan_shard(path: Path) -> dict[tuple[int, str, str], tuple[float, int]]:
    """Pass-1 worker: (dim, family, opt) -> (sum of mean_lr, number of runs) over the train records of one shard."""
    acc: dict[tuple[int, str, str], list] = defaultdict(lambda: [0.0, 0])
    for line in open(path):
        t = json.loads(line)
        if t["split"] not in FILES:
            continue
        fam = t["family"]
        assert fam not in HELD_OUT, f"held-out family {fam!r} in {t['split']}"
        assert not fam.startswith("bbob_f"), f"BBOB leakage: {fam!r} in {t['split']}"
        if t["split"] == "train" and t["opt"] != "RS":
            a = acc[(_record_dim(t), fam, t["opt"])]
            a[0] += float(t["mean_lr"]) if "mean_lr" in t else float(np.mean(t["lr"]))
            a[1] += 1
    return {k: (v[0], v[1]) for k, v in acc.items()}


def family_winners(files: list[Path], workers: int = 1) -> dict[tuple[int, str], dict[str, Any]]:
    """(dim, family) -> winner, runner_up, lead (mean_lr, > 0) and mean_lr per optimizer, from the train split only."""
    if workers <= 1 or len(files) <= 1:
        partials = [_scan_shard(f) for f in files]
    else:
        with mp.get_context("spawn").Pool(min(workers, len(files))) as pool:
            partials = pool.map(_scan_shard, files, chunksize=1)
    acc: dict[tuple[int, str], dict[str, list]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    for p in partials:
        for (dim, fam, opt), (total, n) in p.items():
            acc[(dim, fam)][opt][0] += total
            acc[(dim, fam)][opt][1] += n
    out = {}
    for key, opts in sorted(acc.items()):
        means = {o: v[0] / v[1] for o, v in opts.items()}
        ranked = sorted(means, key=means.get)
        out[key] = {
            "winner": ranked[0],
            "runner_up": ranked[1] if len(ranked) > 1 else None,
            "lead": round(means[ranked[1]] - means[ranked[0]], 4) if len(ranked) > 1 else None,
            "mean_lr": {o: round(means[o], 4) for o in ranked},
        }
    return out


def process(job):
    """Pass-2 worker: write train/val text lines for one shard using the family winners."""
    path, part, a, winners = job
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
            w = winners[(dim, fam)]["winner"]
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

    # Pass 1: family winners across all shards
    winners = family_winners(files, a.workers)
    for (dim, fam), w in winners.items():
        print(f"d={dim} {fam:24} winner {w['winner']:7} lead {w['lead']} over {w['runner_up']}", file=sys.stderr)

    # Pass 2: parallel shard export
    parts = [out / f"_part{n:05d}" for n in range(len(files))]
    jobs = [(f, p, a, winners) for f, p in zip(files, parts)]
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
        "family_winners": {f"d{d}:{fam}": w for (d, fam), w in winners.items()},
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
        "family_winners": {k: w["winner"] for k, w in manifest["family_winners"].items()},
    }, indent=1))


if __name__ == "__main__":
    main()
