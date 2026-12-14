"""Export corpus trajectories to text lines (train.txt, valid.txt). Test functions are never exported.
    python generate_training_data/compile_traces.py --corpus CORPUS --output_path exp/log [--marker]
One line per trajectory: search-space:{...}{...},algorithm:<tag>,history:x0,x1*y|...
Lines: every optimizer under its own tag (GP, NM, RS), and a copy of the winner under BEST:
  --best_mode family    family-level winner (GP on gp, NM on the others)
  --best_mode instance  per-function winner (lower mean log regret of GP vs NM averaged over seeds)
--marker writes the end of the initial design (INIT) into every line.
--include_init_prefix / --n_prefixes add exact inference-matched prefix lines `prompt(y[:m]) + k0,k1`
for train trajectories so the model trains on online-normalized prefixes (min(y[:m]) == 0, zero future leakage)."""
import argparse
import json
import multiprocessing as mp
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datagen.functions import HELD_OUT, seed_of  # noqa: E402
from datagen.optimizers import WINNER  # noqa: E402
from evaluation.prompt import make_history  # noqa: E402

FILES = {"train": "train", "val": "valid"}


def tags(t, winner=None):
    w = WINNER[t["family"]] if winner is None else winner
    return [t["opt"]] + (["BEST"] if t["opt"] == w else [])


def prefix_line(tag, k, y, m, n_init):
    """Exact inference-matched prefix: history of trials 0..m-1 normalized on y[:m], followed by target action k[m]."""
    return make_history(tag, k[:m], y[:m], n_init).get_prompt() + f"{k[m][0]},{k[m][1]}"


def lines_of(t, a, winner=None):
    n_init = t["n_init"] if a.marker else None
    out = [make_history(tag, t["k"], t["y"], n_init).get_prompt() for tag in tags(t, winner)]
    include_init = getattr(a, "include_init_prefix", False)
    n_prefixes = getattr(a, "n_prefixes", 0)
    if (include_init or n_prefixes > 0) and t.get("split", "train") == "train":
        n = len(t["y"])
        ms = []
        if include_init and t["n_init"] < n:
            ms.append(t["n_init"])
        if n_prefixes > 0 and t["n_init"] + 1 < n:
            pool = np.arange(t["n_init"] + 1, n)
            r = np.random.default_rng(seed_of("prefix", getattr(a, "seed", 0), t.get("fid", ""), t.get("seed", 0), t["opt"]))
            ms += sorted(r.choice(pool, min(n_prefixes, len(pool)), replace=False).tolist())
        for tag in tags(t, winner):
            for m in ms:
                out.append(prefix_line(tag, t["k"], t["y"], m, n_init))
    return out


def instance_winners(records):
    """Per-fid winner between GP and NM by mean log regret averaged over seeds."""
    by = defaultdict(lambda: defaultdict(list))
    for t in records:
        if t["opt"] in ("GP", "NM"):
            by[t["fid"]][t["opt"]].append(float(np.mean(t["lr"])))
    winners = {}
    for fid, opts in by.items():
        assert "GP" in opts and "NM" in opts, f"incomplete GP/NM runs for {fid}"
        winners[fid] = "GP" if np.mean(opts["GP"]) < np.mean(opts["NM"]) else "NM"
    return winners


def process(job):
    path, part, a = job
    n = Counter()
    records = []
    for line in open(path):
        t = json.loads(line)
        if t["split"] not in FILES:
            continue
        assert t["family"] not in HELD_OUT, "held-out family in train / val"
        records.append(t)
    winners = instance_winners(records) if a.best_mode == "instance" else None
    with open(f"{part}.train", "w") as tr, open(f"{part}.val", "w") as va:
        for t in records:
            w = winners[t["fid"]] if winners is not None else None
            for l in lines_of(t, a, winner=w):
                (tr if t["split"] == "train" else va).write(l + "\n")
                tag = l.split("algorithm:")[1].split(",")[0]
                n[f"{t['split']}_{t['family']}_{tag}"] += 1
                if tag == "BEST":
                    n[f"{t['split']}_{t['family']}_BEST_from_{t['opt']}"] += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--output_path", required=True)
    ap.add_argument("--marker", action="store_true", help="mark the end of the initial design")
    ap.add_argument("--include_init_prefix", action="store_true",
                    help="always emit the exact inference-matched prefix at m = n_init (train only)")
    ap.add_argument("--n_prefixes", type=int, default=0,
                    help="number of additional random inference-matched prefixes per train trajectory")
    ap.add_argument("--best_mode", choices=["family", "instance"], default="family",
                    help="how BEST is labelled: family winner or per-function GP-vs-NM winner")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    a = ap.parse_args(argv)
    out = Path(a.output_path)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.corpus).glob("traj_*.jsonl"))
    if not files:
        sys.exit(f"no traj_*.jsonl in {a.corpus}")
    parts = [out / f"_part{n:05d}" for n in range(len(files))]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        counts = sum(pool.map(process, [(f, p, a) for f, p in zip(files, parts)], chunksize=1), Counter())
    rng = np.random.default_rng(a.seed)
    for split, name in FILES.items():                              # shuffled in memory (about 300 bytes per line)
        lines = []
        for p in parts:
            lines += open(f"{p}.{split}").read().splitlines()
            Path(f"{p}.{split}").unlink()
        order = rng.permutation(len(lines))
        with open(out / f"{name}.txt", "w") as fh:
            fh.writelines(lines[j] + "\n" for j in order)
    json.dump({"args": vars(a), "counts": dict(sorted(counts.items()))}, open(out / "manifest.json", "w"), indent=1)
    print(json.dumps(dict(sorted(counts.items())), indent=1))


if __name__ == "__main__":
    main()
