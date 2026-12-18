"""Export corpus trajectories to text lines (train.txt, valid.txt). Test functions are never exported.

    python generate_training_data/compile_traces.py --corpus CORPUS --output_path exp/stage1 \
        --marker --include_init_prefix --n_prefixes 2 --max_seq_length 1536

One line per trajectory: search-space:{...}...{...},algorithm:<tag>,history:x0,...,x{d-1}*y|...
Lines: every optimizer under its own tag, plus a copy of the family winner's run under BEST. The winner of a (dim, family)
is the optimizer with the lowest mean log regret over the train functions; its lead over the runner-up is in manifest.json.
--marker writes the end of the initial design (INIT) into every line.
--include_init_prefix / --n_prefixes add exact inference-matched prefix lines `prompt(y[:m]) + k[m]`
for train trajectories so the model trains on online-normalized prefixes (min(y[:m]) == 0, zero future leakage).

GP imitation experiments (train split; every addition is a line of tag GP, so BEST stays as in the base;
--gp_extras is the output of datagen/augment_gp.py, whose config.json must match the prefix settings here):
  --shuffle_prefixes S   S more prefix lines per GP run whose history is shuffled (initial design and proposals separately;
                         a GP ignores the order). Only the last point has a loss: the points of a shuffled history were
                         chosen after other points than the ones now before them.
  --k_samples K          every GP prefix line carries K - 1 further draws of the teacher at its last point (branches)
  --scratch              every GP proposal in a line of tag GP is preceded by the length scales of the teacher's fit:
                         ...|<0>l0,l1&k0,k1*y|... (evaluation.prompt.scratch_text), in the history too; the student writes
                         them itself at inference (rollout --scratch)
  --dart                 adds one GP run per function with injected mistakes, without loss on the mistakes
A line that needs a per-token loss mask or branches is written as `text<TAB>json`; preprocess_data.py turns the json
into flags in the token ids (open_optformer/training/packing.py).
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
from evaluation.prompt import SCRATCH_OPEN, make_history, scratch_text  # noqa: E402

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


def prefix_line(tag: str, k, y, m: int, n_init: int | None, dim: int | None = None, scratch=None, order=None,
                notes=None) -> str:
    """Exact inference-matched prefix: history 0..m-1 normalized on y[:m], followed by target action k[m].
    order: the history in this order (a permutation of 0..m-1); notes: {position in the history: length-scale codes};
    scratch: the codes written before the target."""
    d = int(dim) if dim is not None else len(k[0])
    target = ",".join(str(v) for v in k[m])
    hk, hy = (k[:m], y[:m]) if order is None else ([k[i] for i in order], [y[i] for i in order])
    pad = "" if scratch is None else scratch_text(scratch)
    return make_history(tag, hk, hy, n_init, dim=d, notes=notes).get_prompt() + pad + target


def prefix_steps(t: dict[str, Any], include_init: bool, n_prefixes: int, seed: int = 0, exclude=()) -> list[int]:
    """The steps m at which prefix lines end (their target is k[m]). Shared with datagen/augment_gp.py, which computes the
    teacher's extras at exactly these steps. exclude: steps that may not be a target (the mistakes of a DART run)."""
    n = len(t["y"])
    ms: list[int] = []
    if include_init and t["n_init"] < n and t["n_init"] not in exclude:
        ms.append(t["n_init"])
    if n_prefixes > 0 and t["n_init"] + 1 < n:
        pool = np.array([m for m in range(t["n_init"] + 1, n) if m not in exclude])
        r = np.random.default_rng(seed_of("prefix", seed, t.get("fid", ""), t.get("seed", 0), t["opt"]))
        if len(pool):
            ms += sorted(r.choice(pool, min(n_prefixes, len(pool)), replace=False).tolist())
    return ms


def shuffle_steps(t: dict[str, Any], n_shuffle: int, seed: int = 0) -> list[int]:
    """The steps m at which the shuffled prefix lines of a GP run end."""
    if n_shuffle <= 0 or t["n_init"] >= len(t["y"]):
        return []
    pool = np.arange(t["n_init"], len(t["y"]))
    r = np.random.default_rng(seed_of("shuffle", seed, t.get("fid", ""), t.get("seed", 0), t["opt"]))
    return sorted(r.choice(pool, min(n_shuffle, len(pool)), replace=False).tolist())


def shuffled_order(t: dict[str, Any], m: int, seed: int) -> list[int]:
    """A permutation of 0..m-1 that keeps the initial design first (both parts shuffled)."""
    r = np.random.default_rng(seed_of("shuffle-order", seed, t.get("fid", ""), t.get("seed", 0), t["opt"], m))
    n0 = t["n_init"]
    return r.permutation(n0).tolist() + (n0 + r.permutation(m - n0)).tolist()


def with_meta(text: str, meta: dict) -> str:
    return text + "\t" + json.dumps(meta, separators=(",", ":")) if meta else text


def lines_of(t: dict[str, Any], a, winner: str | None = None, extras: dict | None = None) -> list[str]:
    """Emit full trajectory lines + optional inference-matched prefix lines (train split only).
    extras: the "alts" record of datagen/augment_gp.py for a GP run (a DART run carries its own), or None."""
    n_init = t["n_init"] if a.marker else None
    d = _record_dim(t)
    dart = "noloss" in t                                               # a GP run with injected mistakes (augment_gp.py)
    noloss = t.get("noloss") or []
    x = t if dart else (extras or {})                                  # where ls and the draws per step are
    ls = x.get("ls")
    n0 = t["n_init"]
    k_samples, scratch = getattr(a, "k_samples", 0), getattr(a, "scratch", False)
    include_init, n_prefixes = getattr(a, "include_init_prefix", False), getattr(a, "n_prefixes", 0)
    seed, train = getattr(a, "seed", 0), t.get("split", "train") == "train"

    def notes(tag, upto, codes=None):
        """Scratchpads before the proposals n0 .. upto - 1 of a line of this tag."""
        codes = ls if codes is None else codes
        if not (scratch and tag == "GP" and t["opt"] == "GP" and codes is not None):
            return None
        return {n0 + i: c for i, c in enumerate(codes[:upto - n0])}

    def last(tag, m, meta):
        """Branches and the scratchpad of the last point m of a GP prefix line."""
        if tag != "GP" or t["opt"] != "GP" or not train or not x:
            return None
        step = x.get("steps", {}).get(str(m))
        if step is not None and k_samples > 1:
            meta["branches"] = step["alts"][:k_samples - 1]
        return ls[m - n0] if scratch and ls is not None else None

    run_tags = ["GP"] if dart else tags(t, winner)                     # additions are lines of tag GP only
    out = []
    for tag in run_tags:
        meta = {"noloss": noloss} if noloss else {}
        out.append(with_meta(make_history(tag, t["k"], t["y"], n_init, dim=d, notes=notes(tag, len(t["y"]))).get_prompt(), meta))
    if (include_init or n_prefixes > 0) and train:
        for tag in run_tags:
            for m in prefix_steps(t, include_init, n_prefixes, seed, exclude=set(noloss)):
                meta = {"noloss": [i for i in noloss if i < m]} if any(i < m for i in noloss) else {}
                pad = last(tag, m, meta)
                out.append(with_meta(prefix_line(tag, t["k"], t["y"], m, n_init, dim=d, scratch=pad, notes=notes(tag, m)), meta))
    n_shuffle = getattr(a, "shuffle_prefixes", 0)
    if n_shuffle > 0 and train and t["opt"] == "GP" and not dart:
        for m in shuffle_steps(t, n_shuffle, seed):
            order = shuffled_order(t, m, seed)
            meta = {"loss": "last"}
            pad = last("GP", m, meta)
            if scratch:
                sh_codes = (x.get("shuffled") or {}).get(str(m))
                if sh_codes is None:
                    raise KeyError(f"no shuffled length scales for {t['fid']} seed {t['seed']} step {m}")
                sh = notes("GP", m, sh_codes)
            else:
                sh = None
            out.append(with_meta(prefix_line("GP", t["k"], t["y"], m, n_init, dim=d, order=order, scratch=pad, notes=sh), meta))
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


def check_extras(a) -> None:
    """The extras must have been computed at the steps this export cuts its prefix lines."""
    c = json.loads((Path(a.gp_extras) / "config.json").read_text())
    want = {"include_init_prefix": a.include_init_prefix, "n_prefixes": a.n_prefixes, "seed": a.seed}
    if any(c.get(k) != v for k, v in want.items()):
        sys.exit(f"[FATAL] the extras in {a.gp_extras} were made for {c}, this export needs {want}")
    if a.shuffle_prefixes not in (0, c.get("shuffle_prefixes", 0)) or a.k_samples > c.get("k_samples", 0):
        sys.exit(f"[FATAL] the extras in {a.gp_extras} have {c}: mismatched shuffled lines or too few draws for this export")


def load_extras(path: Path, a) -> tuple[dict, list]:
    """Extras of datagen/augment_gp.py for one corpus file: {(fid, seed): record} and the DART runs."""
    alts, dart = {}, []
    if not getattr(a, "gp_extras", None):
        return alts, dart
    f = Path(a.gp_extras) / path.name.replace("traj_", "extras_")
    if not f.exists():
        raise FileNotFoundError(f"no extras {f}: run datagen/augment_gp.py first")
    for line in open(f):
        r = json.loads(line)
        if r["kind"] == "alts":
            alts[(r["fid"], r["seed"])] = r
        elif getattr(a, "dart", False):
            dart.append(r)
    return alts, dart


def records(path: Path, dart: list):
    for line in open(path):
        yield json.loads(line)
    yield from dart


def process(job):
    """Pass-2 worker: write train/val text lines for one shard using the family winners."""
    path, part, a, winners = job
    n: Counter[str] = Counter()
    line_stats: Counter[str] = Counter()
    alts, dart = load_extras(Path(path), a)
    need = getattr(a, "k_samples", 0) > 1 or getattr(a, "scratch", False)
    with open(f"{part}.train", "w") as tr, open(f"{part}.val", "w") as va:
        for t in records(Path(path), dart):
            split = t["split"]
            if split not in FILES:
                continue
            fam = t["family"]
            assert fam not in HELD_OUT, "held-out family in train / val"
            assert not fam.startswith("bbob_f"), "BBOB family in train / val"
            dim = _record_dim(t)
            w = winners[(dim, fam)]["winner"]
            regular_gp = t["opt"] == "GP" and "noloss" not in t
            x = alts.get((t["fid"], t["seed"])) if regular_gp else None
            if need and x is None and split == "train" and regular_gp:
                raise KeyError(f"no extras for {t['fid']} seed {t['seed']}")
            emitted = lines_of(t, a, winner=w, extras=x)
            if "noloss" in t:
                line_stats[f"{split}_dart_runs"] += 1
            n_full = 1 if "noloss" in t else len(tags(t, w))   # a DART run has only its GP line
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
                    if "\t" in l:
                        meta = json.loads(l.split("\t", 1)[1])
                        line_stats["train_branches"] += len(meta.get("branches", []))
                        line_stats["train_loss_last"] += meta.get("loss") == "last"
                    line_stats["train_scratch"] += SCRATCH_OPEN in l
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
    ap.add_argument("--gp_extras", default=None, help="output of datagen/augment_gp.py (needed by --k_samples, --scratch, --dart)")
    ap.add_argument("--shuffle_prefixes", type=int, default=0, help="shuffled prefix lines per GP run (loss on the last point)")
    ap.add_argument("--k_samples", type=int, default=0, help="draws of the teacher at the last step of the GP prefix lines")
    ap.add_argument("--scratch", action="store_true", help="the teacher's length scales before every GP proposal (GP tag)")
    ap.add_argument("--dart", action="store_true", help="add the GP runs with injected mistakes")
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    a = ap.parse_args(argv)
    if (a.k_samples > 1 or a.scratch or a.dart) and not a.gp_extras:
        ap.error("--k_samples, --scratch and --dart need --gp_extras")
    if a.gp_extras:
        check_extras(a)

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
            "train_branches": int(line_stats.get("train_branches", 0)),
            "train_loss_last": int(line_stats.get("train_loss_last", 0)),
            "train_scratch": int(line_stats.get("train_scratch", 0)),
            "train_dart_runs": int(line_stats.get("train_dart_runs", 0)),
            "by_split_dim": {
                k: int(v) for k, v in sorted(line_stats.items())
                if k not in ("train_full", "train_prefix", "train_branches", "train_loss_last", "train_scratch")
                and not k.endswith("_dart_runs")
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
