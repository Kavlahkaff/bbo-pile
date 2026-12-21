"""Companion switching trajectory generator for the Stage-1 multi-dimensional corpus.

Reads finished base corpus shards (`$CORPUS/traj_NNNNN.jsonl`) and writes companion switching
shards (`$OUT/sw_NNNNN.jsonl`) atomically (finished shards are skipped on resume).

Reuses already-evaluated prefixes from `traj_NNNNN.jsonl` and calls `probe.optimizers.continue_optimizer`
from the switch point `cut = n_init + h` to `budget`, keeping generation fast (~20-30 min on Barnard):

  1. `kind="hybrid"` (phase-hybrid super-teachers, all train seeds):
     - GP -> BOBYQA (all dims) and TURBO -> BOBYQA (d >= 4) at Stage-0 calibrated switch steps.
     - Full loss on the entire trajectory; `compile_traces.py` checks per-(dim, family) whether a
       hybrid beats the static family winner.
  2. `kind="recovery"` (early error-recovery switches, train seed 0):
     - Starts with a wrong competing optimizer (`opt_from != static_family_winner`) for `h` proposals,
       then warm-starts `static_family_winner` to `budget`.
     - Records `noloss = list(range(n_init, cut))` so training masks loss on the wrong-optimizer prefix
       and supervises the switch token + recovery continuation.

Usage:
    python -m datagen.generate_switching --corpus $CORPUS --winners_json $WORK/check_report.json \
        --out $WORK/switching --task 0 --n_tasks 64 --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from datagen.functions import seed_of
from datagen.generate_stage1 import TAG_OF
from probe import DEFAULT_Q
from probe.landscapes import ProbeFunction
from probe.optimizers import continue_optimizer, warmup_imports

OPT_FROM_TAG: dict[str, str] = {tag: opt for opt, tag in TAG_OF.items()}

# Stage-0 CPU probe calibrated switch proposals h (after n_init)
HYBRID_H: dict[tuple[str, int], tuple[int, ...]] = {
    ("GP", 2): (15, 20),
    ("GP", 4): (15, 25),
    ("GP", 6): (20, 35),
    ("TURBO", 4): (20, 35),
    ("TURBO", 6): (30, 45),
}
RECOVERY_H: dict[int, tuple[int, ...]] = {
    2: (5, 10),
    4: (10, 15),
    6: (10, 20),
}


def load_static_winners(winners_json: Path | None, corpus: Path) -> dict[tuple[int, str], str]:
    """Return {(dim, family): winning_tag} from check_report.json or by scanning train shards."""
    if winners_json is not None and winners_json.exists():
        rep = json.loads(winners_json.read_text())
        train_sum = (rep.get("split_summaries") or {}).get("train") or {}
        out: dict[tuple[int, str], str] = {}
        for dim_s, info in train_sum.items():
            for fam, finfo in (info.get("per_family") or {}).items():
                if finfo.get("winner"):
                    out[(int(dim_s), fam)] = str(finfo["winner"])
        if out:
            return out

    acc: dict[tuple[int, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for f in sorted(corpus.glob("traj_*.jsonl")):
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("split") != "train" or r.get("opt") == "RS":
                    continue
                a = acc[(int(r["dim"]), r["family"], r["opt"])]
                a[0] += float(r.get("mean_lr", float(np.mean(r["lr"]))))
                a[1] += 1.0
    by_df: dict[tuple[int, str], dict[str, float]] = defaultdict(dict)
    for (dim, fam, opt), (tot, cnt) in acc.items():
        by_df[(dim, fam)][opt] = tot / max(cnt, 1.0)
    return {k: min(v, key=v.get) for k, v in by_df.items()}


def _prefix_ls(rec: dict[str, Any], h: int) -> list:
    st = rec.get("state") or {}
    ls = st.get("ls")
    if isinstance(ls, list) and len(ls) >= h:
        return list(ls[:h])
    return [None] * h


def _run_group(job: tuple[dict[str, dict[str, Any]], str, str, bool]) -> list[str]:
    """Generate hybrid + recovery switching records for one (fid, seed) group."""
    recs_by_opt, winner_tag, gp_search, do_recovery = job
    sample = next(iter(recs_by_opt.values()))
    fam = sample["family"]
    assert not fam.startswith("bbob_f"), f"BBOB leakage in switching generator: {fam}"
    dim = int(sample["dim"])
    budget = int(sample["budget"])
    n_init = int(sample["n_init"])
    seed = int(sample["seed"])
    idx = int(sample["i"])
    fid = sample["fid"]

    fn = ProbeFunction(fam, idx, dim=dim, noise_mode="none", noise_sigma=0.0)
    out_lines: list[str] = []

    def _emit_switch(
        kind: str,
        src_tag: str,
        dst_tag: str,
        h: int,
        noloss: list[int],
        hybrid_name: str | None = None,
    ) -> None:
        src = recs_by_opt.get(src_tag)
        if src is None or dst_tag not in OPT_FROM_TAG:
            return
        cut = min(n_init + h, budget - 1)
        if cut <= n_init:
            return
        X_pre = np.asarray(src["k"][:cut], float) / (DEFAULT_Q - 1)
        y_pre = np.asarray(src["y"][:cut], float)
        to_trace: dict[str, Any] = {}
        X, _yo, yc, _ms = continue_optimizer(
            OPT_FROM_TAG[dst_tag],
            fn,
            X_pre,
            y_pre,
            y_pre,
            budget,
            seed,
            snap_grid=True,
            gp_search=gp_search,
            trace=to_trace,
            switch_tag=f"{kind}_{src_tag}2{dst_tag}",
        )
        k = np.rint(np.clip(X, 0.0, 1.0) * (DEFAULT_Q - 1)).astype(int).tolist()
        lr = fn.log_regret(yc)
        h_eff = cut - n_init
        rem = budget - cut
        ls_pre = _prefix_ls(src, h_eff)
        ls_post = to_trace.get("ls") if isinstance(to_trace.get("ls"), list) else [None] * rem
        combined_ls = ls_pre + list(ls_post[:rem])
        if len(combined_ls) < budget - n_init:
            combined_ls += [None] * (budget - n_init - len(combined_ls))
        rec: dict[str, Any] = {
            "kind": kind,
            "fid": fid,
            "suite": sample.get("suite", fn.suite),
            "family": fam,
            "group": sample.get("group", fn.group),
            "i": idx,
            "dim": dim,
            "budget": budget,
            "split": "train",
            "seed": seed,
            "opt": dst_tag,
            "opt_from": src_tag,
            "opt_to": dst_tag,
            "switch_at": cut,
            "n_init": n_init,
            "k": k,
            "y": [float(v) for v in yc],
            "lr": np.round(lr, 5).tolist(),
            "mean_lr": round(float(lr.mean()), 5),
            "final_lr": round(float(lr[-1]), 5),
            "state": {"ls": combined_ls},
        }
        if hybrid_name is not None:
            rec["hybrid_name"] = hybrid_name
        if noloss:
            rec["noloss"] = noloss
        out_lines.append(json.dumps(rec))

    # 1. Phase-hybrids (all train seeds): GP -> BOBYQA (all dims) and TURBO -> BOBYQA (d >= 4)
    if "BOBYQA" in recs_by_opt:
        for src_tag in ("GP", "TURBO"):
            hs = HYBRID_H.get((src_tag, dim))
            if hs and src_tag in recs_by_opt:
                r = np.random.default_rng(seed_of(f"hyb-{src_tag}-bob", fid, seed))
                h = int(hs[int(r.integers(0, len(hs)))])
                _emit_switch("hybrid", src_tag, "BOBYQA", h, noloss=[], hybrid_name=f"{src_tag}->BOBYQA")

    # 2. Early error-recovery switches (seed 0): wrong competing optimizer -> static family winner
    if do_recovery and seed == 0 and winner_tag in OPT_FROM_TAG:
        competing = sorted(o for o in recs_by_opt if o != "RS" and o != winner_tag)
        hs_rec = RECOVERY_H.get(dim, (5, 10))
        if competing:
            r = np.random.default_rng(seed_of("rec-switch", fid, seed))
            wrong_tag = competing[int(r.integers(0, len(competing)))]
            h = int(hs_rec[int(r.integers(0, len(hs_rec)))])
            cut = min(n_init + h, budget - 1)
            _emit_switch("recovery", wrong_tag, winner_tag, h, noloss=list(range(n_init, cut)))

    return out_lines


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="Finished Stage-1 base corpus directory")
    ap.add_argument("--out", required=True, help="Output companion switching directory")
    ap.add_argument("--winners_json", default=None, help="Optional check_report.json from datagen.check_stage1")
    ap.add_argument("--gp_search", choices=["long", "short"], default="long")
    ap.add_argument("--no_recovery", action="store_true", help="Skip error-recovery runs (emit hybrids only)")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--n_tasks", type=int, default=1)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--limit", type=int, default=None, help="Debug: cap (fid, seed) groups per shard")
    a = ap.parse_args(argv)

    corpus = Path(a.corpus)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    winners = load_static_winners(Path(a.winners_json) if a.winners_json else None, corpus)
    if not winners:
        sys.exit(f"[FATAL] could not determine static family winners from {a.corpus}")
    if a.task == 0:
        meta = {
            "corpus": str(corpus),
            "gp_search": a.gp_search,
            "do_recovery": not a.no_recovery,
            "static_winners": {f"d{d}:{fam}": w for (d, fam), w in sorted(winners.items())},
        }
        (out / "switching_spec.json").write_text(json.dumps(meta, indent=2) + "\n")

    files = sorted(corpus.glob("traj_*.jsonl"))[a.task :: a.n_tasks]
    if not files:
        print(f"switching task={a.task}/{a.n_tasks}: no shards assigned", flush=True)
        return

    for f in files:
        dst = out / f.name.replace("traj_", "sw_")
        if dst.exists():
            print(f"done before: {dst}", flush=True)
            continue
        grouped: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("split") != "train":
                    continue
                grouped[(r["fid"], int(r["seed"]))][r["opt"]] = r
        jobs = []
        for (_fid, _sd), recs in sorted(grouped.items()):
            sample = next(iter(recs.values()))
            w = winners.get((int(sample["dim"]), sample["family"]))
            if w is None:
                continue
            jobs.append((recs, w, a.gp_search, not a.no_recovery))
        if a.limit is not None:
            jobs = jobs[: a.limit]

        t0 = time.time()
        tmp = dst.with_suffix(".tmp")
        n_lines = 0
        with open(tmp, "w") as fh:
            if a.workers <= 1 or len(jobs) <= 1:
                warmup_imports()
                for lines in map(_run_group, jobs):
                    if lines:
                        fh.write("\n".join(lines) + "\n")
                        n_lines += len(lines)
            else:
                with get_context("spawn").Pool(a.workers, initializer=warmup_imports) as pool:
                    for lines in pool.imap_unordered(_run_group, jobs, chunksize=4):
                        if lines:
                            fh.write("\n".join(lines) + "\n")
                            n_lines += len(lines)
        os.replace(tmp, dst)
        print(f"{dst.name}: {len(jobs)} (fid,seed) groups -> {n_lines} switching runs in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_v, "1")
    main()
