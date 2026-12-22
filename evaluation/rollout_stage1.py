"""Multi-dimensional Stage-1 closed-loop rollouts on test_id, test_bbob (incl. (4,100) extrap), and val.

Usage:
    python -m evaluation.rollout_stage1 --checkpoint_dir ckpt/final --corpus $CORPUS \
        --splits test_id test_bbob --tags GP BOBYQA TURBO NM RS BEST \
        [--mode_tokens --mode_stride 5 --mode_temp 0.0] \
        [--native_scratch --scratch_stride 5] \
        --shard 0/4 --output rollouts_0.jsonl

Resumable per (fid, dim, budget, seed, tag). Same-(dim, budget) runs are batched together on GPU.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from datagen.functions import seed_of
from datagen.generate_stage1 import STAGE1_TAGS, build_jobs, stage1_spec
from evaluation.prompt import MODE_TOKENS, SCRATCH_CLOSE, SCRATCH_OPEN, SCRATCH_OPTS, make_history, scratch_text
from evaluation.rollout import load_model
from open_optformer.history import MARKER
from probe import DEFAULT_Q
from probe.landscapes import ProbeFunction
from probe.optimizers import initial_design

MODE_LIST = ("GP", "BOBYQA", "TURBO", "NM")


def _single_token_id(tok, text: str) -> int:
    ids = [
        i for i in tok.encode(text, bos=False).tolist()
        if getattr(tok, "processor", None) is None or tok.processor.id_to_piece(i) != "\u2581"
    ]
    if len(ids) != 1:
        raise ValueError(f"Expected single token for {text!r}, got {ids}")
    return int(ids[0])


class Stage1Student:
    """Multi-D student supporting explicit mode tokens (<1>..<4>), checkpointed switching, and strided ls scratchpads."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        marker: bool = True,
        temperature: float = 1.0,
        mode_tokens: bool = False,
        mode_stride: int = 0,
        mode_temp: float = 0.0,
        native_scratch: bool = False,
        scratch_stride: int = 5,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.tok = load_model(checkpoint_dir, self.device)
        self.numbers = torch.tensor([_single_token_id(self.tok, str(i)) for i in range(DEFAULT_Q)], device=self.device)
        self.comma = _single_token_id(self.tok, ",")
        self.marker = bool(marker)
        self.temperature = float(temperature)
        self.mode_tokens = bool(mode_tokens)
        self.mode_stride = int(mode_stride)
        self.mode_temp = float(mode_temp)
        self.native_scratch = bool(native_scratch)
        self.scratch_stride = max(1, int(scratch_stride))

        if self.marker:
            _ = _single_token_id(self.tok, MARKER)
        if self.native_scratch:
            self.open_id = _single_token_id(self.tok, SCRATCH_OPEN)
            self.close_id = _single_token_id(self.tok, SCRATCH_CLOSE)
        if self.mode_tokens:
            self.mode_names = list(MODE_LIST)
            self.mode_ids = torch.tensor(
                [_single_token_id(self.tok, MODE_TOKENS[m]) for m in self.mode_names],
                device=self.device,
            )

    def _prompt_ids(self, tag: str, k, y, n_init: int, dim: int, notes: dict[int, str]) -> list[int]:
        h = make_history(tag, k, y, n_init if self.marker else None, dim=dim, notes=notes)
        return self.tok.encode(h.get_prompt(), bos=False).tolist()

    @torch.no_grad()
    def _logits_subset(self, ids: list[list[int]], token_subset: torch.Tensor) -> torch.Tensor:
        n = [len(s) for s in ids]
        max_n = max(n)
        if max_n > self.model.max_seq_length:
            raise ValueError(f"Prompt length {max_n} exceeds model max_seq_length {self.model.max_seq_length}")
        x = torch.zeros((len(ids), max_n), dtype=torch.long)
        for j, s in enumerate(ids):
            x[j, : len(s)] = torch.tensor(s, dtype=torch.long)
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if self.device == "cuda" else contextlib.nullcontext()
        with amp:
            logits = self.model(x.to(self.device))[
                torch.arange(len(ids), device=self.device),
                torch.tensor(n, device=self.device) - 1,
            ]
        return logits[:, token_subset].float().cpu()

    def _sample_from(self, ids: list[list[int]], subset: torch.Tensor, gens: list[torch.Generator], temp: float) -> list[int]:
        logits = self._logits_subset(ids, subset)
        out: list[int] = []
        for j in range(len(ids)):
            if temp <= 0.0:
                out.append(int(logits[j].argmax(-1)))
            else:
                p = torch.softmax(logits[j] / temp, dim=-1)
                out.append(int(torch.multinomial(p, 1, generator=gens[j])))
        return out

    def run_batch(
        self,
        jobs: list[tuple[ProbeFunction, int, str, int]],
    ) -> list[dict[str, Any]]:
        """Run a batch of jobs `(fn, seed, tag, budget)` all sharing the same `dim`."""
        assert jobs, "empty batch"
        dim = jobs[0][0].dim
        assert all(fn.dim == dim for fn, _, _, _ in jobs), "all jobs in a batch must share dim"

        t0 = time.perf_counter()
        K: list[list[list[int]]] = []
        Y: list[list[float]] = []
        n0: list[int] = []
        for fn, sd, _tag, budget in jobs:
            X0 = initial_design(fn, sd, snap_grid=True)
            k0 = np.rint(np.clip(X0, 0.0, 1.0) * (DEFAULT_Q - 1)).astype(int).tolist()
            y0 = fn(np.asarray(k0, float) / (DEFAULT_Q - 1)).tolist()
            K.append(k0)
            Y.append(y0)
            n0.append(len(k0))

        notes: list[dict[int, str]] = [{} for _ in jobs]
        active_mode: list[str] = [tag for _, _, tag, _ in jobs]
        modes_log: list[dict[str, str]] = [{} for _ in jobs]
        gens = [
            torch.Generator().manual_seed(seed_of("s1-student", fn.fid, budget, sd, tag) % (2**31))
            for fn, sd, tag, budget in jobs
        ]

        max_budget = max(b for _, _, _, b in jobs)
        for _ in range(max_budget):
            live = [j for j in range(len(jobs)) if len(K[j]) < jobs[j][3]]
            if not live:
                break
            ids = [self._prompt_ids(jobs[j][2], K[j], Y[j], n0[j], dim, notes[j]) for j in live]
            step_prefix = [""] * len(live)

            # 1. Explicit mode token on BEST at move 1 (and every mode_stride proposals)
            if self.mode_tokens:
                mode_rows = [
                    r_i for r_i, j in enumerate(live)
                    if jobs[j][2] == "BEST" and (
                        (self.mode_stride > 0 and (len(K[j]) - n0[j]) % self.mode_stride == 0)
                        or (self.mode_stride == 0 and len(K[j]) == n0[j])
                    )
                ]
                if mode_rows:
                    picks = self._sample_from(
                        [ids[r_i] for r_i in mode_rows],
                        self.mode_ids,
                        [gens[live[r_i]] for r_i in mode_rows],
                        self.mode_temp,
                    )
                    for r_i, p_idx in zip(mode_rows, picks):
                        j = live[r_i]
                        m_name = self.mode_names[p_idx]
                        active_mode[j] = m_name
                        modes_log[j][str(len(K[j]))] = m_name
                        ids[r_i] = ids[r_i] + [int(self.mode_ids[p_idx])]
                        step_prefix[r_i] += MODE_TOKENS[m_name]

            # 2. Strided length-scale scratchpad on GP / TURBO (and GP/TURBO-mode BEST)
            if self.native_scratch:
                sc_rows = [
                    r_i for r_i, j in enumerate(live)
                    if active_mode[j] in SCRATCH_OPTS and ((len(K[j]) - n0[j]) % self.scratch_stride == 0)
                ]
                if sc_rows:
                    sc_codes = {r_i: [] for r_i in sc_rows}
                    for r_i in sc_rows:
                        ids[r_i] = ids[r_i] + [self.open_id]
                    for d_i in range(dim):
                        picks = self._sample_from(
                            [ids[r_i] for r_i in sc_rows],
                            self.numbers,
                            [gens[live[r_i]] for r_i in sc_rows],
                            self.temperature,
                        )
                        after = self.comma if d_i < dim - 1 else self.close_id
                        for r_i, val in zip(sc_rows, picks):
                            sc_codes[r_i].append(val)
                            ids[r_i] = ids[r_i] + [int(self.numbers[val]), after]
                    for r_i in sc_rows:
                        step_prefix[r_i] += scratch_text(sc_codes[r_i])

            # 3. Sample d coordinates
            coords = [[] for _ in live]
            for d_i in range(dim):
                picks = self._sample_from(ids, self.numbers, [gens[j] for j in live], self.temperature)
                for r_i, val in enumerate(picks):
                    coords[r_i].append(val)
                    if d_i < dim - 1:
                        ids[r_i] = ids[r_i] + [int(self.numbers[val]), self.comma]

            # 4. Evaluate and append to history
            for r_i, j in enumerate(live):
                step_idx = len(K[j])
                if step_prefix[r_i]:
                    notes[j][step_idx] = step_prefix[r_i]
                pt = coords[r_i]
                K[j].append(pt)
                val = float(jobs[j][0](np.asarray([pt], float) / (DEFAULT_Q - 1))[0])
                Y[j].append(val)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_run_ms = elapsed_ms / len(jobs)
        out: list[dict[str, Any]] = []
        for j, (fn, sd, tag, budget) in enumerate(jobs):
            lr = fn.log_regret(np.asarray(Y[j], float))
            rec: dict[str, Any] = {
                "fid": fn.fid,
                "suite": fn.suite,
                "family": fn.family,
                "group": fn.group,
                "i": fn.i,
                "dim": fn.dim,
                "budget": budget,
                "seed": sd,
                "tag": tag,
                "n_init": n0[j],
                "k": K[j],
                "y": Y[j],
                "lr": np.round(lr, 5).tolist(),
                "mean_lr": round(float(lr.mean()), 5),
                "final_lr": round(float(lr[-1]), 5),
                "auc_floor3": round(float(np.maximum(lr, -3.0).mean()), 5),
                "elapsed_ms": round(per_run_ms, 2),
            }
            if modes_log[j]:
                rec["modes"] = modes_log[j]
            out.append(rec)
        return out


def load_eval_spec(corpus: Path | None, smoke: bool, dims: list[int] | None) -> dict[str, Any]:
    if corpus is not None and (corpus / "corpus_spec.json").exists():
        spec = json.loads((corpus / "corpus_spec.json").read_text())["spec"]
        if dims is not None:
            keep = set(dims)
            spec = dict(spec)
            spec["eval_slices"] = [x for x in spec["eval_slices"] if int(x[0]) in keep]
            spec["bbob_slices"] = [x for x in spec["bbob_slices"] if int(x[0]) in keep]
            spec["train_slices"] = [x for x in spec["train_slices"] if int(x[0]) in keep]
        return spec
    return stage1_spec(smoke=smoke, dims=dims)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint_dir", required=True)
    ap.add_argument("--corpus", default=None, help="Stage-1 corpus dir (reads corpus_spec.json if present)")
    ap.add_argument("--splits", nargs="+", default=["test_id", "test_bbob"], choices=["test_id", "test_bbob", "val"])
    ap.add_argument("--dims", default=None, help="Optional comma-separated dims filter, e.g. '2,4,6'")
    ap.add_argument("--tags", nargs="+", default=list(STAGE1_TAGS) + ["BEST"])
    ap.add_argument("--n_eval", type=int, default=None, help="Override functions per family (for smoke tests)")
    ap.add_argument("--seeds", type=int, default=None, help="Override eval seeds per function")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke subset (2 funcs/fam, 1 seed)")
    ap.add_argument("--no_marker", dest="marker", action="store_false", help="Disable INIT marker")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--mode_tokens", action="store_true", help="Model emits explicit mode tokens <1>..<4> on BEST")
    ap.add_argument("--mode_stride", type=int, default=0, help="Emit mode token every M proposals on BEST (0 = move 1 only)")
    ap.add_argument("--mode_temp", type=float, default=0.0, help="Temperature for mode tokens (0.0 = greedy argmax)")
    ap.add_argument("--native_scratch", action="store_true", help="Model emits strided <0>l0..l_{d-1}& scratchpad on GP/TURBO")
    ap.add_argument("--scratch_stride", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)

    dims_list = [int(x.strip()) for x in a.dims.split(",") if x.strip()] if a.dims else None
    spec = load_eval_spec(Path(a.corpus) if a.corpus else None, a.smoke, dims_list)
    if a.smoke:
        spec = dict(spec)
        spec["n_eval"] = min(int(spec["n_eval"]), 2)
        spec["seeds_eval"] = 1
    if a.n_eval is not None:
        spec = dict(spec)
        spec["n_eval"] = int(a.n_eval)
    if a.seeds is not None:
        spec = dict(spec)
        spec["seeds_eval"] = int(a.seeds)

    all_jobs = [j for j in build_jobs(spec) if j["split"] in set(a.splits)]
    s_idx, n_shards = map(int, a.shard.split("/"))
    my_jobs = all_jobs[s_idx::n_shards]

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, int, int, int, str]] = set()
    if out.exists():
        raw_bytes = out.read_bytes()
        for line in raw_bytes.decode("utf-8", errors="ignore").splitlines():
            try:
                d = json.loads(line)
                done.add((d["fid"], int(d["dim"]), int(d["budget"]), int(d["seed"]), d["tag"]))
            except json.JSONDecodeError:
                pass
        if raw_bytes and not raw_bytes.endswith(b"\n"):
            with open(out, "a") as fh:
                fh.write("\n")

    # Expand to (split, fam, i, dim, budget, seed, tag) and group by (dim, budget) for batched GPU inference
    todo_by_db: dict[tuple[int, int], list[tuple[str, str, int, int, int, int, str]]] = defaultdict(list)
    for j in my_jobs:
        fid = f"{j['family']}-d{j['dim']}-{j['i']}"
        for sd in range(int(j["seeds"])):
            for tag in a.tags:
                key = (fid, int(j["dim"]), int(j["budget"]), sd, tag)
                if key not in done:
                    todo_by_db[(int(j["dim"]), int(j["budget"]))].append(
                        (j["split"], j["family"], int(j["i"]), int(j["dim"]), int(j["budget"]), sd, tag)
                    )

    total_todo = sum(len(v) for v in todo_by_db.values())
    print(f"stage1 rollout shard {a.shard}: {total_todo} runs ({len(done)} done)", flush=True)
    if total_todo == 0:
        out.touch(exist_ok=True)
        return

    student = Stage1Student(
        a.checkpoint_dir,
        marker=a.marker,
        temperature=a.temperature,
        mode_tokens=a.mode_tokens,
        mode_stride=a.mode_stride,
        mode_temp=a.mode_temp,
        native_scratch=a.native_scratch,
        scratch_stride=a.scratch_stride,
    )

    t0 = time.time()
    finished = 0
    fn_cache: dict[tuple[str, int, int], ProbeFunction] = {}
    with open(out, "a") as fh:
        for (dim, budget), items in sorted(todo_by_db.items()):
            # Smaller batch in higher dims to avoid GPU OOM at d=6, B=100
            eff_batch = max(1, a.batch if dim <= 2 else (a.batch // 2 if dim <= 4 else a.batch // 4))
            for b in range(0, len(items), eff_batch):
                chunk = items[b : b + eff_batch]
                fn_cache = {
                    (fam, i, d): fn_cache.get((fam, i, d)) or ProbeFunction(fam, i, dim=d)
                    for _, fam, i, d, _, _, _ in chunk
                }
                batch_jobs = [(fn_cache[(fam, i, d)], sd, tag, bud) for _, fam, i, d, bud, sd, tag in chunk]
                recs = student.run_batch(batch_jobs)
                for (split, _, _, _, _, _, _), rec in zip(chunk, recs):
                    rec["split"] = split
                    fh.write(json.dumps(rec) + "\n")
                fh.flush()
                finished += len(chunk)
                if finished % max(1, eff_batch * 4) == 0 or finished == total_todo:
                    print(f"  {finished}/{total_todo} runs (d={dim}, B={budget}), {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
