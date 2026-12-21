"""Closed-loop rollouts of a trained model on the test functions, from the teachers' initial designs.
    python -m evaluation.rollout --checkpoint_dir ckpt/final --tags GP NM RS BEST --output r.jsonl
All runs of a batch advance together, one trial at a time. Points are sampled token by token over the 1000 number tokens
(--temperature, 0 = greedy). Finished (fid, seed, tag) are skipped on resume; --shard i/n splits the work."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from datagen.functions import FAMILIES, FAMILIES_V3, HELD_OUT, Function, seed_of
from datagen.generate import BASE, N_TEST, N_VAL, SEEDS
from datagen.optimizers import TRIALS, initial_design
from evaluation.prompt import MODE_TOKENS, SCRATCH_CLOSE, SCRATCH_OPEN, make_history, scratch_text
from open_optformer.history import MARKER


def load_model(checkpoint_dir, device):
    from litgpt.config import Config
    from litgpt.model import GPT
    from litgpt.tokenizer import Tokenizer
    d = Path(checkpoint_dir)
    model = GPT(Config.from_file(d / "model_config.yaml"))
    sd = torch.load(d / "lit_model.pth", weights_only=True, map_location="cpu")
    model.load_state_dict(sd.get("model", sd))
    return model.to(device).eval(), Tokenizer(d)


class Student:
    """scratch: the model was trained to write the GP's length scales before every GP point (variant log_marker_ls); with tag
    GP every point is then preceded by the forced <0>, two sampled numbers and the forced &, and these stay in the history."""

    def __init__(self, checkpoint_dir, marker=False, temperature=1.0, temp_first=None, temp_switch=0,
                 scratch=False, scratch_on_best=False, mode_temp=0.0):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.tok = load_model(checkpoint_dir, self.device)
        self.numbers = torch.tensor([self.tok.token_to_id(str(i)) for i in range(1000)], device=self.device)
        self.comma = self.tok.token_to_id(",")
        self.marker, self.temperature = marker, temperature
        self.temp_first = temperature if temp_first is None else temp_first
        self.temp_switch = int(temp_switch)
        pieces = [self.tok.processor.id_to_piece(i) for i in self.tok.encode(MARKER, bos=False).tolist()]
        has = [x for x in pieces if x != "\u2581"] == [MARKER]          # sentencepiece may emit a word boundary first
        assert has == marker, f"marker is {marker}, but the checkpoint's tokenizer {'has' if has else 'lacks'} {MARKER}"
        self.scratch = bool(scratch or scratch_on_best)
        self.scratch_on_best = bool(scratch_on_best)
        self.mode_temp = float(mode_temp)
        one = lambda t: [i for i in self.tok.encode(t, bos=False).tolist() if self.tok.processor.id_to_piece(i) != "\u2581"]
        if self.scratch:
            (self.open,), (self.close,) = one(SCRATCH_OPEN), one(SCRATCH_CLOSE)
        if self.scratch_on_best:
            self.mode_names = ["GP", "NM"]
            self.mode_ids = torch.tensor([one(MODE_TOKENS[m])[0] for m in self.mode_names], device=self.device)

    def temp_at(self, proposal_idx):
        """Sampling temperature for proposal index `proposal_idx` (0 = first proposal after initial design)."""
        return self.temp_first if (self.temp_switch > 0 and proposal_idx < self.temp_switch) else self.temperature

    def prompt(self, tag, k, y, n_init, notes=None):
        """Token ids of the history; n_init is the size of the initial design; notes: {t: scratchpad codes before trial t}."""
        h = make_history(tag, k, y, n_init if self.marker else None, notes=notes)
        return self.tok.encode(h.get_prompt(), bos=False).tolist()

    @torch.no_grad()
    def _logits(self, ids, subset=None):
        """Logits of `subset` (default: the 1000 numbers) as next token."""
        n = [len(s) for s in ids]
        x = torch.zeros((len(ids), max(n)), dtype=torch.long)
        for j, s in enumerate(ids):
            x[j, :n[j]] = torch.tensor(s)
        assert max(n) <= self.model.max_seq_length, "prompt longer than the model's context"
        toks = self.numbers if subset is None else subset
        return self.model(x.to(self.device))[torch.arange(len(ids)), torch.tensor(n) - 1][:, toks].float().cpu()

    def _sample(self, ids, gens, temps=None, subset=None):
        """One token index in `subset` per sequence."""
        logits = self._logits(ids, subset=subset)
        out = []
        for j in range(len(ids)):
            t = self.temperature if temps is None else temps[j]
            if t == 0:
                out.append(int(logits[j].argmax(-1)))
            else:
                p = torch.softmax(logits[j] / t, -1)
                out.append(int(torch.multinomial(p, 1, generator=gens[j])))
        return out

    def with_scratch(self, ids, tags, sample, active_modes=None):
        """Appends a scratchpad to prompts whose active optimizer is GP. sample(ids, rows) -> one number per row.
        Returns the prompts and the codes written (None for other tags/modes)."""
        eff = tags if active_modes is None else active_modes
        rows = [j for j, t in enumerate(eff) if self.scratch and t == "GP"]
        codes = [None] * len(ids)
        if not rows:
            return ids, codes
        ids = list(ids)
        for j in rows:
            ids[j] = ids[j] + [self.open]
            codes[j] = []
        for after in (self.comma, self.close):
            for j, a in zip(rows, sample(ids, rows)):
                ids[j] = ids[j] + [int(self.numbers[a]), after]
                codes[j].append(int(a))
        return ids, codes

    def next_points(self, contexts, gens, temps=None, codes_out=None, active_modes=None, mode_out=None):
        """contexts: (tag, k, y, n_init[, notes]). One sampled next point [k0, k1] per context.
        codes_out: receives note str or scratchpad codes written before each point (None if none)."""
        ids = [self.prompt(*c) for c in contexts]
        tags = [c[0] for c in contexts]
        modes = list(tags) if active_modes is None else list(active_modes)
        mode_prefix = [""] * len(ids)
        if self.scratch_on_best:
            m_rows = [j for j, c in enumerate(contexts) if c[0] == "BEST" and len(c[1]) == c[3]]
            if m_rows:
                picks = self._sample(
                    [ids[j] for j in m_rows],
                    [gens[j] for j in m_rows],
                    [self.mode_temp] * len(m_rows),
                    subset=self.mode_ids,
                )
                for j, p_i in zip(m_rows, picks):
                    m_name = self.mode_names[p_i]
                    modes[j] = m_name
                    ids[j] = ids[j] + [int(self.mode_ids[p_i])]
                    mode_prefix[j] = MODE_TOKENS[m_name]
        if mode_out is not None:
            mode_out.extend(modes)
        ids, codes = self.with_scratch(ids, tags, lambda ids, rows: self._sample(
            [ids[j] for j in rows], [gens[j] for j in rows], None if temps is None else [temps[j] for j in rows]),
            active_modes=modes)
        if codes_out is not None:
            for mp, c in zip(mode_prefix, codes):
                if mp or c is not None:
                    codes_out.append(mp + (scratch_text(c) if c is not None else "") if mp else c)
                else:
                    codes_out.append(None)
        k0 = self._sample(ids, gens, temps)
        ids = [s + [int(self.numbers[a]), self.comma] for s, a in zip(ids, k0)]
        return [list(p) for p in zip(k0, self._sample(ids, gens, temps))]

    def number_probs(self, ids, batch):
        """Probabilities (n x 1000) of the next number at the sampling temperature."""
        return torch.cat([torch.softmax(self._logits(ids[b:b + batch]) / self.temperature, -1) for b in range(0, len(ids), batch)])

    def run_batch(self, jobs, reps=None):
        """jobs: (Function, seed, tag); reps: replicate label per job (default: the single run of the main rollouts).
        Returns per job (k, y)."""
        K = [np.rint(initial_design(f.i, s) * 999).astype(int).tolist() for f, s, _ in jobs]
        n0 = [len(k) for k in K]
        N = [{} for _ in jobs]                                          # notes / scratchpads written so far, per run
        active_modes = [t for _, _, t in jobs]
        Y = [f(np.array(k) / 999).tolist() for (f, _, _), k in zip(jobs, K)]
        labels = [()] * len(jobs) if reps is None else [("rep", r) for r in reps]
        gens = [torch.Generator().manual_seed(seed_of("student", f.fid, s, t, *l) % 2**31) for (f, s, t), l in zip(jobs, labels)]
        for _ in range(TRIALS):
            live = [j for j in range(len(jobs)) if len(K[j]) < TRIALS]
            if not live:
                break
            temps = [self.temp_at(len(K[j]) - n0[j]) for j in live]
            codes, new_modes = [], []
            pts = self.next_points(
                [(jobs[j][2], K[j], Y[j], n0[j], N[j]) for j in live],
                [gens[j] for j in live],
                temps,
                codes,
                active_modes=[active_modes[j] for j in live],
                mode_out=new_modes,
            )
            for j, p, c, m in zip(live, pts, codes, new_modes):
                active_modes[j] = m
                if c is not None:
                    N[j][len(K[j])] = c
                K[j].append(p)
                Y[j].append(float(jobs[j][0](np.array([p]) / 999)[0]))
        return list(zip(K, Y))


def split_functions(split, n_functions, families):
    """(family, i) list for split ('test' or 'val')."""
    if split == "test":
        assert n_functions <= N_TEST
        return [(fam, BASE + j) for j in range(n_functions) for fam in families]
    if split == "val":
        assert n_functions <= N_VAL
        val_fams = [fam for fam in families if fam not in HELD_OUT]
        return [(fam, BASE + N_TEST + j) for j in range(n_functions) for fam in val_fams]
    raise ValueError(split)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint_dir", required=True)
    ap.add_argument("--tags", nargs="+", default=["GP", "NM", "RS", "BEST"])
    ap.add_argument("--marker", action="store_true", help="model trained with the end of the initial design marked")
    ap.add_argument("--scratch", action="store_true", help="model writes the GP's length scales before a GP point")
    ap.add_argument("--scratch_on_best", action="store_true", help="v4 unified mode token + length scales on GP-mode BEST")
    ap.add_argument("--mode_temp", type=float, default=0.0, help="temperature for move-1 mode token with --scratch_on_best (0 = greedy)")
    ap.add_argument("--split", choices=["test", "val"], default="test", help="function split to roll out on")
    ap.add_argument("--families", nargs="+", default=list(FAMILIES_V3), choices=FAMILIES, help="families to evaluate")
    ap.add_argument("--functions", type=int, default=200, help="functions per family")
    ap.add_argument("--seeds", type=int, default=None, help="seeds per function (default: SEEDS[split])")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--temp_first", type=float, default=None, help="temperature for the first --temp_switch proposals")
    ap.add_argument("--temp_switch", type=int, default=0, help="number of initial proposals using --temp_first")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    seeds = SEEDS[a.split] if a.seeds is None else a.seeds
    s, n = map(int, a.shard.split("/"))
    fns = split_functions(a.split, a.functions, a.families)[s::n]
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in open(out):
            try:
                d = json.loads(line)
                done.add((d["fid"], d["seed"], d["tag"]))
            except json.JSONDecodeError:
                pass
        if not open(out, "rb").read().endswith(b"\n"):
            open(out, "a").write("\n")                             # a line cut by a time limit
    student = Student(
        a.checkpoint_dir, a.marker, a.temperature, a.temp_first, a.temp_switch,
        a.scratch, scratch_on_best=a.scratch_on_best, mode_temp=a.mode_temp,
    )
    t0 = time.time()
    jobs = [(fam, i, sd, tag) for fam, i in fns for sd in range(seeds) for tag in a.tags
            if (f"{fam}-{i}", sd, tag) not in done]
    print(f"{len(jobs)} runs ({len(done)} done)", flush=True)
    cache = {}
    with open(out, "a") as fh:
        for b in range(0, len(jobs), a.batch):
            chunk = jobs[b:b + a.batch]
            cache = {key: cache.get(key) or Function(*key) for key in dict.fromkeys((f, i) for f, i, _, _ in chunk)}
            batch = [(cache[f, i], sd, tag) for f, i, sd, tag in chunk]
            for (fn, sd, tag), (k, y) in zip(batch, student.run_batch(batch)):
                fh.write(json.dumps({"fid": fn.fid, "family": fn.family, "group": fn.group, "i": fn.i, "seed": sd, "tag": tag,
                                     "n_init": len(initial_design(fn.i, sd)), "k": k, "y": y,
                                     "lr": np.round(fn.log_regret(y), 5).tolist()}) + "\n")
            fh.flush()
            print(f"  {min(b + a.batch, len(jobs))}/{len(jobs)}, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
