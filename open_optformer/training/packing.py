"""Several whole runs per block, without the model noticing: attention stays inside a run and positions restart with it.

The first token of every line (`start_id`) occurs nowhere else in a line, so a block needs no extra data about its runs.
Padding after the last run belongs to that run; attention is causal and the loss skips padding, so it has no effect.

Flags (GP imitation experiments). A stored token is id + FLAG_OFFSET * flags; `split_flags` undoes it.
  NOLOSS   the token is no target (a mistake of a DART run, the history of a shuffled prefix line)
  BSTART   first token of a branch: another draw of the teacher for the last point of the line. A branch is
           [sep, k0, ",", k1], appended after the line; sep repeats the line's token before k0 (| INIT or &). It sees the line
           up to that token (not including it) and itself, and takes the positions of the line's last point, so each branch is
           computed exactly as if it were that last point. Its first token is no target.
  BRANCH   the other tokens of a branch
Data without flags is stored and trained exactly as before."""
import json
from typing import Optional

import torch

from litgpt.model import GPT

FLAG_OFFSET, NOLOSS, BSTART, BRANCH = 4096, 1, 2, 4


def split_flags(raw: torch.Tensor):
    """Stored tokens -> (ids, flags)."""
    return raw % FLAG_OFFSET, raw // FLAG_OFFSET


def structure(ids: torch.Tensor, flags: Optional[torch.Tensor], start_id: int):
    """ids, flags (B x T) -> attention mask (B x 1 x T x T) and RoPE positions (B x T)."""
    run, pos = runs_of(ids, start_id)
    if flags is None:
        return run_mask(run), pos
    br = (flags & (BSTART | BRANCH)) != 0
    at = torch.arange(ids.size(1), device=ids.device).expand_as(ids)
    bid = torch.where(br, ((flags & BSTART) != 0).long().cumsum(1), 0)             # branch number in the block, 0 = line
    first = torch.full((ids.size(0), ids.size(1) + 1), ids.size(1), dtype=torch.long, device=ids.device)
    first.scatter_reduce_(1, run, torch.where((flags & BSTART) != 0, pos, ids.size(1)), "amin")   # the line ends here
    attach = first.gather(1, run) - 4                                              # position of the line's token before k0
    bstart = torch.where((flags & BSTART) != 0, at, 0).cummax(1).values
    pos = torch.where(br, attach + at - bstart, pos)
    same_run = run[:, :, None] == run[:, None, :]
    line_j = ~br[:, None, :]
    sees = line_j & (~br[:, :, None] | (pos[:, None, :] < attach[:, :, None]))
    sees = sees | (br[:, :, None] & (bid[:, :, None] == bid[:, None, :]))
    return (same_run & sees).tril()[:, None], pos


def flag_line(ids: list, meta: dict, ids_of: dict) -> list:
    """Token ids of one line and its json (compile_traces.py) -> stored tokens with flags.
    ids_of: {"|": id, "INIT": id, ",": id, "&": id or None, "numbers": [id of "0", ...]}."""
    flags = [0] * len(ids)
    bar, init, comma = ids_of["|"], ids_of["INIT"], ids_of[","]
    seps = [j for j, x in enumerate(ids) if x == bar or x == init]
    bars = [j for j, x in enumerate(ids) if x == bar]
    if meta.get("loss") == "last":                                 # only the last point keeps its loss
        for j in range(seps[-1] + 1):
            flags[j] |= NOLOSS
    for t in meta.get("noloss", []):                               # point t: after the separator before it, up to its |
        lo = bars[t - 1] + 1
        if ids[lo] == init:
            lo += 1
        for j in range(lo, bars[t] + 1):
            flags[j] |= NOLOSS
    out = [x + FLAG_OFFSET * f for x, f in zip(ids, flags)]
    if meta.get("branches"):
        sep = ids[-4]
        if not (sep in (bar, init, ids_of.get("&")) and ids[-2] == comma):
            raise ValueError("branches need a line that ends with its last point (a prefix line)")
        for a, b in meta["branches"]:
            out += [sep + FLAG_OFFSET * BSTART] + [x + FLAG_OFFSET * BRANCH for x in (ids_of["numbers"][a], comma, ids_of["numbers"][b])]
    return out


def parse_line(line: str):
    """compile_traces.py line -> (text, meta)."""
    text, _, meta = line.partition("\t")
    return text, (json.loads(meta) if meta else {})


def runs_of(ids: torch.Tensor, start_id: int):
    """ids (B x T) -> number of the run (1, 2, ...) and position inside the run, for every token."""
    start = ids == start_id
    at = torch.arange(ids.size(1), device=ids.device).expand_as(ids)
    return start.cumsum(1), at - torch.where(start, at, 0).cummax(1).values


def run_mask(run: torch.Tensor) -> torch.Tensor:
    """Attention mask (B x 1 x T x T), True = visible: earlier tokens of the same run."""
    return (run[:, :, None] == run[:, None, :]).tril()[:, None]


class PackedGPT(GPT):
    """litgpt's GPT for blocks with several runs. Same parameters and checkpoints; a block with one run gives GPT's output."""

    start_id: Optional[int] = None

    def forward(self, idx: torch.Tensor, flags: Optional[torch.Tensor] = None) -> torch.Tensor:
        mask, pos = structure(idx, flags, self.start_id)
        cos, sin = self.cos[pos], self.sin[pos]
        x = self.transformer.wte(idx)
        if self.config.scale_embeddings:
            x = x * torch.tensor(self.config.n_embd**0.5, dtype=x.dtype)
        for block in self.transformer.h:
            x = block(x, cos, sin, mask)
        return self.lm_head(self.transformer.ln_f(x))


def mask_targets(
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    pad_token_id: Optional[int] = None,
    mask_until_id: Optional[int] = None,
    start_id: Optional[int] = None,
    bar_id: Optional[int] = None,
    prefix_loss: str = "all",
    flags: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Targets without loss become -100: padding, and everything up to and including `mask_until_id`.
    With `start_id` this holds for every run of a block, and the first token of the next run is no target either.
    prefix_loss="last": in runs that do not end with `bar_id` (prefix lines) only the last point keeps its loss, because only
    there the values are scaled as at inference.
    flags: the flags of the targets (split_flags); NOLOSS and BSTART targets get no loss."""
    if flags is not None:
        targets = targets.masked_fill((flags & (NOLOSS | BSTART)) != 0, -100)
    if pad_token_id is None and mask_until_id is None and start_id is None:
        return targets
    out = targets.clone()
    if pad_token_id is not None:
        out[targets == pad_token_id] = -100
    if start_id is None:
        if mask_until_id is not None:
            seen = (input_ids == mask_until_id).cumsum(dim=1) > 0
            out = out.masked_fill(seen[:, -1:] & ~seen, -100)
        return out
    out = out.masked_fill(targets == start_id, -100)
    if prefix_loss == "last" and flags is not None and bool(((flags & (BSTART | BRANCH)) != 0).any()):
        raise ValueError("prefix_loss='last' does not know branches; use the loss flags instead")
    run, pos = runs_of(input_ids, start_id)
    at = torch.arange(input_ids.size(1), device=input_ids.device)
    first = (at - pos).clamp(min=0)                                    # where the run of each token starts
    if mask_until_id is not None:
        c = (input_ids == mask_until_id).cumsum(1)
        out = out.masked_fill(c - c.gather(1, first) == 0, -100)       # the run starts with start_id, which is not mask_until_id
    if prefix_loss == "last":
        n = int(run.max()) + 1
        real = targets != -1 if pad_token_id is None else targets != pad_token_id
        real = real & (targets != start_id)                            # targets that belong to the run of their input token
        last = torch.zeros((len(run), n), dtype=torch.long, device=run.device)
        last.scatter_reduce_(1, run, torch.where(real, at + 1, 0), "amax")       # position (in inputs) of the run's last token
        full_ids = torch.cat([input_ids, targets[:, -1:]], 1)
        prefix = full_ids.gather(1, last) != bar_id                              # per run
        sep = (input_ids == bar_id) | (input_ids == mask_until_id)
        sep_at = torch.zeros_like(last).scatter_reduce_(1, run, torch.where(sep, at, 0), "amax")  # last separator of the run
        out = out.masked_fill(prefix.gather(1, run) & (at < sep_at.gather(1, run)), -100)
    elif prefix_loss != "all":
        raise ValueError(prefix_loss)
    return out


def count_actions(input_ids: torch.Tensor, targets: torch.Tensor, bar_id: int, mask_until_id: int,
                  close_id: Optional[int] = None, open_id: Optional[int] = None,
                  mode_ids: Optional[tuple[int, ...]] = None) -> torch.Tensor:
    """Points with a loss on their first coordinate, i.e. the choices the model is trained to predict (branches included).
    With a scratchpad (<0>l0,...,l_{d-1}&k0,...) or mode tokens (<1>..<4>), the first coordinate follows close_id or a
    mode token, while open_id / mode tokens themselves are not counted as coordinate actions."""
    sep = (input_ids == bar_id) | (input_ids == mask_until_id)
    if close_id is not None:
        sep = sep | (input_ids == close_id)
    if mode_ids:
        for mid in mode_ids:
            sep = sep | (input_ids == mid)
    ok = targets != -100
    if open_id is not None:
        ok = ok & (targets != open_id)
    if mode_ids:
        for mid in mode_ids:
            ok = ok & (targets != mid)
    return (sep & ok).sum()


def pack(lines, capacity: int, open_blocks: int = 64):
    """Best fit in order of arrival: lists of token lists with at most `capacity` tokens. Every line is used once and stays whole."""
    blocks = []                                                        # [free, lines]
    for x in lines:
        if len(x) > capacity:
            raise ValueError(f"line of {len(x)} tokens does not fit into a block of {capacity}")
        fit = [b for b in blocks if b[0] >= len(x)]
        if fit:
            b = min(fit, key=lambda b: b[0])
        else:
            if len(blocks) >= open_blocks:
                full = min(blocks, key=lambda b: b[0])
                blocks.remove(full)
                yield full[1]
            b = [capacity, []]
            blocks.append(b)
        b[0] -= len(x)
        b[1].append(x)
    for b in blocks:
        yield b[1]
