"""Several whole runs per block, without the model noticing: attention stays inside a run and positions restart with it.

The first token of every line (`start_id`) occurs nowhere else in a line, so a block needs no extra data about its runs.
Padding after the last run belongs to that run; attention is causal and the loss skips padding, so it has no effect."""
from typing import Optional

import torch

from litgpt.model import GPT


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

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        run, pos = runs_of(idx, self.start_id)
        mask, cos, sin = run_mask(run), self.cos[pos], self.sin[pos]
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
) -> torch.Tensor:
    """Targets without loss become -100: padding, and everything up to and including `mask_until_id`.
    With `start_id` this holds for every run of a block, and the first token of the next run is no target either.
    prefix_loss="last": in runs that do not end with `bar_id` (prefix lines) only the last point keeps its loss, because only
    there the values are scaled as at inference."""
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


def count_actions(input_ids: torch.Tensor, targets: torch.Tensor, bar_id: int, mask_until_id: int) -> torch.Tensor:
    """Points with a loss on their first coordinate, i.e. the choices the model is trained to predict."""
    return (((input_ids == bar_id) | (input_ids == mask_until_id)) & (targets != -100)).sum()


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
