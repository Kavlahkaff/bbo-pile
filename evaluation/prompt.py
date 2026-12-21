"""The one place that defines the prompt, used by the export and by the rollouts."""
import math
from syne_tune.config_space import uniform

from open_optformer.history import History

CONFIG_SPACE = {"x0": uniform(0.0, 1.0), "x1": uniform(0.0, 1.0)}
TOKENS_PER_TRIAL = 6  # 2D legacy constant: x0 , x1 * y |
# Scratchpad before a GP/TuRBO proposal: <0>l0,...,l_{d-1}& and then the point, also inside the history.
# Both brackets and <1>..<4> are single tokens of the marker and Stage-1 tokenizers used nowhere else in lines.
SCRATCH_OPEN, SCRATCH_CLOSE = "<0>", "&"
LS_RANGE = (0.02, 2.0)                  # legacy 2D datagen.optimizers.LS_BOUNDS
LS_DEFAULT = (0.2, 0.2)                 # written where the legacy 2D teacher could not fit its GP

# Explicit optimizer mode tokens (already single user-defined tokens in train_tokenizer.py: <0>..<14>)
MODE_TOKENS = {"GP": "<1>", "BOBYQA": "<2>", "TURBO": "<3>", "NM": "<4>"}
MODE_FROM_TOKEN = {v: k for k, v in MODE_TOKENS.items()}
SCRATCH_OPTS = ("GP", "TURBO")


def ls_range_for_dim(dim: int) -> tuple[float, float]:
    """Stage-1 Hvarfner-scaled length-scale bounds (matching probe.optimizers._run_gp / _run_turbo)."""
    s = math.sqrt(int(dim))
    return (0.01 * s, 10.0 * s)


def ls_default_for_dim(dim: int) -> list[float]:
    """Default length scales written when a Stage-1 GP/TuRBO step had no fit (e.g. warmup)."""
    s = math.sqrt(int(dim))
    return [0.2 * s] * int(dim)


def quantize_ls(ls) -> list[int]:
    from open_optformer.history import quantize
    return [max(0, min(999, quantize(float(v), *LS_RANGE, log_scale=True))) for v in ls]


def quantize_ls_dim(ls, dim: int) -> list[int]:
    """Log-quantize a d-dimensional Stage-1 length-scale vector into [0..999]."""
    from open_optformer.history import quantize
    lo, hi = ls_range_for_dim(dim)
    vals = ls_default_for_dim(dim) if ls is None else ls
    return [max(0, min(999, quantize(float(v), lo, hi, log_scale=True))) for v in vals]


def scratch_text(codes) -> str:
    return SCRATCH_OPEN + ",".join(str(int(v)) for v in codes) + SCRATCH_CLOSE


def note_text(val) -> str:
    """Format a trial note: a pre-formatted string (e.g. '<1><0>400,500&') or a list of scratchpad codes."""
    if isinstance(val, str):
        return val
    return scratch_text(val)


def config_space_of(dim: int) -> dict:
    """Return uniform [0, 1]^dim config space dict with keys x0..x{dim-1}."""
    return {f"x{j}": uniform(0.0, 1.0) for j in range(int(dim))}


def make_history(tag, k=(), y=(), n_init=None, dim=None, notes=None):
    """Build History for arbitrary dimension d >= 1.

    k: points on the token grid (0..999)^d; y: objective values.
    n_init: size of the initial design to mark its end with INIT; None = no marker.
    dim: explicit dimension (inferred from k[0] if omitted, or 2 when k is empty).
    notes: {t: str or list[int]} written before trial t (mode tokens and/or length-scale scratchpad).
    """
    d = int(dim) if dim is not None else (len(k[0]) if len(k) else 2)
    h = History(
        name="f",
        algorithm=tag,
        config_space=config_space_of(d),
        remove_names=True,
        space_first=True,
        n_init=n_init,
        notes={int(t): note_text(c) for t, c in (notes or {}).items() if c is not None and c != ""},
    )
    for pt, v in zip(k, y):
        if len(pt) != d:
            raise ValueError(f"Expected point of dim {d}, got len={len(pt)}")
        h.add_trial({f"x{j}": pt[j] / 999 for j in range(d)}, float(v))
    return h
