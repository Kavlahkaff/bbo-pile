"""The one place that defines the prompt, used by the export and by the rollouts."""
from syne_tune.config_space import uniform

from open_optformer.history import History

CONFIG_SPACE = {"x0": uniform(0.0, 1.0), "x1": uniform(0.0, 1.0)}
TOKENS_PER_TRIAL = 6  # 2D legacy constant: x0 , x1 * y |
# Scratchpad before every GP proposal of tag GP (variant log_marker_ls): <0>l0,l1& and then the point, also inside the
# history. Both brackets are single tokens of the marker tokenizer that the 2D lines use nowhere else.
# l = the length scales of the teacher's fit on the points before, log-quantised over LS_RANGE.
SCRATCH_OPEN, SCRATCH_CLOSE = "<0>", "&"
LS_RANGE = (0.02, 2.0)                  # datagen.optimizers.LS_BOUNDS
LS_DEFAULT = (0.2, 0.2)                 # written where the teacher could not fit its GP (and played randomly)


def quantize_ls(ls) -> list[int]:
    from open_optformer.history import quantize
    return [quantize(float(v), *LS_RANGE, log_scale=True) for v in ls]


def scratch_text(codes) -> str:
    return SCRATCH_OPEN + ",".join(str(int(v)) for v in codes) + SCRATCH_CLOSE


def config_space_of(dim: int) -> dict:
    """Return uniform [0, 1]^dim config space dict with keys x0..x{dim-1}."""
    return {f"x{j}": uniform(0.0, 1.0) for j in range(int(dim))}


def make_history(tag, k=(), y=(), n_init=None, dim=None, notes=None):
    """Build History for arbitrary dimension d >= 1.

    k: points on the token grid (0..999)^d; y: objective values.
    n_init: size of the initial design to mark its end with INIT; None = no marker.
    dim: explicit dimension (inferred from k[0] if omitted, or 2 when k is empty).
    notes: {t: length-scale codes} written as a scratchpad before trial t.
    """
    d = int(dim) if dim is not None else (len(k[0]) if len(k) else 2)
    h = History(
        name="f",
        algorithm=tag,
        config_space=config_space_of(d),
        remove_names=True,
        space_first=True,
        n_init=n_init,
        notes={int(t): scratch_text(c) for t, c in (notes or {}).items()},
    )
    for pt, v in zip(k, y):
        if len(pt) != d:
            raise ValueError(f"Expected point of dim {d}, got len={len(pt)}")
        h.add_trial({f"x{j}": pt[j] / 999 for j in range(d)}, float(v))
    return h
