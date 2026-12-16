"""The one place that defines the prompt, used by the export and by the rollouts."""
from syne_tune.config_space import uniform

from open_optformer.history import History

CONFIG_SPACE = {"x0": uniform(0.0, 1.0), "x1": uniform(0.0, 1.0)}
TOKENS_PER_TRIAL = 6  # 2D legacy constant: x0 , x1 * y |


def config_space_of(dim: int) -> dict:
    """Return uniform [0, 1]^dim config space dict with keys x0..x{dim-1}."""
    return {f"x{j}": uniform(0.0, 1.0) for j in range(int(dim))}


def make_history(tag, k=(), y=(), n_init=None, dim=None):
    """Build History for arbitrary dimension d >= 1.

    k: points on the token grid (0..999)^d; y: objective values.
    n_init: size of the initial design to mark its end with INIT; None = no marker.
    dim: explicit dimension (inferred from k[0] if omitted, or 2 when k is empty).
    """
    d = int(dim) if dim is not None else (len(k[0]) if len(k) else 2)
    h = History(
        name="f",
        algorithm=tag,
        config_space=config_space_of(d),
        remove_names=True,
        space_first=True,
        n_init=n_init,
    )
    for pt, v in zip(k, y):
        if len(pt) != d:
            raise ValueError(f"Expected point of dim {d}, got len={len(pt)}")
        h.add_trial({f"x{j}": pt[j] / 999 for j in range(d)}, float(v))
    return h
