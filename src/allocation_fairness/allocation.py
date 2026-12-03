"""Allocation rules: share a divisible pool among entities with demands, one slot at a time.

All rules take ``demand`` of shape ``(T, N)`` and ``pool`` of shape ``(T,)`` and return an
allocation of shape ``(T, N)``. Per slot, with demand ``d``, pool ``P`` and ``D = sum(d)``:

- ``P >= D``: everyone gets their demand.
- ``P == 0`` or ``D == 0``: everyone gets zero.
- otherwise ``0 <= a_i <= d_i`` and ``sum(a) == P``, split according to the rule.
"""

import numpy as np


def short_slots(demand: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """Mask of the slots with a positive pool that is smaller than the total demand."""
    return (pool > 0) & (pool < demand.sum(axis=1))


def _sum_before(x: np.ndarray) -> np.ndarray:
    """Row-wise sum of the entries before each column: ``out[:, k] = x[:, :k].sum(axis=1)``.

    Unlike ``cumsum(x) - x`` it does not carry the rounding error of a large ``x[:, k]``, which
    matters when the pool is tiny next to the largest demand.
    """
    out = np.zeros_like(x)
    np.cumsum(x[:, :-1], axis=1, out=out[:, 1:])
    return out


def _prepare(demand, pool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(d, P, short, alloc)``.

    ``short`` marks slots with ``0 < P < D`` that a rule must split; ``alloc`` is the result
    for all other slots (demand when the pool suffices, zero otherwise) and zero for short slots.
    """
    d = np.asarray(demand, dtype=float)
    p = np.asarray(pool, dtype=float)
    if d.ndim != 2:
        raise ValueError(f"demand must be 2-dimensional (slots, entities), got shape {d.shape}")
    if p.shape != (d.shape[0],):
        raise ValueError(f"pool must have shape ({d.shape[0]},), one value per slot; got {p.shape}")
    for name, values in (("demand", d), ("pool", p)):
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f"{name} must be finite and non-negative")
    short = short_slots(d, p)
    alloc = np.where((p >= d.sum(axis=1))[:, None], d, 0.0)
    return d, p, short, alloc


def proportional(demand, pool) -> np.ndarray:
    """Split a short pool in proportion to demand: ``a_i = d_i * P / D``."""
    d, p, short, alloc = _prepare(demand, pool)
    alloc[short] = d[short] * (p[short] / d[short].sum(axis=1))[:, None]
    return alloc


def water_filling(demand, pool) -> np.ndarray:
    """Equal split capped at demand: ``a_i = min(d_i, lam)`` with ``lam`` chosen so ``sum(a) = P``."""
    d, p, short, alloc = _prepare(demand, pool)
    ds, ps = d[short], p[short]
    n = ds.shape[1]
    ascending = np.sort(ds, axis=1)
    # served[:, k] = total demand of the k smallest entities (k = 0 .. n-1)
    served = _sum_before(ascending)
    # level[:, k] = equal share of what is left if only the k smallest are fully served
    level = (ps[:, None] - served) / (n - np.arange(n))
    # smallest k whose level does not exceed the next-smallest demand (always exists: P < D)
    fits = level <= ascending
    # Exact arithmetic guarantees the last column; rounding can break it when P is a few ulps below D.
    fits[:, -1] = True
    k = np.argmax(fits, axis=1)
    lam = level[np.arange(len(ps)), k]
    alloc[short] = np.minimum(ds, lam[:, None])
    return alloc


def nash(demand, pool, alpha: float = 0.5) -> np.ndarray:
    """Weighted Nash-product split of a short pool, solved exactly per slot.

    Maximises ``sum(w_i * ln(a_i))`` subject to ``0 <= a_i <= d_i`` and ``sum(a) <= P``, with
    ``w_i = d_i**alpha / sum(d**alpha)`` over the entities with positive demand; entities without
    demand get nothing. The optimum is a weighted water-filling: ``a_i = min(d_i, lam * w_i)``
    with ``lam`` chosen so ``sum(a) = P``. ``alpha = 0`` gives the water-filling rule and
    ``alpha = 1`` the proportional rule.
    """
    d, p, short, alloc = _prepare(demand, pool)
    if alpha == 1:
        # Every cap ratio ties, so the optimum is the proportional split itself. Computing it
        # below would let rounding noise in the tied ratios pick the level when P is one ulp
        # below D, which can under-allocate the slot.
        return proportional(d, p)
    if not short.any():
        return alloc
    ds, ps = d[short], p[short]
    positive = ds > 0
    # Weights relative to the slot's largest demand: free of the data's unit, and d**alpha cannot
    # overflow. A common factor does not change the solution. Zero demand gets weight 0 (and not
    # 0.0**0 == 1 at alpha = 0).
    relative = ds / ds.max(axis=1, keepdims=True)
    w = np.where(positive, relative**alpha, 0.0)
    # Cap ratio r_i = d_i / w_i: once the level lam reaches it, entity i is held at its demand.
    # Zero-demand entities get ratio 0, so they come first and add neither demand nor weight.
    ratio = np.divide(ds, w, out=np.zeros_like(ds), where=positive)
    order = np.argsort(ratio, axis=1, kind="stable")
    d_sorted = np.take_along_axis(ds, order, axis=1)
    w_sorted = np.take_along_axis(w, order, axis=1)
    r_sorted = np.take_along_axis(ratio, order, axis=1)
    # capped[:, k] = demand of the k entities with the smallest ratio (k = 0 .. n-1)
    capped = _sum_before(d_sorted)
    # weight[:, k] = weight of all the others, summed from the end so small weights are kept
    weight = np.cumsum(w_sorted[:, ::-1], axis=1)[:, ::-1]
    # level[:, k] = lam if exactly the first k entities are capped
    level = (ps[:, None] - capped) / weight
    # smallest k whose level does not exceed the next ratio (always exists: P < D)
    fits = level <= r_sorted
    # Exact arithmetic guarantees the last column; rounding can break it when P is a few ulps below D.
    fits[:, -1] = True
    k = np.argmax(fits, axis=1)
    lam = level[np.arange(len(ps)), k]
    # The clip at 0 only catches rounding when P is a few ulps below D.
    alloc[short] = np.clip(lam[:, None] * w, 0.0, ds)
    return alloc
