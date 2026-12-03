import subprocess
import sys
import textwrap
import warnings

import cvxpy as cp
import numpy as np
import pytest

from allocation_fairness.allocation import nash, proportional, water_filling

D = np.array([[1.0, 2.0, 3.0]])
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def test_proportional_short():
    np.testing.assert_allclose(proportional(D, [3.0]), [[0.5, 1.0, 1.5]])


def test_water_filling_short():
    np.testing.assert_allclose(water_filling(D, [3.0]), [[1.0, 1.0, 1.0]])


def test_water_filling_partial():
    np.testing.assert_allclose(water_filling(D, [5.0]), [[1.0, 2.0, 2.0]])


def test_water_filling_below_smallest():
    np.testing.assert_allclose(water_filling(D, [1.5]), [[0.5, 0.5, 0.5]])


def test_nash_alpha_one_is_proportional():
    np.testing.assert_allclose(nash(D, [3.0], alpha=1.0), [[0.5, 1.0, 1.5]], rtol=1e-12)


def test_nash_alpha_zero_is_water_filling():
    np.testing.assert_allclose(nash(D, [3.0], alpha=0.0), [[1.0, 1.0, 1.0]], rtol=1e-12)


def test_nash_half_known_value():
    # no entity is capped, so a_i = P * sqrt(d_i) / sum(sqrt(d))
    root = np.sqrt([1.0, 2.0, 3.0])
    np.testing.assert_allclose(nash(D, [3.0], alpha=0.5), [3.0 * root / root.sum()], rtol=1e-12)


def test_nash_half_with_a_capped_entity():
    # weights 1 : 2 : 10 (alpha = 0.5 on 1, 4, 100); 16 / 13 > 1, so the smallest is capped at 1
    # and the other two share the remaining 15 as 2 : 10 (2.5 stays below its demand of 4)
    a = nash(np.array([[1.0, 4.0, 100.0]]), [16.0], alpha=0.5)
    np.testing.assert_allclose(a, [[1.0, 2.5, 12.5]], rtol=1e-12)


# --- independent checks of the exact Nash rule -------------------------------------------------


def reference_nash_slot(d: np.ndarray, pool: float, alpha: float) -> np.ndarray:
    """Obviously-correct reference: bisection on lambda in sum(min(d_i, lambda * w_i)) = pool."""
    d = np.asarray(d, dtype=float)
    if pool <= 0 or d.sum() == 0:
        return np.zeros_like(d)
    if pool >= d.sum():
        return d.copy()
    w = np.zeros_like(d)
    positive = d > 0
    w[positive] = d[positive] ** alpha
    w /= w.sum()
    lo, hi = 0.0, float(np.max(d[positive] / w[positive]))
    for _ in range(2000):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        if np.minimum(d, mid * w).sum() < pool:
            lo = mid
        else:
            hi = mid
    return np.minimum(d, hi * w)


def edge_slots() -> tuple[np.ndarray, np.ndarray]:
    """Hand-picked short slots, padded with zero demand to a common width.

    A negative pool ``-k`` stands for the pool ``k`` ulps below the slot's total demand.
    """
    cases = [
        ([2.0, 2.0, 2.0, 1.0, 1.0], 5.0),  # ties
        ([0.0, 3.0, 0.0, 1.0, 5.0], 4.0),  # zero-demand entities
        ([0.1, 0.2, 0.3, 0.7], -3),  # pool a few ulps below the total demand
        ([1.0, 2.0, 3.0, 50.0], 1e-9),  # pool far below the smallest demand
        ([0.0, 0.0, 4.0, 0.0], 1.5),  # single positive-demand entity
        ([1e-6, 1e-3, 1.0, 1e3, 1e6], 5e5),  # widely spread demands
        ([1e-6, 1e-3, 1.0, 1e3, 1e6], 1e-3),
        ([1e-6, 1e-3, 1.0, 1e3, 1e6], -3),
        ([1e6, 1e-6, 1e6, 1e-6, 3.0, 3.0], 2.0),  # spread with ties
        # pool tiny against the largest demand but above the small ones: the capped total must
        # not carry the rounding error of the largest demand
        ([1e-8, 1e-8, 2e5, 1e-8], 2e-7),
        ([23.0, 1.8e-12, 0.0], 2.3e-11),
        # pool one ulp below the total and demands spanning ~1e16: at alpha = 1 the cap ratios
        # tie only up to rounding noise (re-review N1; the first slot once came out all zero)
        (
            [3088.1085947566057, 57007100.514902, 6936916.897145359, 0.1751847066903912,
             812181865.94445, 7.381958493113467e-08],
            -1,
        ),
        (
            [0.04574427506035281, 0.0003856864214561303, 161109.35854488896,
             0.004885285497077549, 0.0010722214678734487, 8940381.995370291, 205.9195240279094,
             0.24507095795122222, 49935.999484810694, 0.0002939430518913313,
             1.1392881577129146e-06, 1296449.425863234, 2.8370234928056966e-05,
             3.4264191347610054e-06, 0.0009066418544954617, 2.105832710082173e-07],
            -1,
        ),
    ]  # fmt: skip
    width = max(len(d) for d, _ in cases)
    demand = np.zeros((len(cases), width))
    pool = np.zeros(len(cases))
    for t, (d, p) in enumerate(cases):
        demand[t, : len(d)] = d
        if p < 0:
            ulps, p = -p, demand[t].sum()
            for _ in range(ulps):
                p = np.nextafter(p, 0.0)
        pool[t] = p
    return demand, pool


def random_slots(seed: int, slots: int = 200, entities: int = 9) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    demand = np.exp(rng.normal(0.0, 2.0, size=(slots, entities)))  # heavy-tailed
    demand[rng.random(demand.shape) < 0.2] = 0.0
    half = entities // 2
    demand[::7, :half] = demand[::7, [half]]  # ties
    demand[1::11, 1:] = 0.0  # a single positive-demand entity
    demand[2::13, 0] = 0.0
    demand[2::13, 1:] = 1.0  # all non-zero demands equal
    total = demand.sum(axis=1)
    pool = rng.uniform(0.0, 1.0, size=slots) * total
    pool[3::17] = np.nextafter(total[3::17], 0.0)
    pool[4::19] = total[4::19] * 1e-9
    return demand, pool


def all_test_slots() -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        edge_slots(),
        random_slots(0),
        random_slots(1, entities=3),
        random_slots(2, entities=30),
    ]


def assert_close_per_pool(actual, expected, pool, tol):
    """Largest per-entity difference in each slot is at most ``tol`` times that slot's pool."""
    gap = np.abs(np.asarray(actual) - np.asarray(expected)).max(axis=1)
    assert np.all(gap <= tol * np.asarray(pool)), (gap / np.asarray(pool)).max()


@pytest.mark.parametrize("demand, pool", all_test_slots())
def test_water_filling_matches_bisection_reference(demand, pool):
    # at alpha = 0 the reference weights are equal, which is the water-filling problem
    expected = np.array([reference_nash_slot(d, p, 0.0) for d, p in zip(demand, pool, strict=True)])
    assert_close_per_pool(water_filling(demand, pool), expected, pool, 1e-12)


@pytest.mark.parametrize("demand, pool", all_test_slots())
def test_nash_alpha_zero_equals_water_filling(demand, pool):
    assert_close_per_pool(nash(demand, pool, alpha=0.0), water_filling(demand, pool), pool, 1e-12)


@pytest.mark.parametrize("demand, pool", all_test_slots())
def test_nash_alpha_one_equals_proportional(demand, pool):
    assert_close_per_pool(nash(demand, pool, alpha=1.0), proportional(demand, pool), pool, 1e-12)


@pytest.mark.parametrize("demand, pool", [*all_test_slots(), random_slots(5, entities=200)])
def test_nash_alpha_one_is_identical_to_proportional(demand, pool):
    np.testing.assert_array_equal(nash(demand, pool, alpha=1.0), proportional(demand, pool))


def test_nash_alpha_one_one_ulp_below_with_wide_spread():
    # re-review N1, verbatim: this slot came out as all zeros at alpha = 1
    d = np.array([[3088.1085947566057, 57007100.514902, 6936916.897145359,
                   0.1751847066903912, 812181865.94445, 7.381958493113467e-08]])  # fmt: skip
    p = np.nextafter(d.sum(axis=1), 0.0)
    a = nash(d, p, alpha=1.0)
    np.testing.assert_allclose(a.sum(axis=1), p, rtol=1e-15)
    assert np.all(a >= 0.0) and np.all(a <= d)


@pytest.mark.parametrize("bad", [np.nan, -1.0])
def test_nash_alpha_one_still_validates_input(bad):
    with pytest.raises(ValueError, match="demand"):
        nash(np.array([[1.0, bad]]), [1.0], alpha=1.0)
    with pytest.raises(ValueError, match="pool"):
        nash(D, [bad], alpha=1.0)
    with pytest.raises(ValueError, match="pool"):
        nash(np.ones((3, 2)), [1.0], alpha=1.0)


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("demand, pool", all_test_slots())
def test_nash_matches_bisection_reference(demand, pool, alpha):
    expected = np.array(
        [reference_nash_slot(d, p, alpha) for d, p in zip(demand, pool, strict=True)]
    )
    assert_close_per_pool(nash(demand, pool, alpha=alpha), expected, pool, 1e-12)


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("demand, pool", all_test_slots())
def test_nash_satisfies_kkt_conditions(demand, pool, alpha):
    a = nash(demand, pool, alpha=alpha)
    assert np.all(a >= 0.0) and np.all(a <= demand)
    np.testing.assert_allclose(a.sum(axis=1), pool, rtol=1e-12)
    assert np.all(a[demand == 0] == 0.0)
    for d, p, x in zip(demand, pool, a, strict=True):
        positive = d > 0
        w = d[positive] ** alpha / (d[positive] ** alpha).sum()
        ratio = x[positive] / w
        below = x[positive] < d[positive] * (1 - 1e-9)
        if below.any():
            level = ratio[below]
            # entities below their demand share the same a_i / w_i ...
            np.testing.assert_allclose(level, level[0], rtol=1e-9)
            # ... and capped entities have a ratio d_i / w_i that is not above it
            assert np.all(ratio[~below] <= level[0] * (1 + 1e-9))
        else:  # everyone is at demand only when the pool is (up to rounding) the total demand
            assert p == pytest.approx(d.sum(), rel=1e-12)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("scale", [1e-9, 1e-6, 1e-3, 1e3, 1e6, 1e9])
def test_nash_is_scale_invariant(scale, alpha):
    demand, pool = random_slots(3)
    expected = nash(demand, pool, alpha=alpha) * scale
    actual = nash(demand * scale, pool * scale, alpha=alpha)
    assert_close_per_pool(actual, expected, pool * scale, 1e-12)


def test_nash_matches_cvxpy_on_random_short_slots():
    """Parity with a convex solver on the problem without any stabiliser."""
    rng = np.random.default_rng(4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(30):
            n = int(rng.integers(2, 9))
            d = rng.uniform(0.1, 3.0, size=n)
            pool = rng.uniform(0.05, 0.95) * d.sum()
            alpha = float(rng.uniform(0.0, 1.0))
            w = d**alpha / (d**alpha).sum()
            x = cp.Variable(n)
            problem = cp.Problem(cp.Maximize(w @ cp.log(x)), [x >= 0, x <= d, cp.sum(x) <= pool])
            problem.solve(solver=cp.CLARABEL)
            assert problem.status == cp.OPTIMAL
            got = nash(d[None, :], [pool], alpha=alpha)[0]
            assert np.abs(got - x.value).max() <= 1e-3 * pool


def test_nash_needs_no_solver():
    script = textwrap.dedent(
        """
        import sys
        for name in ("cvxpy", "scs", "clarabel"):
            sys.modules[name] = None  # any import of these now raises ImportError
        import numpy as np
        from allocation_fairness.allocation import nash
        print(nash(np.array([[1.0, 2.0, 3.0]]), [3.0], alpha=1.0).round(6).tolist())
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[[0.5, 1.0, 1.5]]"


# --- contract shared by the three rules --------------------------------------------------------


@pytest.mark.parametrize("rule", [proportional, water_filling, nash])
class TestContract:
    @pytest.mark.parametrize("pool", [6.0, 9.0])
    def test_sufficient_pool_gives_demand(self, rule, pool):
        np.testing.assert_allclose(rule(D, [pool]), D)

    def test_zero_pool_gives_zeros(self, rule):
        np.testing.assert_array_equal(rule(D, [0.0]), np.zeros((1, 3)))

    def test_zero_demand_slot(self, rule):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            a = rule(np.zeros((1, 3)), [2.0])
        assert np.all(np.isfinite(a))
        np.testing.assert_array_equal(a, np.zeros((1, 3)))

    def test_zero_demand_entity_gets_zero(self, rule):
        a = rule(np.array([[0.0, 2.0, 4.0]]), [3.0])
        assert a[0, 0] == 0.0
        assert a.sum() == pytest.approx(3.0, rel=1e-12)

    def test_random_slots_respect_contract(self, rule):
        rng = np.random.default_rng(0)
        demand = rng.uniform(0.0, 5.0, size=(50, 6))
        demand[rng.random(demand.shape) < 0.2] = 0.0
        pool = rng.uniform(0.0, 1.5, size=50) * demand.sum(axis=1)
        pool[::10] = 0.0
        a = rule(demand, pool)
        assert np.all(np.isfinite(a))
        assert np.all(a >= 0.0)
        assert np.all(a <= demand)
        np.testing.assert_allclose(
            a.sum(axis=1), np.minimum(pool, demand.sum(axis=1)), rtol=1e-9, atol=1e-12
        )

    def test_pool_just_below_total_demand(self, rule):
        rng = np.random.default_rng(2)
        demand = rng.uniform(0.01, 5.0, size=(300, 17))
        demand[rng.random(demand.shape) < 0.3] = 0.0
        total = demand.sum(axis=1)
        pool = np.nextafter(total, 0.0)
        pool[pool == 0.0] = 1.0  # unreachable in practice; keep every slot non-empty
        a = rule(demand, pool)
        np.testing.assert_allclose(a.sum(axis=1), pool, rtol=1e-9)
        assert np.all(a <= demand)

    def test_pool_shape_mismatch_raises(self, rule):
        with pytest.raises(ValueError, match="pool"):
            rule(np.ones((3, 2)), [1.0])
        with pytest.raises(ValueError, match="pool"):
            rule(np.ones((3, 2)), 1.0)

    def test_demand_must_be_2d(self, rule):
        with pytest.raises(ValueError, match="demand"):
            rule(np.ones(3), [1.0])

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0])
    def test_invalid_demand_raises(self, rule, bad):
        with pytest.raises(ValueError, match="demand"):
            rule(np.array([[1.0, bad, 2.0]]), [2.0])

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0])
    def test_invalid_pool_raises(self, rule, bad):
        with pytest.raises(ValueError, match="pool"):
            rule(D, [bad])

    def test_shape_and_dtype(self, rule):
        demand = np.array([[1, 2, 3], [0, 4, 4]])  # integer input
        a = rule(demand, [3, 5])
        assert a.shape == (2, 3)
        assert a.dtype == np.float64
