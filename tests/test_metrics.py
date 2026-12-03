import numpy as np
import pytest

from allocation_fairness.metrics import _clamp, atkinson, gini, jain, theil, zero_share

X = [420, 380, 510, 60, 300, 275, 40, 610, 350, 0]  # made-up worked example


def test_worked_example():
    assert gini(X) == pytest.approx(0.37164685908319184, abs=1e-12)
    assert jain(X) == pytest.approx(0.69588791045674281, abs=1e-12)
    assert theil(X) == pytest.approx(0.31768499335073108, abs=1e-12)
    assert atkinson(X, 0.1) == pytest.approx(0.03005119764748343, abs=1e-12)
    assert atkinson(X, 0.5) == pytest.approx(0.19521224659554193, abs=1e-12)
    assert zero_share(X) == pytest.approx(0.1)


@pytest.mark.parametrize("eps", [1.0, 1.5, 2.0, 2.5])
def test_atkinson_saturates_with_a_zero(eps):
    assert atkinson(X, eps) == 1.0


def test_equal_values_are_perfectly_fair():
    x = [5.0] * 8
    assert gini(x) == 0.0 and theil(x) == pytest.approx(0.0)
    assert jain(x) == pytest.approx(1.0) and atkinson(x, 0.5) == pytest.approx(0.0)
    assert atkinson(x, 1.0) == pytest.approx(0.0) and zero_share(x) == 0.0


def test_all_zero():
    x = np.zeros(4)
    assert gini(x) == 0.0 and theil(x) == 0.0 and atkinson(x) == 0.0
    assert jain(x) == 1.0 and zero_share(x) == 1.0


def test_empty():
    assert gini([]) == 0.0 and jain([]) == 0.0 and zero_share([]) == 0.0


@pytest.mark.parametrize("f", [gini, jain, theil, atkinson, zero_share])
def test_negative_values_rejected(f):
    with pytest.raises(ValueError, match="non-negative"):
        f([1.0, -0.1])


@pytest.mark.parametrize("f", [gini, jain, theil, atkinson, zero_share])
def test_results_are_python_floats(f):
    assert type(f(X)) is float


@pytest.mark.parametrize("v", [0.1, 1 / 3])
def test_equal_non_integer_values_stay_in_range(v):
    x = [v] * 7
    for f in (gini, theil, atkinson):
        assert 0.0 <= f(x) == pytest.approx(0.0, abs=1e-12)
    assert gini(x) <= 1.0 and atkinson(x) <= 1.0
    assert atkinson(x, 1.0) >= 0.0
    assert atkinson(x, 2.0) >= 0.0
    assert jain(x) == pytest.approx(1.0) and jain(x) <= 1.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("f", [gini, jain, theil, atkinson, zero_share])
def test_non_finite_values_rejected(f, bad):
    with pytest.raises(ValueError, match="finite"):
        f([1.0, bad])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_clamp_rejects_non_finite_results(bad):
    with pytest.raises(ValueError, match="finite"):
        _clamp(bad, high=1.0)


def test_overflow_is_an_error_not_a_score():
    # (sum x)^2 and sum x^2 both overflow to inf, and inf / inf is NaN
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(ValueError, match="finite"):
        jain([1e200, 1e200])
