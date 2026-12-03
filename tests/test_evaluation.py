import math

import numpy as np
import pandas as pd
import pytest

from allocation_fairness import allocation
from allocation_fairness.data import AllocationProblem, ColumnMapping, build_problem
from allocation_fairness.evaluation import (
    CHANGE_NAMES,
    COVERAGE_NAME,
    ENTITIES_NAME,
    INDEX_NAMES,
    METRIC_NAMES,
    RULES,
    SHORT_SLOTS_NAME,
    ZERO_SHARE_NAME,
    evaluate_rules,
)

SKEWED = AllocationProblem(demand=np.array([[1.0, 1.0, 8.0]] * 4), pool=np.array([3.0] * 4))


def run(problem=SKEWED, **overrides):
    options = {
        "water_filling": True,
        "nash": True,
        "nash_alpha": 0.5,
        "atkinson_epsilon": 0.5,
    } | overrides
    return evaluate_rules(problem, **options)


def rules_of(entries):
    return [e["dimensions"]["rule"] for e in entries]


def test_metric_names_and_rules():
    result = run()
    assert set(result) == set(METRIC_NAMES)
    for name in INDEX_NAMES:
        assert rules_of(result[name]) == list(RULES)
    for name in CHANGE_NAMES:
        assert rules_of(result[name]) == ["water-filling", "nash"]


def test_metric_names_order():
    assert METRIC_NAMES == [
        *INDEX_NAMES,
        *CHANGE_NAMES,
        COVERAGE_NAME,
        SHORT_SLOTS_NAME,
        ENTITIES_NAME,
    ]
    assert len(METRIC_NAMES) == 13
    assert "Time slots" not in METRIC_NAMES


def test_headline_measures_are_single_valued_without_dimensions():
    result = run()
    for name in (COVERAGE_NAME, SHORT_SLOTS_NAME, ENTITIES_NAME):
        assert len(result[name]) == 1
        assert result[name][0]["dimensions"] is None
        assert result[name][0]["direction"] == "neutral"
    assert result[COVERAGE_NAME][0]["unit"] == "%"
    assert result[SHORT_SLOTS_NAME][0]["unit"] == "%"
    assert result[ENTITIES_NAME][0].get("unit") is None


def test_context_measures():
    result = run()
    assert result[ENTITIES_NAME][0]["score"] == 3.0
    assert result[SHORT_SLOTS_NAME][0]["score"] == 1.0  # 4 of 4 slots are short
    # slot 2 has an ample pool and slot 3 an empty one: neither counts as short
    ample = AllocationProblem(
        demand=np.array([[1.0, 1.0], [1.0, 1.0], [5.0, 5.0]]), pool=np.array([1.0, 5.0, 0.0])
    )
    assert run(ample)[SHORT_SLOTS_NAME][0]["score"] == pytest.approx(1 / 3)


def test_context_measure_descriptions():
    result = run()
    assert result[SHORT_SLOTS_NAME][0]["description"] == (
        "Share of time slots with a positive pool that is smaller than the total demand; "
        "only there do the rules differ."
    )
    assert result[ENTITIES_NAME][0]["description"] == (
        "Entities with at least one demand row in the window."
    )
    coverage = result[COVERAGE_NAME][0]["description"]
    assert "fraction" in coverage and "percentage" in coverage


def test_entity_with_only_zero_demand_counts_and_receives_nothing(long_table):
    # Every entity with a demand row in the window is counted, even if all its demands are 0.
    zero_rows = long_table.iloc[[0, 3]].assign(entity="z", value=0.0)
    for table, entities, zero_share in (
        (long_table, 3, 0.0),
        (pd.concat([long_table, zero_rows]), 4, 0.25),
    ):
        result = run(build_problem(table, ColumnMapping()))
        assert result[ENTITIES_NAME][0]["score"] == entities
        assert [e["score"] for e in result[ZERO_SHARE_NAME]] == [zero_share] * 3


def test_evaluate_rules_has_no_progress_callback():
    with pytest.raises(TypeError):
        run(on_progress=lambda done, total: None)


def test_directions():
    result = run()
    assert result["Jain fairness index"][0]["direction"] == "higher"
    assert result["Jain fairness index change vs proportional"][0]["direction"] == "higher"
    for name in ("Gini coefficient", "Theil index", "Atkinson index", "Zero-allocation share"):
        assert result[name][0]["direction"] == "lower"
        assert result[f"{name} change vs proportional"][0]["direction"] == "lower"


def test_disabled_rules_are_absent():
    result = run(water_filling=False, nash=False)
    assert set(result) == set(METRIC_NAMES)
    for name in INDEX_NAMES:
        assert rules_of(result[name]) == ["proportional"]
    for name in CHANGE_NAMES:
        assert result[name] == []


def test_only_one_optional_rule_enabled():
    result = run(nash=False)
    assert rules_of(result["Gini coefficient"]) == ["proportional", "water-filling"]
    assert rules_of(result["Gini coefficient change vs proportional"]) == ["water-filling"]


def test_water_filling_is_fairer_on_skewed_demand():
    result = run()
    gini = {e["dimensions"]["rule"]: e["score"] for e in result["Gini coefficient"]}
    assert gini["water-filling"] == pytest.approx(0.0, abs=1e-9)
    assert gini["proportional"] == pytest.approx(0.4666666667)
    change = result["Gini coefficient change vs proportional"][0]
    assert change["dimensions"] == {"rule": "water-filling"}
    assert change["score"] == pytest.approx(-0.4666666667)
    assert result[COVERAGE_NAME][0]["score"] == pytest.approx(0.3)


def test_change_is_difference_to_proportional_for_every_index():
    result = run()
    for name in INDEX_NAMES:
        scores = {e["dimensions"]["rule"]: e["score"] for e in result[name]}
        for entry in result[f"{name} change vs proportional"]:
            rule = entry["dimensions"]["rule"]
            assert entry["score"] == pytest.approx(scores[rule] - scores["proportional"])


def test_zero_demand_gives_zero_coverage():
    problem = AllocationProblem(demand=np.zeros((2, 3)), pool=np.array([1.0, 2.0]))
    result = run(problem)
    assert [e["score"] for e in result[COVERAGE_NAME]] == [0.0]


def test_coverage_is_not_clipped(monkeypatch):
    # An allocation above demand must show up as a value above 1, not be hidden.
    monkeypatch.setattr(allocation, "proportional", lambda demand, pool: 2.0 * demand)
    result = run(water_filling=False, nash=False)
    assert result[COVERAGE_NAME][0]["score"] == pytest.approx(2.0)


def test_atkinson_description_mentions_epsilon_used():
    result = run(atkinson_epsilon=0.75)
    assert "0.75" in result["Atkinson index"][0]["description"]
    assert "0.75" in result["Atkinson index change vs proportional"][0]["description"]


def test_descriptions_are_short_sentences():
    for entries in run().values():
        for entry in entries:
            assert 0 < len(entry["description"]) < 255


def test_scores_are_finite_python_floats():
    for entries in run().values():
        for entry in entries:
            assert type(entry["score"]) is float
            assert math.isfinite(entry["score"])
