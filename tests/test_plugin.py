import io
import math
import re
import subprocess
import sys
import textwrap

import pandas as pd
import pytest
from aisc_plugin_interface import ChartType, MetricDirection
from pydantic import ValidationError

from allocation_fairness import AllocationFairnessPlugin
from allocation_fairness.evaluation import CHANGE_NAMES, INDEX_NAMES, METRIC_NAMES, RULES

CONTEXT_NAMES = ["Demand coverage", "Slots with short pool", "Entities"]


def to_parquet(df: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    df.to_parquet(buffer)
    return buffer.getvalue()


def make_plugin(df: pd.DataFrame) -> AllocationFairnessPlugin:
    plugin = AllocationFairnessPlugin()
    plugin.set_input_content("allocation-data", to_parquet(df))
    return plugin


def test_runs_end_to_end(long_table):
    plugin = make_plugin(long_table)
    output = plugin.evaluate({})
    measures = plugin.export_metrics(output)

    assert measures
    assert {m.name for m in measures} == set(METRIC_NAMES)
    assert all(m.dimensions["rule"] in RULES for m in measures if m.dimensions)
    assert all(math.isfinite(m.score) and type(m.score) is float for m in measures)
    assert len({m.time for m in measures}) == 1
    assert measures[0].time.utcoffset().total_seconds() == 0
    assert all(isinstance(m.direction, MetricDirection) for m in measures)
    assert all(m.description and len(m.description) < 255 for m in measures)
    # 5 indices x 3 rules, 5 changes x 2 rules, 3 single-valued context measures
    assert len(measures) == 5 * 3 + 5 * 2 + 3 == 28
    assert METRIC_NAMES[-3:] == CONTEXT_NAMES
    assert [len([m for m in measures if m.name == n]) for n in CONTEXT_NAMES] == [1] * 3
    by_name = {m.name: m for m in measures if m.name in CONTEXT_NAMES}
    assert all(by_name[n].dimensions is None for n in CONTEXT_NAMES)
    assert by_name["Demand coverage"].unit == "%"
    assert by_name["Demand coverage"].score == pytest.approx(0.5)
    assert by_name["Slots with short pool"].unit == "%"
    assert by_name["Slots with short pool"].score == pytest.approx(1 / 3)
    assert by_name["Entities"].unit is None
    assert by_name["Entities"].score == 3.0


def test_get_metrics_matches_metric_names():
    assert AllocationFairnessPlugin().get_metrics() == METRIC_NAMES


def test_renamed_columns_via_config(long_table):
    renamed = long_table.rename(
        columns={"time": "ts", "entity": "who", "value": "amount", "type": "kind"}
    ).replace({"demand": "need", "supply": "pool"})
    plugin = make_plugin(renamed)
    output = plugin.evaluate(
        {
            "time_column": "ts",
            "entity_column": "who",
            "value_column": "amount",
            "type_column": "kind",
            "demand_type": "need",
            "supply_type": "pool",
            "nash": False,
        }
    )
    measures = plugin.export_metrics(output)
    rules = {m.dimensions["rule"] for m in measures if m.dimensions}
    assert rules == {"proportional", "water-filling"}


def test_window_is_applied(long_table):
    plugin = make_plugin(long_table)
    output = plugin.evaluate({"window_start": "2026-01-01T00:15Z", "nash": False})
    scores = {m.name: m.score for m in plugin.export_metrics(output)}
    # slots 2 and 3 only: demand 4 + 4 = 8 and pool 10, 0 -> slot 2 fully served, none short
    assert scores["Demand coverage"] == pytest.approx(0.5)
    assert scores["Slots with short pool"] == 0.0
    assert scores["Entities"] == 2.0  # entity c has no demand row in the window


def test_invalid_config_rejected(long_table):
    plugin = make_plugin(long_table)
    with pytest.raises(ValidationError):
        plugin.evaluate({"nash_alpha": 2})


@pytest.mark.parametrize(
    "field, value",
    [
        ("atkinson_epsilon", 10.5),
        ("atkinson_epsilon", float("inf")),
        ("atkinson_epsilon", float("nan")),
        ("atkinson_epsilon", 0.0),
        ("nash_alpha", float("nan")),
        ("nash_alpha", float("inf")),
    ],
)
def test_config_rejects_out_of_range_and_non_finite(long_table, field, value):
    plugin = make_plugin(long_table)
    with pytest.raises(ValidationError):
        plugin.evaluate({field: value})


def test_atkinson_epsilon_up_to_ten_is_accepted(long_table):
    plugin = make_plugin(long_table)
    measures = plugin.export_metrics(plugin.evaluate({"atkinson_epsilon": 10, "nash": False}))
    assert all(math.isfinite(m.score) for m in measures)


def test_data_errors_propagate(long_table):
    plugin = make_plugin(long_table)
    with pytest.raises(ValueError, match="Missing column"):
        plugin.evaluate({"entity_column": "nope"})


def test_both_optional_rules_off(long_table):
    plugin = make_plugin(long_table)
    measures = plugin.export_metrics(plugin.evaluate({"water_filling": False, "nash": False}))
    assert {m.dimensions["rule"] for m in measures if m.dimensions} == {"proportional"}
    assert len(measures) == 5 + 3
    assert not [m for m in measures if m.name in CHANGE_NAMES]


def test_no_short_slot_gives_valid_output(long_table):
    ample = long_table.assign(
        value=long_table["value"].where(long_table["type"] != "supply", 100.0)
    )
    plugin = make_plugin(ample)
    measures = plugin.export_metrics(plugin.evaluate({}))
    scores = {m.name: m.score for m in measures if m.dimensions is None}
    assert scores["Slots with short pool"] == 0.0
    # slot 3 has no supply rows (empty pool), so 10 of the 14 demand units are met
    assert scores["Demand coverage"] == pytest.approx(10 / 14)
    assert all(math.isfinite(m.score) for m in measures)


def test_summary_line(long_table, capsys):
    make_plugin(long_table).evaluate({})
    line = capsys.readouterr().out.strip()
    assert re.fullmatch(
        r"Allocation Fairness: 3 time slots, 3 entities, 1 slots with a short pool, "
        r"rules: proportional, water-filling, nash, \d+\.\d s",
        line,
    ), line


def test_summary_line_reports_supply_without_demand(long_table, capsys):
    late = pd.Timestamp("2026-01-01T00:45Z")
    extra = pd.DataFrame({"time": [late], "entity": ["s1"], "value": [5.0], "type": ["supply"]})
    make_plugin(pd.concat([long_table, extra], ignore_index=True)).evaluate({"nash": False})
    line = capsys.readouterr().out.strip()
    assert re.fullmatch(
        r"Allocation Fairness: 3 time slots, 3 entities, 1 slots with a short pool, "
        r"1 supply time stamps without demand, rules: proportional, water-filling, \d+\.\d s",
        line,
    ), line


def test_config_form_has_human_title():
    assert AllocationFairnessPlugin().get_config_form_schema()["title"] == (
        "Allocation Fairness settings"
    )


@pytest.mark.parametrize(
    "config, with_changes",
    [
        ({}, True),
        ({"nash_alpha": 0.3}, True),  # partial config: missing keys take the defaults
        ({"water_filling": False}, True),
        ({"nash": False}, True),
        ({"water_filling": False, "nash": False}, False),
        ({"water_filling": False, "nash": False, "time_column": "t"}, False),
    ],
)
def test_visualizations_follow_the_config(config, with_changes):
    plugin = AllocationFairnessPlugin()
    visualizations = plugin.get_metric_visualizations(config)
    known = set(plugin.get_metrics())
    for v in visualizations:
        assert set(v.metrics) <= known
    table, indices, *rest = visualizations
    assert table.chart_type == ChartType.TABLE
    assert set(table.metrics) == set(METRIC_NAMES)
    assert indices.chart_type == ChartType.BARS
    assert indices.metrics == INDEX_NAMES
    assert indices.group_by_dimensions == ["rule"]
    if with_changes:
        (changes,) = rest
        assert changes.chart_type == ChartType.BARS
        assert changes.metrics == CHANGE_NAMES
        assert changes.group_by_dimensions == ["rule"]
    else:
        assert rest == []


def test_plugin_declaration():
    plugin = AllocationFairnessPlugin()
    assert plugin.display_name == "Allocation Fairness"
    assert plugin.display_icon == "balance"
    assert plugin.feature_flags.show_dimensions_visualisation is True
    assert [d.name for d in plugin.input_definitions] == ["allocation-data"]
    assert plugin.help_text
    assert "up to three sharing rules" in plugin.description


def test_module_imports_without_numpy_at_top_level():
    script = textwrap.dedent(
        """
        import sys
        for name in ("numpy", "pandas", "cvxpy", "pyarrow", "scipy"):
            sys.modules[name] = None  # any import of these now raises ImportError

        import allocation_fairness

        plugin = allocation_fairness.AllocationFairnessPlugin()
        assert plugin.get_config_form_schema()
        assert len(plugin.get_metrics()) == 13
        assert plugin.get_metric_visualizations({})
        assert plugin.feature_flags.show_dimensions_visualisation
        assert plugin.input_definitions
        assert plugin.description
        assert "allocation_fairness.evaluation" not in sys.modules
        assert "allocation_fairness.data" not in sys.modules
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_plugin_declares_its_target_on_newer_interfaces():
    # Interface >= 0.4 (not on PyPI) has aisc_plugin_interface.assesses; a stub stands in for it.
    script = textwrap.dedent(
        """
        import sys
        import types

        stub = types.ModuleType("aisc_plugin_interface.assesses")
        stub.inputs_access = lambda: "inputs"

        def assesses(card):
            def decorate(cls):
                cls.assessed_card = card
                return cls
            return decorate

        stub.assesses = assesses
        sys.modules["aisc_plugin_interface.assesses"] = stub

        from allocation_fairness import AllocationFairnessPlugin

        assert AllocationFairnessPlugin.assessed_card == "inputs"
        plugin = AllocationFairnessPlugin()
        assert [d.name for d in plugin.input_definitions] == ["allocation-data"]
        assert len(plugin.get_metrics()) == 13
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_no_per_entity_output(long_table, capsys):
    names = {"a": "Zanzibar", "b": "Quetzal", "c": "Marimba"}
    table = long_table.assign(entity=long_table["entity"].replace(names))
    plugin = make_plugin(table)
    plugin.export_metrics(plugin.evaluate({}))
    captured = capsys.readouterr()
    assert captured.out.strip()
    for name in names.values():
        assert name not in captured.out
        assert name not in captured.err
