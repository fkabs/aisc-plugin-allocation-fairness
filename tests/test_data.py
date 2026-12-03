import numpy as np
import pandas as pd
import pytest

from allocation_fairness.data import AllocationProblem, ColumnMapping, build_problem
from allocation_fairness.provider import TableProvider


def test_matrix_and_pool(long_table):
    p = build_problem(long_table, ColumnMapping())
    assert isinstance(p, AllocationProblem)
    np.testing.assert_array_equal(p.demand, [[1, 2, 3], [2, 2, 0], [4, 0, 0]])
    np.testing.assert_array_equal(p.pool, [3, 10, 0])
    assert p.demand.dtype == np.float64 and p.pool.dtype == np.float64
    assert p.demand.shape == (3, 3) and p.pool.shape == (3,)


def test_other_rows_are_ignored(long_table):
    # the "other" row has a huge value and sits in slot 1; it must not leak into demand or pool
    p = build_problem(long_table, ColumnMapping())
    assert p.demand.max() == 4 and p.pool.max() == 10


def test_renamed_columns(long_table):
    renamed = long_table.rename(
        columns={"time": "t", "entity": "who", "value": "amount", "type": "kind"}
    )
    renamed["kind"] = renamed["kind"].replace({"demand": "need", "supply": "offer"})
    mapping = ColumnMapping(
        time="t", entity="who", value="amount", type="kind",
        demand_type="need", supply_type="offer",
    )  # fmt: skip
    p = build_problem(renamed, mapping)
    np.testing.assert_array_equal(p.demand, [[1, 2, 3], [2, 2, 0], [4, 0, 0]])
    np.testing.assert_array_equal(p.pool, [3, 10, 0])


def test_csv_strings_are_parsed(long_table):
    df = TableProvider(long_table.to_csv(index=False).encode()).get_data()
    assert not pd.api.types.is_datetime64_any_dtype(df["time"])  # timestamps arrive as text
    p = build_problem(df, ColumnMapping())
    np.testing.assert_array_equal(p.demand, [[1, 2, 3], [2, 2, 0], [4, 0, 0]])
    np.testing.assert_array_equal(p.pool, [3, 10, 0])


def test_type_values_are_compared_as_strings(long_table):
    table = long_table.copy()
    table["type"] = table["type"].replace({"demand": 1, "supply": 2, "other": 3})
    p = build_problem(table, ColumnMapping(demand_type="1", supply_type="2"))
    np.testing.assert_array_equal(p.pool, [3, 10, 0])


def test_duplicates_are_summed(long_table):
    first_demand_row = long_table.iloc[[0]]  # slot 0, entity a, value 1
    doubled = pd.concat([long_table, first_demand_row], ignore_index=True)
    p = build_problem(doubled, ColumnMapping())
    np.testing.assert_array_equal(p.demand, [[2, 2, 3], [2, 2, 0], [4, 0, 0]])


def test_window_is_start_inclusive_end_exclusive(long_table):
    p = build_problem(
        long_table,
        ColumnMapping(),
        window_start="2026-01-01T00:15Z",
        window_end="2026-01-01T00:30Z",
    )
    # entity c has no demand inside the window, so it is not part of the problem
    np.testing.assert_array_equal(p.demand, [[2, 2]])
    np.testing.assert_array_equal(p.pool, [10])


def test_window_with_only_start_or_only_end(long_table):
    p_start = build_problem(long_table, ColumnMapping(), window_start="2026-01-01T00:15Z")
    np.testing.assert_array_equal(p_start.demand, [[2, 2], [4, 0]])
    np.testing.assert_array_equal(p_start.pool, [10, 0])
    p_end = build_problem(long_table, ColumnMapping(), window_end="2026-01-01T00:30Z")
    np.testing.assert_array_equal(p_end.demand, [[1, 2, 3], [2, 2, 0]])
    np.testing.assert_array_equal(p_end.pool, [3, 10])


def test_missing_column_names_the_column(long_table):
    with pytest.raises(ValueError, match="entity") as exc:
        build_problem(long_table.drop(columns=["entity"]), ColumnMapping())
    # the columns that are present are listed too
    assert "time" in str(exc.value) and "value" in str(exc.value) and "type" in str(exc.value)


def test_missing_column_lists_at_most_ten_present_columns():
    wide = pd.DataFrame({f"col{i:02d}": [1.0] for i in range(25)})
    with pytest.raises(ValueError, match="Missing column") as exc:
        build_problem(wide, ColumnMapping())
    message = str(exc.value)
    assert "col09" in message and "col10" not in message
    assert "... and 15 more" in message


def test_categorical_entity_column_has_no_phantom_entities(long_table):
    # Under pandas < 3, pivot_table without observed=True adds a column for every category,
    # including the supply-only entities and the ignored row's entity.
    table = long_table.assign(entity=long_table["entity"].astype("category"))
    table["entity"] = table["entity"].cat.add_categories(["unused"])
    p = build_problem(table, ColumnMapping())
    np.testing.assert_array_equal(p.demand, [[1, 2, 3], [2, 2, 0], [4, 0, 0]])


def test_equal_type_labels_are_rejected(long_table):
    with pytest.raises(ValueError, match="same") as exc:
        build_problem(long_table, ColumnMapping(demand_type="demand", supply_type="demand"))
    assert "'demand'" in str(exc.value)


def test_supply_that_misses_every_demand_slot_is_rejected(long_table):
    table = long_table.copy()
    supply = table["type"] == "supply"
    table.loc[supply, "time"] = table.loc[supply, "time"] + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="time stamps") as exc:
        build_problem(table, ColumnMapping())
    assert "'demand'" in str(exc.value) and "'supply'" in str(exc.value)


def test_window_without_supply_is_rejected(long_table):
    # the window keeps only slot 3, which has demand of two entities but no supply rows
    extra = long_table.iloc[[5]].assign(entity="b", value=1.0)
    table = pd.concat([long_table, extra], ignore_index=True)
    with pytest.raises(ValueError, match="time stamps"):
        build_problem(table, ColumnMapping(), window_start="2026-01-01T00:30Z")


def test_unmatched_supply_slots_are_counted(long_table):
    assert build_problem(long_table, ColumnMapping()).unmatched_supply_slots == 0
    late = pd.Timestamp("2026-01-01T00:45Z")
    later = pd.Timestamp("2026-01-01T01:00Z")
    extra = pd.DataFrame(
        {
            "time": [late, late, later],
            "entity": ["s1", "s2", "s1"],
            "value": [5.0, 5.0, 5.0],
            "type": ["supply"] * 3,
        }
    )
    table = pd.concat([long_table, extra], ignore_index=True)
    p = build_problem(table, ColumnMapping())
    np.testing.assert_array_equal(p.pool, [3, 10, 0])
    assert p.unmatched_supply_slots == 2  # two distinct time stamps, three rows
    # supply time stamps outside the window are not counted
    windowed = build_problem(table, ColumnMapping(), window_end="2026-01-01T01:00Z")
    assert windowed.unmatched_supply_slots == 1


def test_no_demand_rows(long_table):
    table = long_table[long_table["type"] != "demand"]
    with pytest.raises(ValueError, match="demand"):
        build_problem(table, ColumnMapping())


def test_no_supply_rows(long_table):
    table = long_table[long_table["type"] != "supply"]
    with pytest.raises(ValueError, match="supply"):
        build_problem(table, ColumnMapping())


def test_non_numeric_value(long_table):
    table = long_table.copy()
    table["value"] = table["value"].astype(object)
    table.loc[0, "value"] = "n/a"
    with pytest.raises(ValueError) as exc:
        build_problem(table, ColumnMapping())
    assert "value" in str(exc.value) and "1" in str(exc.value)


def test_non_numeric_value_in_ignored_row_is_fine(long_table):
    table = long_table.copy()
    table["value"] = table["value"].astype(object)
    table.loc[table["type"] == "other", "value"] = "n/a"
    p = build_problem(table, ColumnMapping())
    np.testing.assert_array_equal(p.pool, [3, 10, 0])


def test_negative_value(long_table):
    table = long_table.copy()
    table.loc[1, "value"] = -2.0
    with pytest.raises(ValueError, match="negative"):
        build_problem(table, ColumnMapping())


def test_empty_window(long_table):
    with pytest.raises(ValueError, match="window"):
        build_problem(long_table, ColumnMapping(), window_start="2030-01-01T00:00Z")


def test_bad_window_string(long_table):
    with pytest.raises(ValueError, match="not-a-date"):
        build_problem(long_table, ColumnMapping(), window_start="not-a-date")
    with pytest.raises(ValueError, match="also-bad"):
        build_problem(long_table, ColumnMapping(), window_end="also-bad")


@pytest.mark.filterwarnings("ignore:Could not infer format")
def test_unparseable_time_column(long_table):
    table = long_table.copy()
    table["time"] = table["time"].astype(str)
    table.loc[0, "time"] = "yesterday-ish"
    with pytest.raises(ValueError, match="time"):
        build_problem(table, ColumnMapping())


def test_single_entity_rejected(long_table):
    table = long_table[(long_table["type"] != "demand") | (long_table["entity"] == "a")]
    with pytest.raises(ValueError, match="2"):
        build_problem(table, ColumnMapping())


def test_missing_entity_cell_is_rejected(long_table):
    table = long_table.copy()
    table["entity"] = table["entity"].astype(object)
    table.loc[0, "entity"] = None
    with pytest.raises(ValueError, match=r"'entity'.*1 demand row") as exc:
        build_problem(table, ColumnMapping())
    assert "empty" in str(exc.value)


def test_missing_entity_cell_in_other_or_supply_row_is_fine(long_table):
    table = long_table.copy()
    table["entity"] = table["entity"].astype(object)
    table.loc[table["type"] != "demand", "entity"] = None
    p = build_problem(table, ColumnMapping())
    np.testing.assert_array_equal(p.demand, [[1, 2, 3], [2, 2, 0], [4, 0, 0]])
    np.testing.assert_array_equal(p.pool, [3, 10, 0])


@pytest.mark.parametrize("bad_row", [0, 6], ids=["demand-row", "supply-row"])
def test_missing_time_cell_is_rejected(long_table, bad_row):
    table = long_table.copy()
    table["time"] = table["time"].astype(object)
    table.loc[bad_row, "time"] = None
    with pytest.raises(ValueError, match=r"'time'.*1 row") as exc:
        build_problem(table, ColumnMapping())
    assert "empty" in str(exc.value)


def test_blank_time_in_csv_is_rejected(long_table):
    csv = long_table.to_csv(index=False).replace("2026-01-01 00:15:00+00:00,a,2.0", ",a,2.0")
    df = TableProvider(csv.encode()).get_data()
    with pytest.raises(ValueError, match=r"'time'.*1 row"):
        build_problem(df, ColumnMapping())


def test_missing_time_in_ignored_row_is_fine(long_table):
    table = long_table.copy()
    table["time"] = table["time"].astype(object)
    table.loc[table["type"] == "other", "time"] = None
    p = build_problem(table, ColumnMapping())
    np.testing.assert_array_equal(p.pool, [3, 10, 0])


def test_non_unique_index_is_handled(long_table):
    table = long_table.copy()
    table.index = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1]
    p = build_problem(table, ColumnMapping())
    np.testing.assert_array_equal(p.demand, [[1, 2, 3], [2, 2, 0], [4, 0, 0]])
    np.testing.assert_array_equal(p.pool, [3, 10, 0])


def test_non_unique_index_with_window(long_table):
    table = pd.concat([long_table, long_table.iloc[[0]]])  # appended row repeats label 0
    p = build_problem(
        table, ColumnMapping(), window_start="2026-01-01T00:00Z", window_end="2026-01-01T00:15Z"
    )
    np.testing.assert_array_equal(p.demand, [[2, 2, 3]])
    np.testing.assert_array_equal(p.pool, [3])


@pytest.mark.parametrize("bad", [np.inf, -np.inf], ids=["plus-inf", "minus-inf"])
def test_infinite_value_is_rejected(long_table, bad):
    table = long_table.copy()
    table.loc[0, "value"] = bad
    with pytest.raises(ValueError, match=r"'value'.*1 row"):
        build_problem(table, ColumnMapping())


@pytest.mark.parametrize("dtype", ["Float64", "Int64"])
def test_missing_value_in_nullable_column_is_rejected(long_table, dtype):
    table = long_table.copy()
    table = table[table["type"] != "other"].reset_index(drop=True)
    table["value"] = table["value"].astype(dtype)
    table.loc[0, "value"] = pd.NA
    with pytest.raises(ValueError, match=r"'value'.*1 row"):
        build_problem(table, ColumnMapping())


@pytest.mark.parametrize("dtype", ["Float64", "Int64"])
def test_nullable_columns_give_plain_float64_arrays(long_table, dtype):
    table = long_table[long_table["type"] != "other"].reset_index(drop=True)
    table["value"] = table["value"].astype(dtype)
    p = build_problem(table, ColumnMapping())
    assert type(p.demand) is np.ndarray and type(p.pool) is np.ndarray
    assert p.demand.dtype == np.float64 and p.pool.dtype == np.float64
    np.testing.assert_array_equal(p.demand, [[1, 2, 3], [2, 2, 0], [4, 0, 0]])
    np.testing.assert_array_equal(p.pool, [3, 10, 0])
