import pandas as pd
import pytest


@pytest.fixture
def long_table() -> pd.DataFrame:
    """Long-format table: 3 slots (15 min apart), entities a/b/c, two supply sources.

    Demand matrix: [[1, 2, 3], [2, 2, 0], [4, 0, 0]]  (zero rows are omitted).
    Pool: [3, 10, 0]  (slot 3 has no supply rows).
    One row of type "other" that must be ignored.
    """
    slots = pd.date_range("2026-01-01T00:00Z", periods=3, freq="15min")
    rows = [
        # (slot index, entity, value, type)
        (0, "a", 1.0, "demand"),
        (0, "b", 2.0, "demand"),
        (0, "c", 3.0, "demand"),
        (1, "a", 2.0, "demand"),
        (1, "b", 2.0, "demand"),
        (2, "a", 4.0, "demand"),
        (0, "s1", 1.0, "supply"),
        (0, "s2", 2.0, "supply"),
        (1, "s1", 4.0, "supply"),
        (1, "s2", 6.0, "supply"),
        (0, "x", 999.0, "other"),
    ]
    return pd.DataFrame(
        {
            "time": [slots[i] for i, _, _, _ in rows],
            "entity": [e for _, e, _, _ in rows],
            "value": [v for _, _, v, _ in rows],
            "type": [t for _, _, _, t in rows],
        }
    )
