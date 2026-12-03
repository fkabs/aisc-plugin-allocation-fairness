from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ColumnMapping:
    time: str = "time"
    entity: str = "entity"
    value: str = "value"
    type: str = "type"
    demand_type: str = "demand"
    supply_type: str = "supply"


_LISTED_COLUMNS = 10  # a missing-column error lists at most this many present columns


@dataclass(frozen=True)
class AllocationProblem:
    demand: np.ndarray  # shape (T, N), float64, >= 0; rows = time slots ascending, cols = entities
    pool: np.ndarray  # shape (T,), float64, >= 0
    unmatched_supply_slots: int = 0  # distinct supply time stamps in the window without demand


def _parse_window_bound(text: str, what: str) -> pd.Timestamp:
    try:
        return pd.to_datetime(text, utc=True)
    except (ValueError, TypeError) as err:
        raise ValueError(
            f"Could not read the window {what} '{text}' as a date and time "
            f"(example: 2026-01-01T00:00Z)."
        ) from err


def build_problem(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    window_start: str = "",
    window_end: str = "",
) -> AllocationProblem:
    """Turn a long-format table into a demand matrix (slots x entities) and a pool vector."""
    if mapping.demand_type == mapping.supply_type:
        raise ValueError(
            f"The demand type and the supply type are the same ('{mapping.demand_type}'); "
            f"they must be two different labels."
        )
    required = [mapping.time, mapping.entity, mapping.value, mapping.type]
    missing = [c for c in required if c not in df.columns]
    if missing:
        present = [str(c) for c in df.columns]
        listed = ", ".join(present[:_LISTED_COLUMNS])
        if len(present) > _LISTED_COLUMNS:
            listed += f" ... and {len(present) - _LISTED_COLUMNS} more"
        raise ValueError(
            f"Missing column(s): {', '.join(missing)}. Columns in the table: {listed}."
        )

    kinds = df[mapping.type].astype(str)
    is_demand = (kinds == mapping.demand_type).to_numpy()
    is_supply = (kinds == mapping.supply_type).to_numpy()
    if not is_demand.any():
        raise ValueError(
            f"No rows of type '{mapping.demand_type}' (demand) in column '{mapping.type}'."
        )
    if not is_supply.any():
        raise ValueError(
            f"No rows of type '{mapping.supply_type}' (supply) in column '{mapping.type}'."
        )

    # Positional masks and a fresh index, so a non-unique index of `df` cannot cause trouble.
    used = is_demand | is_supply
    rows = df[used].reset_index(drop=True)
    is_demand = is_demand[used]

    time = pd.to_datetime(rows[mapping.time], utc=True, errors="coerce")
    n_bad_time = int(time.isna().sum())
    if n_bad_time:
        raise ValueError(
            f"Column '{mapping.time}' contains {n_bad_time} row(s) that are empty or "
            f"not a readable date and time."
        )
    keep = np.ones(len(rows), dtype=bool)
    if window_start:
        keep &= (time >= _parse_window_bound(window_start, "start")).to_numpy()
    if window_end:
        keep &= (time < _parse_window_bound(window_end, "end")).to_numpy()
    rows = rows[keep]
    time = time[keep]
    is_demand = is_demand[keep]

    # float64 turns nullable <NA> into NaN, so the finiteness check below sees it
    value = pd.to_numeric(rows[mapping.value], errors="coerce").astype("float64")
    n_bad = int((~np.isfinite(value)).sum())
    if n_bad:
        raise ValueError(
            f"Column '{mapping.value}' contains {n_bad} row(s) that are not usable numbers "
            f"(empty, text or infinite)."
        )
    n_negative = int((value < 0).sum())
    if n_negative:
        raise ValueError(f"Column '{mapping.value}' contains {n_negative} negative value(s).")

    if not is_demand.any():
        raise ValueError("No demand rows left in the selected time window.")

    entity = rows[mapping.entity][is_demand]
    n_no_entity = int(entity.isna().sum())
    if n_no_entity:
        raise ValueError(
            f"Column '{mapping.entity}' contains {n_no_entity} demand row(s) where it is empty."
        )

    demand = pd.DataFrame(
        {"time": time[is_demand], "entity": entity, "value": value[is_demand]}
    ).pivot_table(
        index="time",
        columns="entity",
        values="value",
        aggfunc="sum",
        fill_value=0.0,
        observed=True,  # a categorical entity column must not add its unused categories
    )
    if demand.shape[1] < 2:
        raise ValueError(
            f"At least 2 entities with demand rows are needed, found {demand.shape[1]}."
        )

    supply = value[~is_demand].groupby(time[~is_demand]).sum()
    pool = supply.reindex(demand.index, fill_value=0.0)
    if not (pool > 0).any():
        raise ValueError(
            f"The pool is zero in every time slot with demand: no supply row (type "
            f"'{mapping.supply_type}') with a positive value falls into a time slot that has "
            f"demand rows (type '{mapping.demand_type}'). Check that demand and supply rows use "
            f"the same time stamps."
        )

    return AllocationProblem(
        demand=demand.to_numpy(dtype=np.float64),
        pool=pool.to_numpy(dtype=np.float64),
        unmatched_supply_slots=int((~supply.index.isin(demand.index)).sum()),
    )
