"""Run the allocation rules on a problem and score each result with the inequality indices."""

from functools import partial

from . import allocation
from .data import AllocationProblem
from .metrics import atkinson, gini, jain, theil, zero_share
from .names import (
    ATKINSON_NAME,
    CHANGE_NAME_OF,
    CHANGE_NAMES,
    COVERAGE_NAME,
    ENTITIES_NAME,
    GINI_NAME,
    INDEX_NAMES,
    JAIN_NAME,
    METRIC_NAMES,
    NASH,
    PROPORTIONAL,
    RULES,
    SHORT_SLOTS_NAME,
    THEIL_NAME,
    WATER_FILLING,
    ZERO_SHARE_NAME,
)

__all__ = [
    "CHANGE_NAMES",
    "COVERAGE_NAME",
    "ENTITIES_NAME",
    "INDEX_NAMES",
    "METRIC_NAMES",
    "RULES",
    "SHORT_SLOTS_NAME",
    "evaluate_rules",
]

_SUMMARIES = {
    GINI_NAME: "0 means all entities get the same total, 1 means one entity gets everything",
    JAIN_NAME: "1 means all entities get the same total, lower values mean a less even split",
    THEIL_NAME: "0 means all entities get the same total, higher values mean more inequality",
    ATKINSON_NAME: "0 means all entities get the same total, 1 means maximal inequality",
    ZERO_SHARE_NAME: "share of entities that receive nothing over the whole period",
}


def _direction(index_name: str) -> str:
    return "higher" if index_name == JAIN_NAME else "lower"


def evaluate_rules(
    problem: AllocationProblem,
    *,
    water_filling: bool,
    nash: bool,
    nash_alpha: float,
    atkinson_epsilon: float,
) -> dict[str, list[dict]]:
    """Score each enabled rule; proportional always runs.

    Returns ``{metric name: [entry, ...]}`` for every name in ``METRIC_NAMES``. Each entry has
    ``"score"``, ``"direction"``, ``"description"`` and ``"dimensions"``: ``{"rule": ...}`` for
    the indices and their changes (one entry per rule), ``None`` for the three context measures
    (one entry each). The two fractions among the context measures also carry ``"unit": "%"``.
    """
    allocations = {PROPORTIONAL: allocation.proportional(problem.demand, problem.pool)}
    if water_filling:
        allocations[WATER_FILLING] = allocation.water_filling(problem.demand, problem.pool)
    if nash:
        allocations[NASH] = allocation.nash(problem.demand, problem.pool, alpha=nash_alpha)

    index_functions = {
        GINI_NAME: gini,
        JAIN_NAME: jain,
        THEIL_NAME: theil,
        ATKINSON_NAME: partial(atkinson, epsilon=atkinson_epsilon),
        ZERO_SHARE_NAME: zero_share,
    }
    labels = {name: name for name in INDEX_NAMES}
    labels[ATKINSON_NAME] = f"{ATKINSON_NAME} (epsilon = {atkinson_epsilon:g})"

    result: dict[str, list[dict]] = {name: [] for name in METRIC_NAMES}
    totals = {rule: alloc.sum(axis=0) for rule, alloc in allocations.items()}
    for name, function in index_functions.items():
        scores = {rule: float(function(total)) for rule, total in totals.items()}
        direction = _direction(name)
        better = "positive" if direction == "higher" else "negative"
        for rule, score in scores.items():
            result[name].append(
                {
                    "score": score,
                    "dimensions": {"rule": rule},
                    "direction": direction,
                    "description": f"{labels[name]} of the per-entity totals: {_SUMMARIES[name]}.",
                }
            )
            if rule != PROPORTIONAL:
                result[CHANGE_NAME_OF[name]].append(
                    {
                        "score": score - scores[PROPORTIONAL],
                        "dimensions": {"rule": rule},
                        "direction": direction,
                        "description": (
                            f"{labels[name]} of this rule minus that of the proportional rule; "
                            f"{better} means fairer."
                        ),
                    }
                )

    # Every rule hands out min(pool, total demand) per slot, so coverage is the same for all.
    total_demand = float(problem.demand.sum())
    coverage = float(allocations[PROPORTIONAL].sum()) / total_demand if total_demand > 0 else 0.0
    short_share = float(allocation.short_slots(problem.demand, problem.pool).mean())
    for name, score, unit, text in (
        (
            COVERAGE_NAME,
            coverage,
            "%",
            (
                "Share of the total demand that is met, over all slots and entities; a fraction "
                "between 0 and 1 (the headline card shows it as a percentage)."
            ),
        ),
        (
            SHORT_SLOTS_NAME,
            short_share,
            "%",
            (
                "Share of time slots with a positive pool that is smaller than the total demand; "
                "only there do the rules differ."
            ),
        ),
        (
            ENTITIES_NAME,
            float(problem.demand.shape[1]),
            None,
            "Entities with at least one demand row in the window.",
        ),
    ):
        entry = {"score": score, "dimensions": None, "direction": "neutral", "description": text}
        if unit is not None:
            entry["unit"] = unit
        result[name].append(entry)
    return result
