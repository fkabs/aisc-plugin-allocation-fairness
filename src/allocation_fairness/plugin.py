"""Plugin wiring. Only dependency-free imports at module level: the dashboard backend loads this
module without numpy or pandas, so everything numeric is imported inside ``evaluate``."""

import time
from datetime import UTC, datetime

from aisc_plugin_interface import (
    BaseEvaluationPlugin,
    ChartType,
    InputType,
    Measure,
    MetricDirection,
    MetricVisualization,
    PluginFeatureFlags,
    evaluation_input,
    metric,
)
from pydantic import BaseModel, ConfigDict, Field

from .names import CHANGE_NAMES, GINI_NAME, INDEX_NAMES, METRIC_NAMES, SHORT_SLOTS_NAME
from .provider import TableProvider

try:  # interface >= 0.4 (pilot branch): declare that this plugin only reads its inputs
    from aisc_plugin_interface.assesses import assesses, inputs_access

    _declare_target = assesses(card=inputs_access())
except ImportError:  # interface 0.3.x has no such declaration

    def _declare_target(cls):
        return cls


class ConfigForm(BaseModel):
    model_config = ConfigDict(title="Allocation Fairness settings")

    time_column: str = Field(default="time", title="Time column")
    entity_column: str = Field(default="entity", title="Entity column")
    value_column: str = Field(default="value", title="Value column")
    type_column: str = Field(default="type", title="Row-type column")
    demand_type: str = Field(default="demand", title="Row type that means demand")
    supply_type: str = Field(default="supply", title="Row type that means supply")
    water_filling: bool = Field(default=True, title="Evaluate equal water-filling")
    nash: bool = Field(default=True, title="Evaluate weighted Nash product")
    nash_alpha: float = Field(
        default=0.5, ge=0, le=1, allow_inf_nan=False, title="Nash demand weight (alpha)"
    )
    atkinson_epsilon: float = Field(
        default=0.5,
        gt=0,
        le=10,
        allow_inf_nan=False,
        title="Atkinson inequality aversion (epsilon)",
    )
    window_start: str = Field(default="", title="Window start (UTC, empty = from first row)")
    window_end: str = Field(default="", title="Window end (UTC, exclusive, empty = to last row)")


_DESCRIPTION = """
Shares a limited pool of a divisible resource among several entities, one time slot at a time,
and reports how evenly up to three sharing rules spread it over the whole period.

**Input.** One table (parquet or CSV) in long format with four columns: a timestamp, an entity,
a value and a row type. Rows of the demand type say how much an entity asks for in a time slot.
Rows of the supply type add to the pool available in that slot (their entity column is not used).
Slots without supply rows have an empty pool. The column names and the two type labels can be
changed in the configuration, and the analysed period can be limited with a start and end time.

**Rules.** In a slot where the pool covers all demand, everyone gets what they ask for. Otherwise:

- *Proportional*: every entity gets the same fraction of its demand.
- *Equal water-filling*: every entity gets the same amount, capped at its demand; what small
  entities do not need goes to the others.
- *Weighted Nash product*: a compromise between the two, controlled by the demand weight alpha
  (0 gives water-filling, 1 the proportional split).

**Indices.** For each rule the allocations are summed per entity over all slots, and these totals
are scored with the Gini coefficient, Jain fairness index, Theil index, Atkinson index and the share
of entities that received nothing. For water-filling and Nash the change against the proportional
rule is reported as well. Three context measures are reported once: the share of the total demand
that was met, the share of time slots with a short pool, and the number of entities.
"""

_EXPORTER_PREFIX = "export_metric_"


def _make_exporter(metric_name: str):
    def exporter(self, output: dict) -> list[Measure]:
        return [
            Measure(
                name=metric_name,
                score=entry["score"],
                time=output["time"],
                unit=entry.get("unit"),
                dimensions=entry["dimensions"],
                direction=MetricDirection(entry["direction"]),
                description=entry["description"],
            )
            for entry in output["results"][metric_name]
        ]

    return exporter


def add_metrics(cls):
    """Attach one ``@metric`` exporter per name in ``METRIC_NAMES``."""
    for i, name in enumerate(METRIC_NAMES):
        setattr(cls, f"{_EXPORTER_PREFIX}{i:02d}", metric(name)(_make_exporter(name)))
    return cls


@_declare_target
@add_metrics
@evaluation_input(
    name="allocation-data",
    label="Demand and supply table",
    input_provider_class=TableProvider,
    input_type=InputType.DATASET,
)
class AllocationFairnessPlugin(BaseEvaluationPlugin[ConfigForm]):
    plugin_name = "Allocation Fairness"
    description = _DESCRIPTION
    ui_icon = "balance"

    @property
    def feature_flags(self) -> PluginFeatureFlags:
        return PluginFeatureFlags(show_dimensions_visualisation=True)

    def evaluate(self, config_data: dict) -> dict:
        from .data import ColumnMapping, build_problem
        from .evaluation import evaluate_rules

        config = self.validate_config_form_data(config_data)
        df = self.get_input_data("allocation-data")
        if df is None:
            raise ValueError("No demand and supply table was provided.")

        started = time.perf_counter()
        problem = build_problem(
            df,
            ColumnMapping(
                time=config.time_column,
                entity=config.entity_column,
                value=config.value_column,
                type=config.type_column,
                demand_type=config.demand_type,
                supply_type=config.supply_type,
            ),
            window_start=config.window_start,
            window_end=config.window_end,
        )
        results = evaluate_rules(
            problem,
            water_filling=config.water_filling,
            nash=config.nash,
            nash_alpha=config.nash_alpha,
            atkinson_epsilon=config.atkinson_epsilon,
        )
        slots, entities = problem.demand.shape
        short = round(results[SHORT_SLOTS_NAME][0]["score"] * slots)
        facts = [f"{slots} time slots", f"{entities} entities", f"{short} slots with a short pool"]
        if problem.unmatched_supply_slots:
            facts.append(f"{problem.unmatched_supply_slots} supply time stamps without demand")
        rules = [e["dimensions"]["rule"] for e in results[GINI_NAME]]
        print(
            f"Allocation Fairness: {', '.join(facts)}, rules: {', '.join(rules)}, "
            f"{time.perf_counter() - started:.1f} s"
        )
        return {"results": results, "time": datetime.now(UTC)}

    def get_metric_visualizations(self, config_data: dict) -> list[MetricVisualization]:
        # Called with the saved config, which may be partial: missing keys take the defaults.
        config = config_data or {}
        fields = ConfigForm.model_fields
        optional_rules = any(
            config.get(key, fields[key].default) for key in ("water_filling", "nash")
        )
        visualizations = [
            MetricVisualization(
                chart_type=ChartType.TABLE, metrics=self.get_metrics(), title="All measures"
            ),
            MetricVisualization(
                chart_type=ChartType.BARS,
                metrics=INDEX_NAMES,
                title="Inequality indices by rule",
                group_by_dimensions=["rule"],
            ),
        ]
        if optional_rules:
            visualizations.append(
                MetricVisualization(
                    chart_type=ChartType.BARS,
                    metrics=CHANGE_NAMES,
                    title="Change against the proportional rule",
                    group_by_dimensions=["rule"],
                )
            )
        return visualizations
