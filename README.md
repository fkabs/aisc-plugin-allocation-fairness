# aisc-plugin-allocation-fairness

An evaluation plugin for the [AI Assessment Sandbox Configurator](https://github.com/lux-ai-factory/aisc)
(AISC). It answers one question: **when a limited pool of a divisible resource is shared among
several entities, how evenly does a given allocation rule treat them?**

The plugin takes a table of demands and supplies over time, shares each time slot's pool with up to
three allocation rules, and reports inequality indices of what each entity received in total.

It is domain-neutral, and the results do not depend on the unit of the amounts. The resource can
be, for example, budget shared among departments or compute shared among tenants. It was developed
for the energy pilot of the CERTAIN project (deliverable D5.2, Sections 3.4 and 5.4).

## What it computes

For every time slot, each entity `i` has a demand `d_i`, and the supply rows of that slot add up to
a pool `P`. If the pool covers the total demand, every rule gives each entity its full demand. If
the pool is short, the rules differ:

| Rule | Allocation `a_i` when the pool is short |
|---|---|
| Proportional (baseline) | `a_i = d_i · P / Σd`: everyone gets the same share of their own demand. |
| Equal water-filling | `a_i = min(d_i, λ)`, with the level `λ` chosen so that `Σa = P`: everyone gets the same amount, capped at their own demand. |
| Weighted Nash product | maximise `Σ w_i · ln(a_i)` subject to `0 ≤ a_i ≤ d_i` and `Σa ≤ P`, with weights `w_i = d_i^α / Σ d^α` over the entities with positive demand. |

The Nash weight `α` moves between the other two rules: `α = 0` equals equal water-filling and
`α = 1` equals the proportional split exactly. The Nash rule is solved exactly per time slot (a
weighted water-filling: `a_i = min(d_i, λ · w_i)`, with the level `λ` chosen so that `Σa = P`),
with no numerical solver. In all three rules an entity with zero demand in a slot gets nothing in
that slot.

The allocations are summed per entity over the evaluation window. On these totals `x_1 … x_n`
(mean `x̄`) the plugin reports, for each rule:

| Measure | Definition | Better |
|---|---|---|
| Gini coefficient | `Σ_i Σ_j |x_i − x_j| / (2 n² x̄)` | lower |
| Jain fairness index | `(Σx)² / (n · Σx²)` | higher |
| Theil index | mean of `(x_i / x̄) · ln(x_i / x̄)` over the entities with `x_i > 0` | lower |
| Atkinson index | `1 − (mean(x^(1−ε)))^(1/(1−ε)) / x̄` for `ε ≠ 1`; `1 − geometric mean / x̄` for `ε = 1` | lower |
| Zero-allocation share | share of entities that received nothing | lower |
| *index* change vs proportional | index under the rule minus index under the proportional baseline | as the index |

Three figures are reported once, as context for reading the indices. A time slot is a time stamp
with at least one demand row in the evaluation window.

| Measure | Definition |
|---|---|
| Demand coverage | `Σ allocation / Σ demand` over all slots and entities |
| Slots with short pool | share of the time slots in which the pool is positive but smaller than the total demand; only there do the rules differ |
| Entities | number of entities with at least one demand row in the window |

Demand coverage and Slots with short pool are fractions between 0 and 1 with unit `%`. The
dashboard's headline cards show them as percentages; its measures table shows the fraction next
to the unit `%`. An entity whose demand rows in the window are all 0 is counted in
Entities and has received nothing, so it raises the zero-allocation share.

No pass/fail threshold is applied. The measures are meant to compare a rule against the
proportional baseline.

### Properties to keep in mind

- **Theil divisor.** The Theil index is averaged over the entities with a positive total, not over
  all entities. The two coincide when nobody received zero; otherwise this variant is larger than
  the classical one by the factor `n / n_positive`.
- **Atkinson saturation.** For `ε ≥ 1` the Atkinson index is exactly 1 as soon as one entity
  received nothing, and then says nothing more. Read it together with the zero-allocation share, or
  keep `ε < 1` (the default is 0.5).
- **Demand coverage does not depend on the rule.** All three rules hand out the whole pool whenever
  it is short, so the rules change who receives the resource, not how much is distributed. The
  figure is therefore reported once.

### Assumptions and limits

- The resource is divisible, amounts are non-negative, and receiving more is better. For costs or
  error rates the indices read the other way round.
- Each time slot is allocated on its own; nothing is carried over between slots.
- Only aggregate figures are reported. The plugin does not output per-entity values.
- At least two entities with demand rows are required. Every entity with at least one demand row in
  the window is counted, even if all its demands are 0; it then counts as having received nothing.

## Input

One dataset, as **parquet, or CSV (comma-separated, UTF-8, decimal point)**, detected from the
content, in long format: one row per time slot, entity and row type.

| Column (default name) | Meaning |
|---|---|
| `time` | start of the time slot; ISO 8601 recommended (for example `2026-01-31T13:15:00Z`); values without an offset are read as UTC, so local times around a daylight-saving change should be converted first |
| `entity` | identifier of the entity (needed on demand rows) |
| `value` | non-negative amount |
| `type` | row type; rows equal to the *demand type* are demands, rows equal to the *supply type* are added up per slot into the pool, all other rows are ignored |

The demand type and the supply type must be two different labels. Duplicate demand rows for the
same slot and entity are added up. A slot with demand but no supply rows has an empty pool. Supply
rows in time slots without any demand row are ignored; when there are such rows, the run log
prints the number of distinct supply time stamps without a demand row. If no positive supply falls
into any slot with demand, the evaluation stops.

Empty or unreadable time cells in demand or supply rows stop the evaluation. For the rows inside
the window, empty, non-numeric, infinite or negative values in demand or supply rows, and empty
entity cells in demand rows, stop it as well. Each message names the column.

## Configuration

| Field | Default | Meaning |
|---|---|---|
| `time_column` | `time` | name of the time column |
| `entity_column` | `entity` | name of the entity column |
| `value_column` | `value` | name of the value column |
| `type_column` | `type` | name of the row-type column |
| `demand_type` | `demand` | row type that means demand |
| `supply_type` | `supply` | row type that means supply |
| `water_filling` | `true` | evaluate equal water-filling |
| `nash` | `true` | evaluate the weighted Nash product |
| `nash_alpha` | `0.5` | Nash demand weight `α`, between 0 and 1 |
| `atkinson_epsilon` | `0.5` | Atkinson inequality aversion `ε`, greater than 0 and at most 10 |
| `window_start` | empty | first time slot to include; empty means from the first row |
| `window_end` | empty | end of the window (exclusive); empty means to the last row |

The window bounds are read like the time column: ISO 8601 recommended (for example
`2026-01-31T13:15:00Z`), values without an offset are read as UTC.

The proportional baseline is always evaluated.

### Example: energy community

For the `energy_data` table of the CERTAIN D5.1 synthetic energy community dataset, the demand of
a consumption metering point is its measured consumption and the pool is the community's measured
generation:

| Field | Value |
|---|---|
| `time_column` | `period_begin` |
| `entity_column` | `metering_point_id` |
| `value_column` | `energy_value` |
| `type_column` | `measurement_type` |
| `demand_type` | `WMC` |
| `supply_type` | `WMG` |

With this mapping the proportional baseline equals the community coverage as it is settled today,
and the other two rules show what a different sharing key would do at the native 15-minute
resolution. Schedules that are fixed per hour or per day are not modelled by this plugin.

## Using the plugin in AISC

1. Put this repository in the folder that `PLUGIN_PATH` points to and start AISC.
2. Create a project and add the table under **Settings → AI System → Add component** (type
   *dataset*).
3. Enable the package **allocation-fairness** under **Plugins**, open **Allocation Fairness**, fill
   in the configuration and save it.
4. Start an evaluation, select the plugin and map its input *Demand and supply table* to the
   dataset.
5. Open the finished evaluation to see the measures, the table and the bar charts per rule.

## Using the plugin directly in Python

```python
from allocation_fairness import AllocationFairnessPlugin

plugin = AllocationFairnessPlugin()
with open("table.parquet", "rb") as fh:
    plugin.set_input_content("allocation-data", fh.read())

output = plugin.evaluate({"nash_alpha": 0.5})
for measure in plugin.export_metrics(output):
    print(measure.name, measure.dimensions, round(measure.score, 4))
```

## Development

```bash
uv sync            # create the environment
uv run pytest      # run the tests
uv run ruff check  # lint
```

Tests use tables built in code. Do not add data files to this repository.

## Plugin Metadata

| Field | Value |
|-------|-------|
| Name | Allocation Fairness |
| Description | Shares a pool among entities per time slot with up to three allocation rules (proportional, equal water-filling, weighted Nash product) and reports inequality indices (Gini, Jain, Theil, Atkinson, zero-allocation share) of the per-entity totals. |
| License | Apache-2.0 |
| Verification type | Technical test |
| Branch | main |
| Version | 0.1.0 |
| Project maturity | Prototype |
| Scientific reference | CERTAIN deliverable D5.2, Sections 3.4 and 5.4 |
| Verification targets | [Fairness] [Resource Allocation] |
| Sector | [Energy] [Cross-sector] |

## License

Apache License 2.0, see [LICENSE](LICENSE).
