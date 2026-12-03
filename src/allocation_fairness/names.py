"""Metric and rule names; no third-party imports, so the dashboard can read them without numpy."""

GINI_NAME = "Gini coefficient"
JAIN_NAME = "Jain fairness index"
THEIL_NAME = "Theil index"
ATKINSON_NAME = "Atkinson index"
ZERO_SHARE_NAME = "Zero-allocation share"

INDEX_NAMES = [GINI_NAME, JAIN_NAME, THEIL_NAME, ATKINSON_NAME, ZERO_SHARE_NAME]
CHANGE_NAMES = [f"{n} change vs proportional" for n in INDEX_NAMES]
CHANGE_NAME_OF = dict(zip(INDEX_NAMES, CHANGE_NAMES, strict=True))

COVERAGE_NAME = "Demand coverage"
SHORT_SLOTS_NAME = "Slots with short pool"
ENTITIES_NAME = "Entities"
METRIC_NAMES = INDEX_NAMES + CHANGE_NAMES + [COVERAGE_NAME, SHORT_SLOTS_NAME, ENTITIES_NAME]

PROPORTIONAL = "proportional"
WATER_FILLING = "water-filling"
NASH = "nash"
RULES = (PROPORTIONAL, WATER_FILLING, NASH)
