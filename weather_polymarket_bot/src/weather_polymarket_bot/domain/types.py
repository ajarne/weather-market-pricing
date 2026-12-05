"""Reusable type aliases."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, TypeAlias

JSONDict: TypeAlias = dict[str, Any]
JSONList: TypeAlias = list[Any]
FeatureDict: TypeAlias = dict[str, float]
ProbabilityDict: TypeAlias = dict[str, float]
NullableProbabilityDict: TypeAlias = dict[str, float | None]
MarketDate: TypeAlias = date
Timestamp: TypeAlias = datetime
