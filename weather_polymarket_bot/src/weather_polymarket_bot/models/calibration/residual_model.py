"""Conditional residual uncertainty estimation for station-day max temperatures."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ResidualUncertaintyModel:
    """Estimate residual spread with hierarchical fallback across sparse regimes."""

    min_std: float = 0.75
    min_station_history: int = 6
    min_station_lead_history: int = 4
    min_station_month_lead_history: int = 2
    min_lead_time_history: int = 20
    min_month_history: int = 20
    global_std: float = 1.5
    global_samples: list[float] = field(default_factory=list)
    group_stds: dict[str, dict[tuple[Any, ...], float]] = field(default_factory=dict)
    group_samples: dict[str, dict[tuple[Any, ...], list[float]]] = field(default_factory=dict)
    group_counts: dict[str, dict[tuple[Any, ...], int]] = field(default_factory=dict)

    LEVEL_COLUMNS: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "station_month_lead": ("station_code", "month", "lead_time_bucket"),
            "station_lead": ("station_code", "lead_time_bucket"),
            "station": ("station_code",),
            "lead_time_bucket": ("lead_time_bucket",),
            "month": ("month",),
        }
    )

    def fit(self, frame: pd.DataFrame, residuals: np.ndarray) -> ResidualUncertaintyModel:
        working = self._coerce_frame(frame)
        working["residual"] = residuals
        cleaned = working.dropna(subset=["residual"])
        if cleaned.empty:
            self.global_std = self.min_std
            self.global_samples = [0.0]
            self.group_stds = {}
            self.group_samples = {}
            self.group_counts = {}
            return self

        residual_values = cleaned["residual"].astype(float).to_numpy(dtype=float)
        global_std = float(np.std(residual_values, ddof=1)) if len(residual_values) > 1 else 0.0
        self.global_std = max(
            self.min_std,
            global_std if not np.isnan(global_std) and global_std > 0.0 else self.min_std,
        )
        self.global_samples = residual_values.tolist() or [0.0]

        grouped_stds: dict[str, dict[tuple[Any, ...], float]] = {}
        grouped_samples: dict[str, dict[tuple[Any, ...], list[float]]] = {}
        grouped_counts: dict[str, dict[tuple[Any, ...], int]] = {}

        for level_name, columns in self.LEVEL_COLUMNS.items():
            samples_by_key: defaultdict[tuple[Any, ...], list[float]] = defaultdict(list)
            for _, row in cleaned.iterrows():
                key = self._group_key(row, columns)
                if self._key_has_missing(key):
                    continue
                samples_by_key[key].append(float(row["residual"]))
            grouped_stds[level_name] = {
                key: max(
                    self.min_std,
                    float(np.std(sample, ddof=1)) if len(sample) > 1 else self.global_std,
                )
                for key, sample in samples_by_key.items()
            }
            grouped_samples[level_name] = dict(samples_by_key)
            grouped_counts[level_name] = {
                key: len(sample)
                for key, sample in samples_by_key.items()
            }

        self.group_stds = grouped_stds
        self.group_samples = grouped_samples
        self.group_counts = grouped_counts
        return self

    def predict_std(self, features: Mapping[str, Any]) -> float:
        return float(self.inspect(features)["std"])

    def residual_samples_for(
        self,
        features: Mapping[str, Any],
        max_samples: int = 500,
    ) -> np.ndarray:
        inspection = self.inspect(features)
        level_name = str(inspection["selected_level"])
        key = tuple(inspection.get("selected_key", ()))
        samples = self.group_samples.get(level_name, {}).get(key)
        if not samples:
            samples = self.global_samples or [self.global_std, -self.global_std, 0.0]
        return np.array(samples[:max_samples], dtype=float)

    def inspect(self, features: Mapping[str, Any]) -> dict[str, Any]:
        row = self._coerce_mapping(features)
        counts = {
            "station_month_lead_history_count": self._count(
                "station_month_lead",
                row,
            ),
            "station_lead_history_count": self._count("station_lead", row),
            "station_history_count": self._count("station", row),
            "lead_time_history_count": self._count("lead_time_bucket", row),
            "month_history_count": self._count("month", row),
        }

        selection_order = [
            ("station_month_lead", self.min_station_month_lead_history),
            ("station_lead", self.min_station_lead_history),
            ("station", self.min_station_history),
            ("lead_time_bucket", self.min_lead_time_history),
            ("month", self.min_month_history),
        ]

        selected_level = "global"
        selected_key: tuple[Any, ...] = ()
        coverage_count = len(self.global_samples)
        std = self.global_std
        fallback_used = True
        for level_name, min_count in selection_order:
            key = self._group_key(row, self.LEVEL_COLUMNS[level_name])
            if self._key_has_missing(key):
                continue
            count = self.group_counts.get(level_name, {}).get(key, 0)
            if count < min_count:
                continue
            selected_level = level_name
            selected_key = key
            coverage_count = count
            std = self.group_stds[level_name][key]
            fallback_used = level_name != "station_month_lead"
            break

        if selected_level == "global":
            coverage_count = len(self.global_samples)
            std = self.global_std

        below_minimum_history_threshold = any(
            [
                counts["station_history_count"] < self.min_station_history,
                counts["station_lead_history_count"] < self.min_station_lead_history,
                counts["station_month_lead_history_count"] < self.min_station_month_lead_history,
            ]
        )

        return {
            **counts,
            "coverage_count": int(coverage_count),
            "selected_level": selected_level,
            "selected_key": list(selected_key),
            "std": float(max(self.min_std, std)),
            "used_fallback": fallback_used,
            "below_minimum_history_threshold": below_minimum_history_threshold,
        }

    def _count(self, level_name: str, features: Mapping[str, Any]) -> int:
        columns = self.LEVEL_COLUMNS[level_name]
        key = self._group_key(features, columns)
        if self._key_has_missing(key):
            return 0
        return int(self.group_counts.get(level_name, {}).get(key, 0))

    @staticmethod
    def _key_has_missing(key: tuple[Any, ...]) -> bool:
        for value in key:
            if value is None:
                return True
            if isinstance(value, float) and np.isnan(value):
                return True
            if isinstance(value, str) and not value.strip():
                return True
        return False

    def _coerce_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        working = frame.copy()
        if "lead_time_bucket" not in working.columns and "lead_time_hours" in working.columns:
            working["lead_time_bucket"] = working["lead_time_hours"].map(
                self._lead_time_bucket_label
            )
        if "month" not in working.columns and "target_date" in working.columns:
            working["month"] = pd.to_datetime(working["target_date"]).dt.month.astype(float)
        return working

    def _coerce_mapping(self, features: Mapping[str, Any]) -> dict[str, Any]:
        row = dict(features)
        if "lead_time_bucket" not in row and "lead_time_hours" in row:
            row["lead_time_bucket"] = self._lead_time_bucket_label(row["lead_time_hours"])
        if "month" not in row and "target_date" in row:
            row["month"] = float(pd.to_datetime(row["target_date"]).month)
        return row

    @staticmethod
    def _lead_time_bucket_label(value: Any) -> str:
        lead_time_hours = float(value)
        if lead_time_hours < 6:
            return "lt_6h"
        if lead_time_hours < 12:
            return "6_12h"
        if lead_time_hours < 24:
            return "12_24h"
        if lead_time_hours < 48:
            return "24_48h"
        if lead_time_hours < 72:
            return "48_72h"
        return "72h_plus"

    @staticmethod
    def _group_key(
        row: Mapping[str, Any],
        columns: tuple[str, ...],
    ) -> tuple[Any, ...]:
        return tuple(row.get(column) for column in columns)
