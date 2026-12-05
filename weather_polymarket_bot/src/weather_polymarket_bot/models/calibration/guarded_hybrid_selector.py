"""Guarded hybrid selector that routes between baseline and warm-uplift models."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from weather_polymarket_bot.domain.models import (
    ContinuousDistribution,
    RoundingSpec,
    TemperatureBucket,
)
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)


class GuardedHybridSelector:
    """Route by station+lead regime while preserving baseline safety fallbacks."""

    def __init__(
        self,
        *,
        baseline_model: BucketProbabilityModel,
        warm_uplift_model: BucketProbabilityModel,
        regime_rules: dict[str, dict[str, Any]],
        guard_stations: list[str] | None = None,
        selector_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.baseline_model = baseline_model
        self.warm_uplift_model = warm_uplift_model
        self.regime_rules = {
            str(key): dict(value)
            for key, value in regime_rules.items()
        }
        self.guard_stations = sorted(
            {station.strip().upper() for station in guard_stations or [] if station.strip()}
        )
        self.selector_metadata = dict(selector_metadata or {})

    @property
    def mode_name(self) -> str:
        return "calibrated_deterministic_guarded_hybrid"

    @property
    def is_fitted(self) -> bool:
        return self.baseline_model.is_fitted and self.warm_uplift_model.is_fitted

    def lead_time_bucket_label(self, value: Any) -> str:
        return self.baseline_model.lead_time_bucket_label(value)

    def inspect_selection(self, features: dict[str, Any] | Any) -> dict[str, Any]:
        getter = getattr(features, "get", lambda _key, _default=None: None)
        station_code = str(getter("station_code") or "").upper()
        lead_time_bucket = str(
            getter("lead_time_bucket") or ""
        )
        regime_key = f"{station_code}|{lead_time_bucket}"
        if station_code in self.guard_stations:
            return {
                "selected_model_variant": BucketProbabilityModel.BASELINE_VARIANT,
                "selection_reason": "guard_station_protected",
                "hybrid_eligible": False,
                "fallback_to_baseline": True,
                "regime_key": regime_key,
            }
        rule = self.regime_rules.get(regime_key)
        if not rule:
            return {
                "selected_model_variant": BucketProbabilityModel.BASELINE_VARIANT,
                "selection_reason": "baseline_default",
                "hybrid_eligible": False,
                "fallback_to_baseline": True,
                "regime_key": regime_key,
            }
        selected_variant = str(
            rule.get("selected_model_variant", BucketProbabilityModel.BASELINE_VARIANT)
        )
        return {
            "selected_model_variant": selected_variant,
            "selection_reason": str(rule.get("selection_reason", "baseline_default")),
            "hybrid_eligible": bool(rule.get("hybrid_eligible", False)),
            "fallback_to_baseline": selected_variant != BucketProbabilityModel.WARM_UPLIFT_VARIANT,
            "regime_key": regime_key,
        }

    def predict_distribution(self, features: dict[str, Any] | Any) -> ContinuousDistribution:
        model = self._selected_model(features)
        return model.predict_distribution(features)

    def bucket_probabilities(
        self,
        distribution: ContinuousDistribution,
        buckets: list[TemperatureBucket],
        *,
        rounding: RoundingSpec | None = None,
    ) -> dict[str, float]:
        return self.baseline_model.bucket_probabilities(
            distribution,
            buckets,
            rounding=rounding,
        )

    def inspect_regime(self, features: dict[str, Any] | Any) -> dict[str, Any]:
        selection = self.inspect_selection(features)
        model = self._selected_model(features)
        inspection = model.inspect_regime(features)
        return {
            **inspection,
            **selection,
            "hybrid_selector_enabled": True,
        }

    def evaluate_bucket_predictions(
        self,
        probability_rows: list[dict[str, float]],
        realized_labels: list[str],
    ) -> dict[str, Any]:
        return self.baseline_model.evaluate_bucket_predictions(
            probability_rows,
            realized_labels,
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            pickle.dump(self, handle)

    @staticmethod
    def load(path: str | Path) -> GuardedHybridSelector:
        with Path(path).open("rb") as handle:
            loaded = pickle.load(handle)  # noqa: S301
        if not isinstance(loaded, GuardedHybridSelector):
            raise TypeError("Loaded artifact is not a GuardedHybridSelector")
        return loaded

    def _selected_model(self, features: dict[str, Any] | Any) -> BucketProbabilityModel:
        selection = self.inspect_selection(features)
        if (
            selection["selected_model_variant"]
            == BucketProbabilityModel.WARM_UPLIFT_VARIANT
        ):
            return self.warm_uplift_model
        return self.baseline_model
