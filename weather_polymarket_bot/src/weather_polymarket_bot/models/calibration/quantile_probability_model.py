"""Quantile regression model that directly estimates bucket probabilities.

Instead of predicting a single mean temperature and fitting a parametric CDF,
this model trains multiple quantile regressors (e.g. at the 5th, 10th, ..., 95th
percentiles) and uses the resulting non-parametric conditional distribution to
compute bucket probabilities via linear interpolation.

WHY THIS MATTERS:
- Weather max-temperature distributions are often skewed or bimodal (cloud cover
  vs. clear sky regimes) — a Normal CDF systematically misprices tail buckets.
- Quantile regression captures the *actual shape* of the conditional distribution,
  including heavy tails and asymmetry, without distributional assumptions.
- Tail buckets (e.g. "30°C+") are where Polymarket tends to have the juiciest
  mispricing — and where a Gaussian assumption hurts the most.
"""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from weather_polymarket_bot.domain.enums import DistributionFamily
from weather_polymarket_bot.domain.models import (
    ContinuousDistribution,
    RoundingSpec,
    TemperatureBucket,
)
from weather_polymarket_bot.models.calibration.residual_model import ResidualUncertaintyModel


# Default quantile levels — 19 quantiles from 5% to 95%.
DEFAULT_QUANTILES: tuple[float, ...] = tuple(q / 100.0 for q in range(5, 100, 5))


class QuantileProbabilityModel:
    """Non-parametric bucket probability model using quantile regression.

    Trains one GradientBoostingRegressor per quantile level, then interpolates
    the resulting empirical CDF to assign probabilities to temperature buckets.
    """

    MODEL_VARIANT = "quantile_regression"

    def __init__(
        self,
        *,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
        residual_model: ResidualUncertaintyModel | None = None,
        trust_config: Mapping[str, Any] | None = None,
        base_regressor_params: dict[str, Any] | None = None,
    ) -> None:
        self.quantiles = quantiles
        self.residual_model = residual_model or ResidualUncertaintyModel()
        self.trust_config = dict(trust_config or {})
        self.base_regressor_params = base_regressor_params or {
            "n_estimators": 200,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "min_samples_leaf": 5,
        }
        self.quantile_regressors: dict[float, Pipeline] = {}
        self.feature_columns: list[str] = []
        self.numeric_feature_columns: list[str] = []
        self.categorical_feature_columns: list[str] = []
        self.fit_diagnostics: dict[str, Any] = {}
        self.coverage_summary: dict[str, dict[str, int]] = {}
        self.out_of_sample_summary: dict[str, Any] = {}
        self.training_row_count: int = 0
        self.model_variant: str = self.MODEL_VARIANT

    @property
    def mode_name(self) -> str:
        return "calibrated_quantile_regression"

    @property
    def is_fitted(self) -> bool:
        return len(self.quantile_regressors) > 0 and bool(self.feature_columns)

    @classmethod
    def lead_time_bucket_label(cls, value: Any) -> str:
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

    def fit(
        self,
        frame: pd.DataFrame,
        *,
        feature_columns: list[str],
        target_column: str = "observed_max_temperature_c",
        categorical_feature_columns: list[str] | None = None,
    ) -> QuantileProbabilityModel:
        working = self._coerce_frame(frame).dropna(subset=[target_column]).copy()
        self.training_row_count = len(working)
        if working.empty:
            return self

        categorical_columns = self._resolve_categorical_columns(
            working, feature_columns, categorical_feature_columns
        )
        numeric_columns = [
            col for col in feature_columns
            if col in working.columns and col not in categorical_columns
        ]
        self.numeric_feature_columns = numeric_columns
        self.categorical_feature_columns = categorical_columns
        self.feature_columns = numeric_columns + categorical_columns

        if not self.feature_columns:
            raise ValueError("Quantile fit requires at least one feature column")

        features_frame = working[self.feature_columns].copy()
        y = working[target_column].astype(float).to_numpy(dtype=float)

        preprocessor = self._build_preprocessor()

        for quantile in self.quantiles:
            regressor = GradientBoostingRegressor(
                loss="quantile",
                alpha=quantile,
                **self.base_regressor_params,
            )
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", clone(preprocessor)),
                    ("model", regressor),
                ]
            )
            pipeline.fit(features_frame, y)
            self.quantile_regressors[quantile] = pipeline

        # Fit residual model using the median regressor for compatibility.
        if 0.5 in self.quantile_regressors:
            median_predictions = self.quantile_regressors[0.5].predict(features_frame)
            residuals = y - median_predictions
            self.residual_model.fit(working.assign(prediction=median_predictions), residuals)

        self.fit_diagnostics = self._compute_diagnostics(working, y, features_frame)
        self.coverage_summary = self._build_coverage_summary(working)
        return self

    def predict_quantiles(self, features: Mapping[str, Any]) -> dict[float, float]:
        """Predict temperature values at each fitted quantile level."""
        if not self.is_fitted:
            raise RuntimeError("QuantileProbabilityModel must be fit before prediction")
        feature_row = self._coerce_feature_row(features)
        features_frame = self._prediction_frame(feature_row)
        result: dict[float, float] = {}
        for quantile in sorted(self.quantiles):
            pipeline = self.quantile_regressors[quantile]
            result[quantile] = float(pipeline.predict(features_frame)[0])
        return self._enforce_monotonicity(result)

    def predict_distribution(self, features: Mapping[str, Any]) -> ContinuousDistribution:
        """Predict a continuous distribution summary for compatibility."""
        quantile_values = self.predict_quantiles(features)
        values = list(quantile_values.values())
        mean = float(np.mean(values))
        std = max(float(np.std(values, ddof=1)) if len(values) > 1 else 1.0, 0.75)
        skew_value = float(skew(values)) if len(values) >= 3 else 0.0
        return ContinuousDistribution(
            family=DistributionFamily.EMPIRICAL_BOOTSTRAP,
            mean=mean,
            std=std,
            skew=skew_value,
            residual_samples=values,
        )

    def bucket_probabilities(
        self,
        distribution: ContinuousDistribution,
        buckets: list[TemperatureBucket],
        *,
        rounding: RoundingSpec | None = None,
        quantile_values: dict[float, float] | None = None,
    ) -> dict[str, float]:
        """Compute bucket probabilities from quantile predictions.

        Uses the empirical CDF defined by the quantile predictions to assign
        probability mass to each bucket via linear interpolation.
        """
        if quantile_values is None:
            quantile_values = dict(
                zip(self.quantiles, distribution.residual_samples, strict=False)
            ) if distribution.residual_samples else {}

        if not quantile_values:
            equal_weight = 1.0 / max(len(buckets), 1)
            return {bucket.display_label: equal_weight for bucket in buckets}

        raw_probs = {
            bucket.display_label: self._bucket_probability_from_quantiles(
                quantile_values, bucket, rounding
            )
            for bucket in buckets
        }
        total = sum(raw_probs.values())
        if total <= 0:
            equal_weight = 1.0 / max(len(raw_probs), 1)
            return {key: equal_weight for key in raw_probs}
        return {key: value / total for key, value in raw_probs.items()}

    def price_buckets(
        self,
        features: Mapping[str, Any],
        buckets: list[TemperatureBucket],
        *,
        rounding: RoundingSpec | None = None,
    ) -> dict[str, float]:
        """End-to-end: predict quantiles and compute bucket probabilities."""
        quantile_values = self.predict_quantiles(features)
        distribution = self.predict_distribution(features)
        return self.bucket_probabilities(
            distribution, buckets, rounding=rounding, quantile_values=quantile_values
        )

    def inspect_regime(self, features: Mapping[str, Any]) -> dict[str, Any]:
        row = self._coerce_feature_row(features)
        residual_info = self.residual_model.inspect(row)
        return {
            **residual_info,
            "calibration_quality_flag": "quantile_regression",
            "model_confidence_flag": "medium" if self.training_row_count >= 20 else "low",
            "below_minimum_history_threshold": self.training_row_count < 12,
            "selected_model_variant": self.MODEL_VARIANT,
            "selection_reason": "quantile_regression",
            "hybrid_eligible": False,
            "fallback_to_baseline": False,
        }

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            pickle.dump(self, handle)

    @staticmethod
    def load(path: str | Path) -> QuantileProbabilityModel:
        with Path(path).open("rb") as handle:
            loaded = pickle.load(handle)  # noqa: S301
        if not isinstance(loaded, QuantileProbabilityModel):
            raise TypeError("Loaded artifact is not a QuantileProbabilityModel")
        return loaded

    # ── internals ──

    def _build_preprocessor(self) -> ColumnTransformer:
        transformers = [
            (
                "numeric",
                Pipeline(
                    steps=[("imputer", SimpleImputer(strategy="constant", fill_value=0.0))]
                ),
                self.numeric_feature_columns,
            ),
        ]
        if self.categorical_feature_columns:
            transformers.append(
                (
                    "categorical",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            (
                                "encoder",
                                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                            ),
                        ]
                    ),
                    self.categorical_feature_columns,
                )
            )
        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=0.0,
        )

    @staticmethod
    def _enforce_monotonicity(quantile_values: dict[float, float]) -> dict[float, float]:
        """Ensure quantile predictions are non-decreasing (isotonic repair)."""
        sorted_keys = sorted(quantile_values.keys())
        values = [quantile_values[k] for k in sorted_keys]
        repaired = []
        running_max = float("-inf")
        for v in values:
            running_max = max(running_max, v)
            repaired.append(running_max)
        return dict(zip(sorted_keys, repaired, strict=False))

    def _bucket_probability_from_quantiles(
        self,
        quantile_values: dict[float, float],
        bucket: TemperatureBucket,
        rounding: RoundingSpec | None,
    ) -> float:
        """Interpolate the empirical CDF to estimate P(temperature in bucket)."""
        lower, upper, lower_inc, upper_inc = bucket.effective_bounds(rounding)
        cdf_upper = self._interpolate_cdf(quantile_values, upper) if upper is not None else 1.0
        cdf_lower = self._interpolate_cdf(quantile_values, lower) if lower is not None else 0.0
        probability = max(0.0, cdf_upper - cdf_lower)
        return probability

    @staticmethod
    def _interpolate_cdf(quantile_values: dict[float, float], temperature: float) -> float:
        """Linear interpolation on the empirical quantile function → CDF value."""
        sorted_items = sorted(quantile_values.items(), key=lambda item: item[0])
        quantile_levels = [q for q, _ in sorted_items]
        temperatures = [t for _, t in sorted_items]

        if temperature <= temperatures[0]:
            return 0.0
        if temperature >= temperatures[-1]:
            return 1.0

        for i in range(len(temperatures) - 1):
            if temperatures[i] <= temperature <= temperatures[i + 1]:
                if temperatures[i + 1] == temperatures[i]:
                    return quantile_levels[i + 1]
                fraction = (temperature - temperatures[i]) / (
                    temperatures[i + 1] - temperatures[i]
                )
                return quantile_levels[i] + fraction * (
                    quantile_levels[i + 1] - quantile_levels[i]
                )
        return 0.5

    def _prediction_frame(self, feature_row: dict[str, Any]) -> pd.DataFrame:
        row_data = {
            col: [feature_row.get(col, 0.0 if col in self.numeric_feature_columns else "UNKNOWN")]
            for col in self.feature_columns
        }
        return pd.DataFrame(row_data)

    def _coerce_feature_row(self, features: Mapping[str, Any]) -> dict[str, Any]:
        row = dict(features)
        if "lead_time_bucket" not in row and "lead_time_hours" in row:
            row["lead_time_bucket"] = self.lead_time_bucket_label(row["lead_time_hours"])
        if "month" not in row and "target_date" in row:
            row["month"] = float(pd.to_datetime(row["target_date"]).month)
        return row

    def _coerce_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        working = frame.copy()
        if "lead_time_bucket" not in working.columns and "lead_time_hours" in working.columns:
            working["lead_time_bucket"] = working["lead_time_hours"].map(
                self.lead_time_bucket_label
            )
        if "month" not in working.columns and "target_date" in working.columns:
            working["month"] = pd.to_datetime(working["target_date"]).dt.month.astype(float)
        return working

    @staticmethod
    def _resolve_categorical_columns(
        frame: pd.DataFrame,
        feature_columns: list[str],
        explicit: list[str] | None,
    ) -> list[str]:
        if explicit is not None:
            return [col for col in explicit if col in frame.columns and col in feature_columns]
        return [
            col for col in feature_columns
            if col in frame.columns and frame[col].dtype == "object"
        ]

    def _compute_diagnostics(
        self,
        working: pd.DataFrame,
        y: np.ndarray,
        features_frame: pd.DataFrame,
    ) -> dict[str, Any]:
        diagnostics: dict[str, Any] = {
            "training_rows": len(working),
            "quantile_count": len(self.quantiles),
            "feature_columns": list(self.feature_columns),
        }
        if 0.5 in self.quantile_regressors:
            median_pred = self.quantile_regressors[0.5].predict(features_frame)
            diagnostics["median_rmse"] = float(np.sqrt(mean_squared_error(y, median_pred)))
            diagnostics["median_mae"] = float(mean_absolute_error(y, median_pred))
        return diagnostics

    def _build_coverage_summary(self, working: pd.DataFrame) -> dict[str, dict[str, int]]:
        summary: dict[str, dict[str, int]] = {}
        if "station_code" in working.columns:
            station_counts = working["station_code"].value_counts().to_dict()
            summary["by_station"] = {str(k): int(v) for k, v in station_counts.items()}
        if "lead_time_bucket" in working.columns:
            lead_counts = working["lead_time_bucket"].value_counts().to_dict()
            summary["by_lead_time_bucket"] = {str(k): int(v) for k, v in lead_counts.items()}
        return summary
