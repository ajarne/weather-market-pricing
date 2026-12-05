"""Calibrated station-day max model that converts forecasts into bucket probabilities."""

from __future__ import annotations

import pickle
from collections import defaultdict
from collections.abc import Mapping
from itertools import pairwise
from math import sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, skew, skewnorm
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import log_loss, mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from weather_polymarket_bot.domain.enums import DistributionFamily
from weather_polymarket_bot.domain.models import (
    ContinuousDistribution,
    RoundingSpec,
    TemperatureBucket,
)
from weather_polymarket_bot.models.calibration.feature_builder import (
    CalibrationFeatureBuilder,
)
from weather_polymarket_bot.models.calibration.residual_model import ResidualUncertaintyModel
from weather_polymarket_bot.utils.temperature import from_celsius


class BucketProbabilityModel:
    """Calibrated station-day bucket probability model."""

    BASELINE_VARIANT = "baseline_gbr"
    BIAS_CORRECTED_VARIANT = "bias_corrected_gbr"
    WARM_UPLIFT_VARIANT = "warm_uplift_gbr"

    def __init__(
        self,
        *,
        distribution_family: DistributionFamily = DistributionFamily.NORMAL,
        regressor: GradientBoostingRegressor | None = None,
        residual_model: ResidualUncertaintyModel | None = None,
        trust_config: Mapping[str, Any] | None = None,
        model_variant: str = BASELINE_VARIANT,
    ) -> None:
        self.distribution_family = distribution_family
        self.model_variant = self._normalize_model_variant(model_variant)
        self.regressor_template = regressor or self._default_regressor(self.model_variant)
        self.regressor: Pipeline | None = None
        self.feature_builder = (
            None
            if self.model_variant == self.BASELINE_VARIANT
            else CalibrationFeatureBuilder()
        )
        self.correction_model_template = (
            None
            if self.model_variant in {
                self.BASELINE_VARIANT,
                self.WARM_UPLIFT_VARIANT,
            }
            else Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="constant", fill_value=0.0),
                    ),
                    ("scaler", StandardScaler()),
                    ("model", Ridge(alpha=1.0)),
                ]
            )
        )
        self.correction_model: Pipeline | None = None
        self.residual_model = residual_model or ResidualUncertaintyModel()
        self.base_feature_columns: list[str] = []
        self.feature_columns: list[str] = []
        self.numeric_feature_columns: list[str] = []
        self.categorical_feature_columns: list[str] = []
        self.correction_feature_columns: list[str] = []
        self.fit_diagnostics: dict[str, Any] = {}
        self.trust_config = self._normalize_trust_config(trust_config or {})
        self.coverage_summary: dict[str, dict[str, int]] = {}
        self.out_of_sample_summary: dict[str, Any] = {}
        self.training_row_count: int = 0

    @property
    def mode_name(self) -> str:
        """Human-readable calibration mode for logs and signal metadata."""

        if self.model_variant == self.BIAS_CORRECTED_VARIANT:
            return "calibrated_deterministic_bias_corrected"
        if self.model_variant == self.WARM_UPLIFT_VARIANT:
            return "calibrated_deterministic_warm_uplift"
        return "calibrated_deterministic"

    @property
    def is_fitted(self) -> bool:
        """Return whether the fitted regressor artifact is available."""

        return self.regressor is not None and bool(self.feature_columns)

    @classmethod
    def lead_time_bucket_label(cls, value: Any) -> str:
        """Map lead time in hours into the model's residual bucket labels."""

        return cls._lead_time_bucket_label(value)

    def fit(
        self,
        frame: pd.DataFrame,
        *,
        feature_columns: list[str],
        target_column: str = "observed_max_temperature_c",
        categorical_feature_columns: list[str] | None = None,
        trust_config: Mapping[str, Any] | None = None,
    ) -> BucketProbabilityModel:
        working = self._coerce_frame(frame)
        if trust_config is not None:
            self.trust_config = self._normalize_trust_config(trust_config)
        self._configure_residual_model()
        self.training_row_count = len(working)
        self.base_feature_columns = list(feature_columns)
        working = self._prepare_feature_frame(
            working,
            target_column=target_column,
            fit_feature_builder=True,
        )

        categorical_columns = self._resolve_categorical_columns(
            working,
            self._effective_feature_columns(feature_columns, working),
            categorical_feature_columns,
        )
        numeric_columns = [
            column
            for column in self._effective_feature_columns(feature_columns, working)
            if column in working.columns and column not in categorical_columns
        ]
        self.numeric_feature_columns = numeric_columns
        self.categorical_feature_columns = categorical_columns
        self.feature_columns = numeric_columns + categorical_columns

        if not self.feature_columns:
            raise ValueError("Calibration fit requires at least one feature column")

        features_frame = working[self.feature_columns].copy()
        y = working[target_column].astype(float)
        fit_target = self._fit_target(
            working,
            target=y.to_numpy(dtype=float),
        )
        self.regressor = Pipeline(
            steps=[
                (
                    "preprocessor",
                    ColumnTransformer(
                        transformers=[
                            (
                                "numeric",
                                Pipeline(
                                    steps=[
                                        (
                                            "imputer",
                                            SimpleImputer(strategy="constant", fill_value=0.0),
                                        )
                                    ]
                                ),
                                self.numeric_feature_columns,
                            ),
                            (
                                "categorical",
                                Pipeline(
                                    steps=[
                                        (
                                            "imputer",
                                            SimpleImputer(strategy="most_frequent"),
                                        ),
                                        (
                                            "encoder",
                                            OneHotEncoder(
                                                handle_unknown="ignore",
                                                sparse_output=False,
                                            ),
                                        ),
                                    ]
                                ),
                                self.categorical_feature_columns,
                            ),
                        ],
                        remainder="drop",
                        sparse_threshold=0.0,
                    ),
                ),
                ("model", clone(self.regressor_template)),
            ]
        )
        fit_kwargs = self._regressor_fit_kwargs(working)
        self.regressor.fit(features_frame, fit_target, **fit_kwargs)
        base_predictions = self._compose_base_predictions(
            working,
            self.regressor.predict(features_frame),
        )
        predictions = self._apply_correction_model(
            working,
            base_predictions=base_predictions,
            target=y.to_numpy(dtype=float),
            fit_model=True,
        )
        residuals = y.to_numpy(dtype=float) - predictions
        self.residual_model.fit(working.assign(prediction=predictions), residuals)
        self.coverage_summary = self._build_coverage_summary(working)
        self.fit_diagnostics = self.evaluate_frame(
            frame,
            target_column=target_column,
        )
        return self

    def predict_distribution(self, features: Mapping[str, Any]) -> ContinuousDistribution:
        if self.regressor is None:
            raise RuntimeError("BucketProbabilityModel must be fit or loaded before prediction")
        feature_row = self._prepare_feature_row(features)
        features_frame = self._prediction_frame_from_row(
            feature_row,
            self.feature_columns,
        )
        base_mean = float(
            self._compose_single_base_prediction(
                feature_row,
                float(self.regressor.predict(features_frame)[0]),
            )
        )
        mean = float(self._apply_correction_to_row(feature_row, base_mean))
        std = float(self._predict_std(feature_row))
        residual_samples = self.residual_model.residual_samples_for(feature_row).tolist()
        skew_value = 0.0
        if len(residual_samples) >= 3:
            residual_sample_array = np.array(residual_samples, dtype=float)
            if float(np.std(residual_sample_array, ddof=1)) > 1e-6:
                skew_value = float(skew(residual_sample_array))
        return ContinuousDistribution(
            family=self.distribution_family,
            mean=mean,
            std=max(std, 1e-6),
            skew=skew_value,
            residual_samples=[float(item) for item in residual_samples],
        )

    def inspect_regime(self, features: Mapping[str, Any]) -> dict[str, Any]:
        row = self._coerce_feature_row(features)
        residual_info = self.residual_model.inspect(row)
        overall_oos = self.out_of_sample_summary.get("overall", {})
        station_metrics = self._group_metrics_lookup(
            self.out_of_sample_summary.get("by_station", {}),
            row.get("station_code"),
        )
        regime_key = f"{row.get('station_code') or ''}|{row.get('lead_time_bucket') or ''}"
        regime_metrics = self._group_metrics_lookup(
            self.out_of_sample_summary.get("by_station_lead_time_bucket", {}),
            regime_key,
        )
        city_metrics = self._group_metrics_lookup(
            self.out_of_sample_summary.get("by_city", {}),
            row.get("city"),
        )
        lead_metrics = self._group_metrics_lookup(
            self.out_of_sample_summary.get("by_lead_time_bucket", {}),
            row.get("lead_time_bucket"),
        )
        station_trust = self._trust_summary_entry(
            self.out_of_sample_summary.get("trust_summary", {}),
            trusted_key="trusted_stations",
            weak_key="weak_stations",
            group_key=row.get("station_code"),
        )
        regime_trust = self._trust_summary_entry(
            self.out_of_sample_summary.get("trust_summary", {}),
            trusted_key="trusted_station_lead_regimes",
            weak_key="weak_station_lead_regimes",
            group_key=regime_key,
        )
        calibration_quality_flag = self._calibration_quality_flag(
            residual_info=residual_info,
            overall_oos=overall_oos,
            station_metrics=station_metrics,
            regime_metrics=regime_metrics,
            station_trust=station_trust,
            regime_trust=regime_trust,
        )
        model_confidence_flag = self._model_confidence_flag(
            residual_info=residual_info,
            calibration_quality_flag=calibration_quality_flag,
        )
        trust_limitation_class = self._trust_limitation_class(
            regime_trust=regime_trust,
            station_trust=station_trust,
            regime_metrics=regime_metrics,
        )
        return {
            **residual_info,
            "calibration_quality_flag": calibration_quality_flag,
            "model_confidence_flag": model_confidence_flag,
            "oos_station_rows": station_metrics.get("rows"),
            "oos_station_rmse": station_metrics.get("rmse"),
            "oos_station_unique_dates": station_metrics.get("unique_target_dates"),
            "oos_city_rows": city_metrics.get("rows"),
            "oos_lead_time_rows": lead_metrics.get("rows"),
            "oos_regime_rows": regime_metrics.get("rows"),
            "oos_regime_rmse": regime_metrics.get("rmse"),
            "oos_regime_unique_dates": regime_metrics.get("unique_target_dates"),
            "oos_regime_residual_std": regime_metrics.get("residual_std"),
            "oos_regime_bucket_log_loss": regime_metrics.get("bucket_log_loss"),
            "oos_regime_bucket_brier_score": regime_metrics.get("bucket_brier_score"),
            "station_trust_status": station_trust["status"],
            "station_trust_failure_reason": station_trust.get("reason"),
            "station_rows_needed_for_trust": station_trust.get("rows_needed_for_trust"),
            "station_unique_dates_needed_for_trust": station_trust.get(
                "unique_dates_needed_for_trust"
            ),
            "regime_trust_status": regime_trust["status"],
            "regime_trust_failure_reason": regime_trust.get("reason"),
            "regime_rows_needed_for_trust": regime_trust.get("rows_needed_for_trust"),
            "regime_unique_dates_needed_for_trust": regime_trust.get(
                "unique_dates_needed_for_trust"
            ),
            "trust_limitation_class": trust_limitation_class,
        }

    def bucket_probabilities(
        self,
        distribution: ContinuousDistribution,
        buckets: list[TemperatureBucket],
        *,
        rounding: RoundingSpec | None = None,
    ) -> dict[str, float]:
        raw_probs = {
            bucket.display_label: self._bucket_probability(distribution, bucket, rounding)
            for bucket in buckets
        }
        total = sum(raw_probs.values())
        if total <= 0:
            equal_weight = 1.0 / max(len(raw_probs), 1)
            return {key: equal_weight for key in raw_probs}
        return {key: value / total for key, value in raw_probs.items()}

    def evaluate_frame(
        self,
        frame: pd.DataFrame,
        *,
        target_column: str = "observed_max_temperature_c",
        bucket_metadata_column: str = "bucket_metadata",
        rounding_metadata_column: str = "rounding_metadata",
    ) -> dict[str, Any]:
        if self.regressor is None:
            raise RuntimeError("BucketProbabilityModel must be fit or loaded before evaluation")
        working = self._prepare_feature_frame(
            frame,
            target_column=target_column,
            fit_feature_builder=False,
        )
        y_true = working[target_column].astype(float).to_numpy(dtype=float)
        y_pred = self._predict_mean_frame(working)
        residuals = y_true - y_pred

        diagnostics: dict[str, Any] = {
            "mode": self.mode_name,
            "model_variant": self.model_variant,
            "distribution_family": self.distribution_family.value,
            "feature_columns": self.feature_columns,
            "numeric_feature_columns": self.numeric_feature_columns,
            "categorical_feature_columns": self.categorical_feature_columns,
            "correction_feature_columns": self.correction_feature_columns,
            "training_rows": len(working),
            "trust_config": self.trust_config,
            "coverage_summary": self.coverage_summary,
            "overall": self._point_metrics(y_true, y_pred, residuals),
            "by_station": self._group_point_metrics(
                working,
                y_pred,
                residuals,
                target_column=target_column,
                group_column="station_code",
            ),
            "by_city": self._group_point_metrics(
                working,
                y_pred,
                residuals,
                target_column=target_column,
                group_column="city",
            ),
            "by_month": self._group_point_metrics(
                working,
                y_pred,
                residuals,
                target_column=target_column,
                group_column="month",
            ),
            "by_season": self._group_point_metrics(
                self._with_season(working),
                y_pred,
                residuals,
                target_column=target_column,
                group_column="season",
            ),
            "by_lead_time_bucket": self._group_point_metrics(
                working,
                y_pred,
                residuals,
                target_column=target_column,
                group_column="lead_time_bucket",
            ),
            "bucket_probability_metrics": {},
        }

        if bucket_metadata_column in working.columns:
            diagnostics["bucket_probability_metrics"] = self._bucket_probability_metrics(
                working,
                target_column=target_column,
                bucket_metadata_column=bucket_metadata_column,
                rounding_metadata_column=rounding_metadata_column,
            )
        return diagnostics

    def evaluate_bucket_predictions(
        self,
        probability_rows: list[dict[str, float]],
        realized_labels: list[str],
    ) -> dict[str, Any]:
        if not probability_rows or not realized_labels:
            return {
                "brier_score": None,
                "log_loss": None,
                "calibration_curve": {},
                "probability_band_table": [],
                "average_entropy": None,
                "average_sharpness": None,
            }
        classes = sorted({label for row in probability_rows for label in row})
        matrix = np.array(
            [[row.get(label, 0.0) for label in classes] for row in probability_rows],
            dtype=float,
        )
        observed = np.array([classes.index(label) for label in realized_labels], dtype=int)
        one_hot = np.eye(len(classes))[observed]
        brier = float(np.mean(np.sum((matrix - one_hot) ** 2, axis=1)))
        loss = float(log_loss(observed, matrix, labels=list(range(len(classes)))))
        calibration: dict[str, list[list[float]]] = {}
        for idx, label in enumerate(classes):
            y_true_label = one_hot[:, idx]
            if len(np.unique(y_true_label)) < 2:
                prob_true = np.array([float(np.mean(y_true_label))], dtype=float)
                prob_pred = np.array([float(np.mean(matrix[:, idx]))], dtype=float)
            else:
                prob_true, prob_pred = calibration_curve(
                    y_true_label,
                    matrix[:, idx],
                    n_bins=min(10, len(matrix)),
                    strategy="uniform",
                )
            calibration[label] = [prob_true.tolist(), prob_pred.tolist()]
        entropy_values = [
            self._entropy(list(row.values()))
            for row in probability_rows
            if row
        ]
        max_class_count = max(len(classes), 1)
        max_entropy = np.log(max_class_count) if max_class_count > 1 else 1.0
        average_entropy = float(np.mean(entropy_values)) if entropy_values else 0.0
        average_sharpness = 1.0 - (average_entropy / max_entropy) if max_entropy > 0 else 0.0
        return {
            "brier_score": brier,
            "log_loss": loss,
            "calibration_curve": calibration,
            "probability_band_table": self._probability_band_table(
                probability_rows,
                realized_labels,
            ),
            "average_entropy": average_entropy,
            "average_sharpness": float(max(0.0, average_sharpness)),
        }

    def crps(self, distribution: ContinuousDistribution, observed_value: float) -> float:
        """Continuous ranked probability score for a Gaussian approximation."""

        std = max(distribution.std, 1e-6)
        z_score = (observed_value - distribution.mean) / std
        return std * (
            z_score * (2.0 * norm.cdf(z_score) - 1.0)
            + 2.0 * norm.pdf(z_score)
            - 1.0 / sqrt(np.pi)
        )

    def save(self, path: str | Path) -> None:
        with Path(path).open("wb") as handle:
            pickle.dump(self, handle)

    @staticmethod
    def load(path: str | Path) -> BucketProbabilityModel:
        with Path(path).open("rb") as handle:
            loaded = pickle.load(handle)  # noqa: S301
        if not isinstance(loaded, BucketProbabilityModel):
            raise TypeError("Loaded artifact is not a BucketProbabilityModel")
        loaded._ensure_compatibility()
        return loaded

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._ensure_compatibility()

    @classmethod
    def supported_model_variants(cls) -> list[str]:
        return [
            cls.BASELINE_VARIANT,
            cls.BIAS_CORRECTED_VARIANT,
            cls.WARM_UPLIFT_VARIANT,
        ]

    @classmethod
    def _normalize_model_variant(cls, model_variant: str) -> str:
        variant = str(model_variant or cls.BASELINE_VARIANT).strip().lower()
        if variant not in cls.supported_model_variants():
            raise ValueError(f"Unsupported model_variant: {model_variant}")
        return variant

    @classmethod
    def _default_regressor(cls, model_variant: str) -> GradientBoostingRegressor:
        if model_variant == cls.BIAS_CORRECTED_VARIANT:
            return GradientBoostingRegressor(
                random_state=42,
                learning_rate=0.05,
                n_estimators=300,
                max_depth=3,
                min_samples_leaf=4,
                subsample=0.8,
            )
        if model_variant == cls.WARM_UPLIFT_VARIANT:
            return GradientBoostingRegressor(
                random_state=42,
                learning_rate=0.04,
                n_estimators=450,
                max_depth=3,
                min_samples_leaf=4,
                subsample=0.85,
            )
        return GradientBoostingRegressor(random_state=42)

    def _configure_residual_model(self) -> None:
        self.residual_model.min_station_history = int(self.trust_config["min_station_history"])
        self.residual_model.min_station_lead_history = int(
            self.trust_config["min_station_lead_history"]
        )
        self.residual_model.min_station_month_lead_history = int(
            self.trust_config["min_station_month_lead_history"]
        )
        self.residual_model.min_lead_time_history = int(
            self.trust_config["min_lead_time_history"]
        )
        self.residual_model.min_month_history = int(self.trust_config["min_month_history"])

    def _prepare_feature_frame(
        self,
        frame: pd.DataFrame,
        *,
        target_column: str,
        fit_feature_builder: bool,
    ) -> pd.DataFrame:
        working = self._coerce_frame(frame)
        if self.feature_builder is None:
            return working
        if fit_feature_builder:
            self.feature_builder.fit(working, target_column=target_column)
        return self.feature_builder.transform_frame(working)

    def _prepare_feature_row(self, features: Mapping[str, Any]) -> dict[str, Any]:
        row = self._coerce_feature_row(features)
        if self.feature_builder is None:
            return row
        return self.feature_builder.transform_row(row)

    def _effective_feature_columns(
        self,
        feature_columns: list[str],
        frame: pd.DataFrame,
    ) -> list[str]:
        ordered = [column for column in feature_columns if column in frame.columns]
        if self.feature_builder is None:
            return ordered
        seen = set(ordered)
        for column in self.feature_builder.added_feature_columns:
            if column in frame.columns and column not in seen:
                ordered.append(column)
                seen.add(column)
        return ordered

    def _fit_target(
        self,
        frame: pd.DataFrame,
        *,
        target: np.ndarray,
    ) -> np.ndarray:
        target_array = np.array(target, dtype=float)
        if self.model_variant != self.WARM_UPLIFT_VARIANT:
            return target_array
        forecast_max = pd.to_numeric(
            frame.get("forecast_max_temp_c"),
            errors="coerce",
        ).fillna(0.0)
        return target_array - forecast_max.to_numpy(dtype=float)

    def _regressor_fit_kwargs(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        if self.model_variant != self.WARM_UPLIFT_VARIANT:
            return {}
        weights = self._warm_sample_weights(frame)
        return {"model__sample_weight": weights}

    def _warm_sample_weights(self, frame: pd.DataFrame) -> np.ndarray:
        warm_score = pd.to_numeric(frame.get("warm_day_score"), errors="coerce").fillna(0.0)
        forecast_anomaly = pd.to_numeric(
            frame.get("forecast_vs_station_month_climo_c"),
            errors="coerce",
        ).fillna(0.0)
        station_heat = pd.to_numeric(
            frame.get("station_heat_risk_score"),
            errors="coerce",
        ).fillna(0.0)
        forecast_level = pd.to_numeric(
            frame.get("forecast_max_temp_c"),
            errors="coerce",
        ).fillna(0.0)

        warm_bonus = warm_score.clip(lower=0.0) * 0.45
        anomaly_bonus = forecast_anomaly.clip(lower=0.0) * 0.08
        level_bonus = ((forecast_level - 27.0).clip(lower=0.0)) * 0.04
        heat_bonus = station_heat.clip(lower=0.0) * 0.08
        weights = 1.0 + warm_bonus + anomaly_bonus + level_bonus + heat_bonus
        return weights.to_numpy(dtype=float)

    def _compose_base_predictions(
        self,
        frame: pd.DataFrame,
        base_predictions: np.ndarray,
    ) -> np.ndarray:
        base_array = np.array(base_predictions, dtype=float)
        if self.model_variant != self.WARM_UPLIFT_VARIANT:
            return base_array
        forecast_max = pd.to_numeric(
            frame.get("forecast_max_temp_c"),
            errors="coerce",
        ).fillna(0.0)
        return forecast_max.to_numpy(dtype=float) + base_array

    def _compose_single_base_prediction(
        self,
        row: Mapping[str, Any],
        base_prediction: float,
    ) -> float:
        if self.model_variant != self.WARM_UPLIFT_VARIANT:
            return float(base_prediction)
        return float(base_prediction + float(row.get("forecast_max_temp_c") or 0.0))

    def _correction_feature_candidates(self) -> list[str]:
        return [
            "forecast_max_temp_c",
            "forecast_mean_temp_c",
            "lead_time_hours",
            "month",
            "forecast_max_minus_recent_last_c",
            "forecast_max_minus_recent_mean_c",
            "forecast_mean_minus_recent_mean_c",
            "forecast_max_minus_first_c",
            "forecast_max_minus_last_c",
            "path_asymmetry_c",
            "lead_time_x_diurnal_spread",
            "lead_time_x_local_gradient",
            "peak_hour_offset_from_15",
            "lead_time_x_peak_hour_offset",
            "historical_station_bias_c",
            "historical_station_lead_bias_c",
            "historical_station_month_bias_c",
            "historical_station_lead_month_bias_c",
            "historical_lead_forecast_bin_bias_c",
            "historical_station_abs_error_c",
            "historical_station_lead_abs_error_c",
            "historical_bias_c",
            "historical_bias_abs_error_c",
            "historical_bias_lookup_level_rank",
            "forecast_max_bias_adjusted_c",
            "recent_obs_gap_c",
            "station_month_climo_uplift_c",
            "warm_day_anomaly_c",
            "warm_station_month_uplift_interaction",
            "warm_peak_loading_interaction",
            "warm_path_asymmetry_interaction",
            "warm_positive_recent_gap_c",
            "warm_positive_gradient_c",
            "peak_loading_ratio",
            "station_heat_risk_score",
            "warm_us_subtropical_flag",
        ]

    def _apply_correction_model(
        self,
        frame: pd.DataFrame,
        *,
        base_predictions: np.ndarray,
        target: np.ndarray,
        fit_model: bool,
    ) -> np.ndarray:
        if self.correction_model_template is None:
            if fit_model:
                self.correction_model = None
                self.correction_feature_columns = []
            return np.array(base_predictions, dtype=float)

        columns = [
            column
            for column in self._correction_feature_candidates()
            if column in frame.columns
        ]
        if fit_model:
            self.correction_feature_columns = columns
        if not columns:
            if fit_model:
                self.correction_model = None
            return np.array(base_predictions, dtype=float)

        correction_frame = frame[columns].copy()
        if fit_model:
            self.correction_model = clone(self.correction_model_template)
            correction_target = target - np.array(base_predictions, dtype=float)
            self.correction_model.fit(correction_frame, correction_target)
        if self.correction_model is None:
            return np.array(base_predictions, dtype=float)
        correction = self.correction_model.predict(correction_frame)
        return np.array(base_predictions, dtype=float) + np.array(correction, dtype=float)

    def _apply_correction_to_row(
        self,
        row: Mapping[str, Any],
        base_mean: float,
    ) -> float:
        if self.correction_model is None or not self.correction_feature_columns:
            return float(base_mean)
        correction_row = {
            column: row.get(column)
            for column in self.correction_feature_columns
        }
        correction_value = float(
            self.correction_model.predict(
                self._prediction_frame_from_row(
                    correction_row,
                    self.correction_feature_columns,
                )
            )[0]
        )
        return float(base_mean + correction_value)

    def _prediction_frame_from_row(
        self,
        row: Mapping[str, Any],
        columns: list[str],
    ) -> pd.DataFrame:
        frame = pd.DataFrame([{column: row.get(column) for column in columns}])
        numeric_columns = [column for column in columns if column in self.numeric_feature_columns]
        categorical_columns = [
            column
            for column in columns
            if column in self.categorical_feature_columns
        ]
        for column in numeric_columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
        for column in categorical_columns:
            frame[column] = frame[column].fillna("__missing__").astype(str)
        return frame

    def _predict_mean_frame(self, frame: pd.DataFrame) -> np.ndarray:
        if self.regressor is None:
            raise RuntimeError("BucketProbabilityModel must be fit or loaded before prediction")
        base_predictions = self._compose_base_predictions(
            frame,
            self.regressor.predict(frame[self.feature_columns]),
        )
        return self._apply_correction_model(
            frame,
            base_predictions=np.array(base_predictions, dtype=float),
            target=np.zeros(len(frame), dtype=float),
            fit_model=False,
        )

    def _predict_std(self, row: Mapping[str, Any]) -> float:
        base_std = float(self.residual_model.predict_std(row))
        uncertainty_proxy = max(
            float(row.get("historical_bias_abs_error_c") or 0.0),
            float(row.get("historical_station_lead_abs_error_c") or 0.0),
        )
        if self.model_variant == self.BIAS_CORRECTED_VARIANT:
            if uncertainty_proxy <= 0.0:
                return base_std
            return float(max(base_std, min(uncertainty_proxy * 0.75, base_std * 3.0)))
        if self.model_variant == self.WARM_UPLIFT_VARIANT:
            warm_scale = max(1.0, 1.0 + (float(row.get("warm_day_score") or 0.0) * 0.12))
            uplift_proxy = max(
                float(row.get("warm_uplift_proxy_c") or 0.0),
                float(row.get("station_month_climo_uplift_c") or 0.0),
            )
            adjusted = max(base_std * warm_scale, uncertainty_proxy * 0.70, uplift_proxy * 0.35)
            return float(max(base_std, min(adjusted, base_std * 3.5)))
        return base_std

    def _ensure_compatibility(self) -> None:
        if not hasattr(self, "model_variant"):
            self.model_variant = self.BASELINE_VARIANT
        self.model_variant = self._normalize_model_variant(self.model_variant)
        if not hasattr(self, "base_feature_columns"):
            self.base_feature_columns = list(getattr(self, "feature_columns", []))
        if not hasattr(self, "feature_builder"):
            self.feature_builder = (
                None
                if self.model_variant == self.BASELINE_VARIANT
                else CalibrationFeatureBuilder()
            )
        if not hasattr(self, "correction_model_template"):
            self.correction_model_template = (
                None
                if self.model_variant in {
                    self.BASELINE_VARIANT,
                    self.WARM_UPLIFT_VARIANT,
                }
                else Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(strategy="constant", fill_value=0.0),
                        ),
                        ("scaler", StandardScaler()),
                        ("model", Ridge(alpha=1.0)),
                    ]
                )
            )
        if not hasattr(self, "correction_model"):
            self.correction_model = None
        if not hasattr(self, "correction_feature_columns"):
            self.correction_feature_columns = []

    def _calibration_quality_flag(
        self,
        *,
        residual_info: Mapping[str, Any],
        overall_oos: Mapping[str, Any],
        station_metrics: Mapping[str, Any],
        regime_metrics: Mapping[str, Any],
        station_trust: Mapping[str, Any],
        regime_trust: Mapping[str, Any],
    ) -> str:
        if int(residual_info.get("station_history_count", 0)) == 0:
            return "unseen_station"
        if not overall_oos or overall_oos.get("rows") in {None, 0}:
            return "limited_out_of_sample_history"
        if regime_trust.get("status") == "trusted":
            return "trusted"
        regime_reason = str(regime_trust.get("reason") or "")
        if regime_reason in {"low_coverage", "insufficient_dates"}:
            return "thin_station_lead_history"
        if regime_reason in {
            "high_below_threshold_rate",
            "high_rmse",
            "high_residual_variance",
            "poor_bucket_metrics",
        }:
            return "weak_out_of_sample_regime"
        if bool(residual_info.get("below_minimum_history_threshold")):
            if int(residual_info.get("station_lead_history_count", 0)) < int(
                self.trust_config["min_station_lead_history"]
            ):
                return "thin_station_lead_history"
            return "coarse_uncertainty_fallback"
        if station_trust.get("status") == "weak":
            station_reason = str(station_trust.get("reason") or "")
            if station_reason in {
                "high_below_threshold_rate",
                "high_rmse",
                "high_residual_variance",
                "poor_bucket_metrics",
            }:
                return "weak_station_out_of_sample"
        station_rows = station_metrics.get("rows")
        if station_rows is not None and int(station_rows) < int(
            self.trust_config["min_station_history"]
        ):
            return "limited_out_of_sample_history"
        regime_rows = regime_metrics.get("rows")
        if regime_rows is not None and int(regime_rows) < int(
            self.trust_config["min_station_lead_history"]
        ):
            return "thin_station_lead_history"
        overall_rmse = overall_oos.get("rmse")
        station_rmse = station_metrics.get("rmse")
        if (
            overall_rmse is not None
            and station_rmse is not None
            and float(overall_rmse) > 0.0
            and float(station_rmse)
            > float(overall_rmse) * float(self.trust_config["trusted_regime_max_rmse_multiplier"])
        ):
            return "weak_out_of_sample_rmse"
        return "trusted"

    def _model_confidence_flag(
        self,
        *,
        residual_info: Mapping[str, Any],
        calibration_quality_flag: str,
    ) -> str:
        std = float(residual_info.get("std", self.residual_model.global_std))
        if calibration_quality_flag in {
            "unseen_station",
            "thin_station_lead_history",
            "limited_out_of_sample_history",
            "weak_out_of_sample_rmse",
            "weak_out_of_sample_regime",
            "weak_station_out_of_sample",
        }:
            return "low"
        if calibration_quality_flag == "coarse_uncertainty_fallback":
            return "medium"
        if std <= float(self.trust_config["high_confidence_std_c"]):
            return "high"
        if std <= float(self.trust_config["medium_confidence_std_c"]):
            return "medium"
        return "low"

    @staticmethod
    def _group_metrics_lookup(
        metrics_by_group: Mapping[str, Any],
        key: Any,
    ) -> dict[str, Any]:
        if key is None:
            return {}
        return dict(metrics_by_group.get(str(key), {}))

    @staticmethod
    def _trust_summary_entry(
        trust_summary: Mapping[str, Any],
        *,
        trusted_key: str,
        weak_key: str,
        group_key: Any,
    ) -> dict[str, Any]:
        if group_key is None:
            return {"status": "unknown", "group": None}
        group_name = str(group_key)
        for item in trust_summary.get(trusted_key, []):
            if str(item.get("group")) == group_name:
                return {
                    **item,
                    "status": "trusted",
                }
        for item in trust_summary.get(weak_key, []):
            if str(item.get("group")) == group_name:
                return {
                    **item,
                    "status": "weak",
                }
        return {"status": "unknown", "group": group_name}

    def _trust_limitation_class(
        self,
        *,
        regime_trust: Mapping[str, Any],
        station_trust: Mapping[str, Any],
        regime_metrics: Mapping[str, Any],
    ) -> str:
        if regime_trust.get("status") == "trusted":
            return "trusted"
        regime_reason = str(regime_trust.get("reason") or "")
        if regime_reason in {
            "high_below_threshold_rate",
            "high_rmse",
            "high_residual_variance",
            "poor_bucket_metrics",
        }:
            return "quality_limited"
        if regime_reason in {"low_coverage", "insufficient_dates"}:
            if self._regime_quality_limited(regime_metrics):
                return "mixed"
            return "low_coverage_limited"
        if station_trust.get("status") == "weak":
            station_reason = str(station_trust.get("reason") or "")
            if station_reason in {
                "high_below_threshold_rate",
                "high_rmse",
                "high_residual_variance",
                "poor_bucket_metrics",
            }:
                return "quality_limited"
        if self._regime_quality_limited(regime_metrics):
            return "quality_limited"
        return "low_coverage_limited"

    def _regime_quality_limited(self, regime_metrics: Mapping[str, Any]) -> bool:
        rows = regime_metrics.get("rows")
        if rows is not None and int(rows) < int(self.trust_config["min_station_lead_history"]):
            return False
        checks = [
            (
                regime_metrics.get("below_threshold_rate"),
                self.trust_config["trusted_regime_max_below_threshold_rate"],
            ),
            (
                regime_metrics.get("rmse"),
                self.trust_config["trusted_regime_max_rmse_c"],
            ),
            (
                regime_metrics.get("residual_std"),
                self.trust_config["trusted_regime_max_residual_std_c"],
            ),
            (
                regime_metrics.get("bucket_log_loss"),
                self.trust_config["trusted_regime_max_bucket_log_loss"],
            ),
            (
                regime_metrics.get("bucket_brier_score"),
                self.trust_config["trusted_regime_max_bucket_brier_score"],
            ),
        ]
        for value, limit in checks:
            if value is None:
                continue
            if float(value) > float(limit):
                return True
        return False

    def _build_coverage_summary(self, frame: pd.DataFrame) -> dict[str, dict[str, int]]:
        working = self._with_season(frame)
        return {
            "by_station": self._value_counts(working, "station_code"),
            "by_city": self._value_counts(working, "city"),
            "by_month": self._value_counts(working, "month"),
            "by_season": self._value_counts(working, "season"),
            "by_lead_time_bucket": self._value_counts(working, "lead_time_bucket"),
        }

    @staticmethod
    def _value_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
        if column not in frame.columns:
            return {}
        series = frame[column].dropna()
        if series.empty:
            return {}
        return {
            str(key): int(value)
            for key, value in series.astype(str).value_counts().sort_index().items()
        }

    def _bucket_probability(
        self,
        distribution: ContinuousDistribution,
        bucket: TemperatureBucket,
        rounding: RoundingSpec | None,
    ) -> float:
        lower, upper, _, _ = bucket.effective_bounds(rounding)
        if distribution.family == DistributionFamily.NORMAL:
            return self._normal_interval_prob(distribution.mean, distribution.std, lower, upper)
        if distribution.family == DistributionFamily.SKEW_NORMAL:
            shape = distribution.skew or 0.0
            dist = skewnorm(shape, loc=distribution.mean, scale=max(distribution.std, 1e-6))
            return float(
                dist.cdf(np.inf if upper is None else upper)
                - dist.cdf(-np.inf if lower is None else lower)
            )
        sample_values = distribution.mean + np.array(distribution.residual_samples, dtype=float)
        if lower is not None:
            mask = sample_values >= lower
        else:
            mask = np.ones_like(sample_values, dtype=bool)
        if upper is not None:
            mask &= sample_values < upper if not bucket.upper_inclusive else sample_values <= upper
        return float(np.mean(mask))

    @staticmethod
    def _normal_interval_prob(
        mean: float,
        std: float,
        lower: float | None,
        upper: float | None,
    ) -> float:
        lower_cdf = 0.0 if lower is None else float(norm.cdf(lower, loc=mean, scale=std))
        upper_cdf = 1.0 if upper is None else float(norm.cdf(upper, loc=mean, scale=std))
        return max(0.0, upper_cdf - lower_cdf)

    def _bucket_probability_metrics(
        self,
        frame: pd.DataFrame,
        *,
        target_column: str,
        bucket_metadata_column: str,
        rounding_metadata_column: str,
    ) -> dict[str, Any]:
        probability_rows: list[dict[str, float]] = []
        realized_labels: list[str] = []
        by_lead_bucket: defaultdict[str, dict[str, list[Any]]] = defaultdict(
            lambda: {"probability_rows": [], "realized_labels": []}
        )

        for row in frame.to_dict(orient="records"):
            bucket_payload = row.get(bucket_metadata_column)
            if not isinstance(bucket_payload, list) or not bucket_payload:
                continue
            buckets = [
                TemperatureBucket.model_validate(item)
                for item in bucket_payload
                if isinstance(item, dict)
            ]
            if not buckets:
                continue
            rounding = None
            rounding_payload = row.get(rounding_metadata_column)
            if isinstance(rounding_payload, dict):
                rounding = RoundingSpec.model_validate(rounding_payload)
            realized_label = self._realized_label(
                buckets=buckets,
                realized_temperature_c=float(row[target_column]),
                rounding=rounding,
            )
            if realized_label is None:
                continue
            distribution = self.predict_distribution(row)
            probabilities = self.bucket_probabilities(
                distribution,
                buckets,
                rounding=rounding,
            )
            probability_rows.append(probabilities)
            realized_labels.append(realized_label)
            lead_bucket = str(row.get("lead_time_bucket", "unknown"))
            by_lead_bucket[lead_bucket]["probability_rows"].append(probabilities)
            by_lead_bucket[lead_bucket]["realized_labels"].append(realized_label)

        overall_metrics = self.evaluate_bucket_predictions(probability_rows, realized_labels)
        overall_metrics["count"] = len(probability_rows)
        overall_metrics["by_lead_time_bucket"] = {
            lead_bucket: self.evaluate_bucket_predictions(
                group["probability_rows"],
                group["realized_labels"],
            )
            for lead_bucket, group in sorted(by_lead_bucket.items())
        }
        return overall_metrics

    def _coerce_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        working = frame.copy()
        if "lead_time_bucket" not in working.columns and "lead_time_hours" in working.columns:
            working["lead_time_bucket"] = working["lead_time_hours"].map(
                self._lead_time_bucket_label
            )
        if "month" not in working.columns and "target_date" in working.columns:
            working["month"] = pd.to_datetime(working["target_date"]).dt.month.astype(float)
        return working

    def _coerce_feature_row(self, features: Mapping[str, Any]) -> dict[str, Any]:
        row = dict(features)
        if "lead_time_bucket" not in row and "lead_time_hours" in row:
            row["lead_time_bucket"] = self._lead_time_bucket_label(row["lead_time_hours"])
        if "month" not in row and "target_date" in row:
            target_date = pd.to_datetime(row["target_date"]).date()
            row["month"] = float(target_date.month)
        return row

    @staticmethod
    def _resolve_categorical_columns(
        frame: pd.DataFrame,
        feature_columns: list[str],
        explicit_categorical: list[str] | None,
    ) -> list[str]:
        auto_categorical = [
            column
            for column in ("station_code", "lead_time_bucket")
            if column in frame.columns
        ]
        requested = explicit_categorical or []
        combined = requested + auto_categorical
        seen: set[str] = set()
        ordered: list[str] = []
        for column in combined:
            if column not in frame.columns or column in seen:
                continue
            ordered.append(column)
            seen.add(column)
        for column in feature_columns:
            if column in frame.columns and pd.api.types.is_object_dtype(frame[column]):
                if column not in seen:
                    ordered.append(column)
                    seen.add(column)
        return ordered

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
    def _point_metrics(
        actual: np.ndarray,
        predicted: np.ndarray,
        residuals: np.ndarray,
    ) -> dict[str, float | int]:
        residual_std = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0
        return {
            "rows": len(actual),
            "rmse": float(sqrt(mean_squared_error(actual, predicted))),
            "mae": float(mean_absolute_error(actual, predicted)),
            "residual_mean": float(np.mean(residuals)),
            "residual_std": residual_std,
        }

    def _group_point_metrics(
        self,
        frame: pd.DataFrame,
        predictions: np.ndarray,
        residuals: np.ndarray,
        *,
        target_column: str,
        group_column: str,
    ) -> dict[str, dict[str, float | int]]:
        if group_column not in frame.columns:
            return {}
        grouped_frame = frame.assign(_prediction=predictions, _residual=residuals)
        grouped = grouped_frame.groupby(group_column, dropna=False)
        metrics: dict[str, dict[str, float | int]] = {}
        for group_name, group in grouped:
            if pd.isna(group_name):
                continue
            group_y = group[target_column].astype(float).to_numpy(dtype=float)
            group_pred = group["_prediction"].astype(float).to_numpy(dtype=float)
            group_residuals = group["_residual"].astype(float).to_numpy(dtype=float)
            metrics[str(group_name)] = self._point_metrics(
                group_y,
                group_pred,
                group_residuals,
            )
        return metrics

    @staticmethod
    def _probability_band_table(
        probability_rows: list[dict[str, float]],
        realized_labels: list[str],
        *,
        n_bins: int = 10,
    ) -> list[dict[str, float | int | str]]:
        flattened: list[tuple[float, int]] = []
        for row, realized_label in zip(probability_rows, realized_labels, strict=False):
            for label, probability in row.items():
                flattened.append((float(probability), 1 if label == realized_label else 0))
        if not flattened:
            return []
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        results: list[dict[str, float | int | str]] = []
        for lower, upper in pairwise(bins):
            if upper >= 1.0:
                in_bin = [
                    item
                    for item in flattened
                    if lower <= item[0] <= upper
                ]
            else:
                in_bin = [
                    item
                    for item in flattened
                    if lower <= item[0] < upper
                ]
            if not in_bin:
                continue
            probabilities = [item[0] for item in in_bin]
            outcomes = [item[1] for item in in_bin]
            results.append(
                {
                    "band": f"{lower:.1f}-{upper:.1f}",
                    "count": len(in_bin),
                    "mean_predicted_probability": float(np.mean(probabilities)),
                    "observed_frequency": float(np.mean(outcomes)),
                }
            )
        return results

    @staticmethod
    def _realized_label(
        *,
        buckets: list[TemperatureBucket],
        realized_temperature_c: float,
        rounding: RoundingSpec | None,
    ) -> str | None:
        for bucket in buckets:
            observed_value = from_celsius(realized_temperature_c, bucket.unit)
            if bucket.contains(observed_value, rounding):
                return bucket.display_label
        return None

    @staticmethod
    def _with_season(frame: pd.DataFrame) -> pd.DataFrame:
        working = frame.copy()
        if "month" not in working.columns:
            return working
        working["season"] = working["month"].map(BucketProbabilityModel._season_label)
        return working

    @staticmethod
    def _season_label(month_value: Any) -> str:
        month = int(float(month_value))
        if month in {12, 1, 2}:
            return "DJF"
        if month in {3, 4, 5}:
            return "MAM"
        if month in {6, 7, 8}:
            return "JJA"
        return "SON"

    @staticmethod
    def _entropy(probabilities: list[float]) -> float:
        safe = np.array([max(float(value), 1e-12) for value in probabilities], dtype=float)
        return float(-np.sum(safe * np.log(safe)))

    @staticmethod
    def _normalize_trust_config(config: Mapping[str, Any]) -> dict[str, float | int]:
        defaults: dict[str, float | int] = {
            "min_station_history": 6,
            "min_station_lead_history": 4,
            "min_station_month_lead_history": 2,
            "min_lead_time_history": 20,
            "min_month_history": 20,
            "high_confidence_std_c": 1.5,
            "medium_confidence_std_c": 2.5,
            "trusted_station_min_unique_dates": 8,
            "trusted_regime_min_unique_dates": 6,
            "trusted_regime_max_rmse_multiplier": 1.25,
            "trusted_station_max_rmse_c": 6.0,
            "trusted_regime_max_rmse_c": 3.0,
            "trusted_station_max_residual_std_c": 5.0,
            "trusted_regime_max_residual_std_c": 2.5,
            "trusted_station_max_bucket_log_loss": 1.60,
            "trusted_regime_max_bucket_log_loss": 1.45,
            "trusted_station_max_bucket_brier_score": 0.75,
            "trusted_regime_max_bucket_brier_score": 0.65,
            "trusted_regime_max_below_threshold_rate": 0.45,
        }
        normalized = dict(defaults)
        for key, value in config.items():
            if key not in normalized:
                continue
            if isinstance(defaults[key], int):
                normalized[key] = int(value)
            else:
                normalized[key] = float(value)
        return normalized
