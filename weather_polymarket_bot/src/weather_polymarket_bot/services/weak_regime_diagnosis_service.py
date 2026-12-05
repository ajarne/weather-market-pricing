"""Detailed weak-regime diagnostics to separate data problems from model problems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from weather_polymarket_bot.config import AppSettings, CalibrationRuntimeConfig
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    ObservationRepository,
    TrainingRepository,
)
from weather_polymarket_bot.services.regime_coverage_service import RegimeCoverageService
from weather_polymarket_bot.services.training_integrity import filter_active_forecast_source

_COVERAGE_REASONS = {"low_coverage", "insufficient_dates"}
_QUALITY_REASONS = {
    "high_below_threshold_rate",
    "high_rmse",
    "high_residual_variance",
    "poor_bucket_metrics",
}


@dataclass(slots=True)
class WeakRegimeDiagnosisArtifacts:
    """Weak-regime diagnosis report plus tabular exports."""

    report: dict[str, Any]
    tables: dict[str, pd.DataFrame]


class WeakRegimeDiagnosisService:
    """Diagnose which weak regimes need more data versus better features/models."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        calibration_config: CalibrationRuntimeConfig,
        forecast_repository: ForecastRepository,
        observation_repository: ObservationRepository,
        training_repository: TrainingRepository,
    ) -> None:
        self.settings = settings
        self.calibration_config = calibration_config
        self.forecast_repository = forecast_repository
        self.observation_repository = observation_repository
        self.training_repository = training_repository

    def build_report(
        self,
        *,
        evaluation_report: dict[str, Any],
        predictions_frame: pd.DataFrame,
        station_codes: list[str] | None = None,
    ) -> WeakRegimeDiagnosisArtifacts:
        regime_artifacts = RegimeCoverageService(
            settings=self.settings,
            calibration_config=self.calibration_config,
            forecast_repository=self.forecast_repository,
            observation_repository=self.observation_repository,
            training_repository=self.training_repository,
        ).build_report(
            evaluation_report=evaluation_report,
            station_codes=station_codes,
        )
        regime_status = regime_artifacts.tables.get("regime_status", pd.DataFrame()).copy()
        if regime_status.empty:
            return WeakRegimeDiagnosisArtifacts(
                report={
                    "status": "no_regime_rows",
                    "priority_station_codes": sorted(
                        {code.strip().upper() for code in station_codes or [] if code.strip()}
                    ),
                    "weak_regimes": [],
                    "likely_data_only_regimes": [],
                    "unlikely_without_model_changes": [],
                    "mixed_regimes": [],
                },
                tables={"weak_regimes": pd.DataFrame()},
            )

        merged = self._merged_predictions(predictions_frame, station_codes=station_codes)
        weak_regimes = regime_status[regime_status["trust_status"] != "trusted"].copy()
        if weak_regimes.empty:
            empty = pd.DataFrame()
            return WeakRegimeDiagnosisArtifacts(
                report={
                    "status": "no_weak_regimes",
                    "summary": {
                        "weak_regime_count": 0,
                        "low_coverage_limited_count": 0,
                        "quality_limited_count": 0,
                        "mixed_count": 0,
                    },
                    "weak_regimes": [],
                    "likely_data_only_regimes": [],
                    "unlikely_without_model_changes": [],
                    "mixed_regimes": [],
                },
                tables={"weak_regimes": empty},
            )

        diagnosis_rows = [
            self._diagnose_regime(row, merged)
            for row in weak_regimes.to_dict(orient="records")
        ]
        diagnosis_frame = pd.DataFrame.from_records(diagnosis_rows)
        if diagnosis_frame.empty:
            diagnosis_frame = pd.DataFrame(
                columns=["regime_key", "station_code", "lead_time_bucket", "limitation_class"]
            )

        low_coverage_limited = diagnosis_frame[
            diagnosis_frame["limitation_class"] == "low_coverage_limited"
        ].sort_values(
            [
                "rows_needed_for_trust",
                "unique_dates_needed_for_trust",
                "missing_realized_rows",
                "joined_rows",
            ],
            ascending=[True, True, False, False],
        ).reset_index(drop=True)
        quality_limited = diagnosis_frame[
            diagnosis_frame["limitation_class"] == "quality_limited"
        ].sort_values(
            ["quality_gap_score", "rmse", "residual_std"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
        mixed = diagnosis_frame[
            diagnosis_frame["limitation_class"] == "mixed"
        ].sort_values(
            ["quality_gap_score", "data_gap_score", "rmse"],
            ascending=[False, True, False],
        ).reset_index(drop=True)
        closest_to_trusted = diagnosis_frame.sort_values(
            [
                "rows_needed_for_trust",
                "unique_dates_needed_for_trust",
                "quality_gap_score",
                "rmse",
            ],
            ascending=[True, True, True, True],
        ).reset_index(drop=True)

        report = {
            "status": "ok",
            "priority_station_codes": sorted(
                {code.strip().upper() for code in station_codes or [] if code.strip()}
            ),
            "summary": {
                "weak_regime_count": int(diagnosis_frame.shape[0]),
                "low_coverage_limited_count": int(low_coverage_limited.shape[0]),
                "quality_limited_count": int(quality_limited.shape[0]),
                "mixed_count": int(mixed.shape[0]),
            },
            "weak_regimes": diagnosis_frame.head(50).to_dict(orient="records"),
            "likely_data_only_regimes": low_coverage_limited.head(25).to_dict(orient="records"),
            "unlikely_without_model_changes": quality_limited.head(25).to_dict(
                orient="records"
            ),
            "mixed_regimes": mixed.head(25).to_dict(orient="records"),
            "closest_to_trusted": closest_to_trusted.head(25).to_dict(orient="records"),
        }
        tables = {
            "weak_regimes": diagnosis_frame,
            "likely_data_only_regimes": low_coverage_limited,
            "unlikely_without_model_changes": quality_limited,
            "mixed_regimes": mixed,
            "closest_to_trusted": closest_to_trusted,
        }
        return WeakRegimeDiagnosisArtifacts(report=report, tables=tables)

    def _merged_predictions(
        self,
        predictions_frame: pd.DataFrame,
        *,
        station_codes: list[str] | None,
    ) -> pd.DataFrame:
        predictions = predictions_frame.copy()
        if predictions.empty:
            return predictions
        predictions["station_code"] = predictions["station_code"].astype(str).str.upper()
        predictions["lead_time_bucket"] = predictions["lead_time_bucket"].astype(str)
        predictions["target_date"] = pd.to_datetime(predictions["target_date"]).dt.date
        predictions["forecast_init_time"] = pd.to_datetime(
            predictions["forecast_init_time"],
            utc=True,
            errors="coerce",
        )
        training_frame = self.training_repository.training_frame(realized_only=True)
        training_frame = filter_active_forecast_source(training_frame, self.settings)
        if training_frame.empty:
            return predictions
        training_frame = training_frame.copy()
        training_frame["station_code"] = training_frame["station_code"].astype(str).str.upper()
        training_frame["lead_time_bucket"] = training_frame["lead_time_bucket"].astype(str)
        training_frame["target_date"] = pd.to_datetime(training_frame["target_date"]).dt.date
        training_frame["forecast_init_time"] = pd.to_datetime(
            training_frame["forecast_init_time"],
            utc=True,
            errors="coerce",
        )
        if station_codes:
            requested = {code.strip().upper() for code in station_codes if code.strip()}
            predictions = predictions[predictions["station_code"].isin(requested)].copy()
            training_frame = training_frame[training_frame["station_code"].isin(requested)].copy()
        join_columns = [
            "station_code",
            "target_date",
            "forecast_init_time",
            "lead_time_bucket",
            "forecast_source",
        ]
        additional_columns = [
            column
            for column in (
                "lead_time_hours",
                "forecast_max_temp_c",
                "peak_hour_local",
                "month",
                "forecast_source_version",
            )
            if column in training_frame.columns and column not in predictions.columns
        ]
        return predictions.merge(
            training_frame[join_columns + additional_columns],
            on=join_columns,
            how="left",
        )

    def _diagnose_regime(
        self,
        regime_row: dict[str, Any],
        merged_predictions: pd.DataFrame,
    ) -> dict[str, Any]:
        regime_key = str(regime_row.get("regime_key") or "")
        station_code = str(regime_row.get("station_code") or "")
        lead_time_bucket = str(regime_row.get("lead_time_bucket") or "")
        rows = merged_predictions[
            (merged_predictions["station_code"] == station_code)
            & (merged_predictions["lead_time_bucket"] == lead_time_bucket)
        ].copy()
        limitation_class = self._limitation_class(
            trust_failure_reason=regime_row.get("trust_failure_reason"),
            quality_limited=bool(regime_row.get("quality_limited", False)),
        )
        diagnostics = self._feature_diagnostics(rows)
        rmse = self._optional_float(regime_row.get("rmse"))
        residual_std = self._optional_float(regime_row.get("residual_std"))
        bucket_log_loss = self._optional_float(regime_row.get("bucket_log_loss"))
        bucket_brier_score = self._optional_float(regime_row.get("bucket_brier_score"))
        below_threshold_rate = self._optional_float(regime_row.get("below_threshold_rate"))
        quality_gap_score = self._quality_gap_score(
            rmse=rmse,
            residual_std=residual_std,
            bucket_log_loss=bucket_log_loss,
            bucket_brier_score=bucket_brier_score,
            below_threshold_rate=below_threshold_rate,
        )
        rows_needed_for_trust = int(
            regime_row.get("rows_needed_for_min_station_lead_history", 0) or 0
        )
        unique_dates_needed_for_trust = int(
            regime_row.get("dates_needed_for_regime_trust", 0) or 0
        )
        return {
            "regime_key": regime_key,
            "station_code": station_code,
            "station_city": str(regime_row.get("station_city") or ""),
            "lead_time_bucket": lead_time_bucket,
            "trust_status": str(regime_row.get("trust_status") or "weak"),
            "dominant_trust_failure_reason": regime_row.get("trust_failure_reason"),
            "limitation_class": limitation_class,
            "joined_rows": int(regime_row.get("joined_rows", 0) or 0),
            "joined_unique_target_dates": int(
                regime_row.get("joined_unique_target_dates", 0) or 0
            ),
            "walk_forward_rows": int(regime_row.get("walk_forward_rows", 0) or 0),
            "walk_forward_unique_target_dates": int(
                regime_row.get("walk_forward_unique_target_dates", 0) or 0
            ),
            "missing_realized_rows": int(regime_row.get("missing_realized_rows", 0) or 0),
            "rows_needed_for_trust": rows_needed_for_trust,
            "unique_dates_needed_for_trust": unique_dates_needed_for_trust,
            "data_gap_score": (rows_needed_for_trust * 10) + unique_dates_needed_for_trust,
            "rmse": rmse,
            "mae": self._optional_float(regime_row.get("mae")),
            "residual_bias_c": diagnostics["residual_bias_c"],
            "residual_std": residual_std,
            "bucket_brier_score": bucket_brier_score,
            "bucket_log_loss": bucket_log_loss,
            "below_threshold_rate": below_threshold_rate,
            "quality_gap_score": quality_gap_score,
            **diagnostics,
        }

    def _feature_diagnostics(self, frame: pd.DataFrame) -> dict[str, Any]:
        if frame.empty:
            return {
                "prediction_rows": 0,
                "prediction_unique_target_dates": 0,
                "lead_time_signal": "no_rows",
                "lead_time_abs_error_corr": None,
                "month_signal": "no_rows",
                "month_mae_spread_c": None,
                "season_signal": "no_rows",
                "season_mae_spread_c": None,
                "station_bias_signal": "no_rows",
                "residual_bias_c": None,
                "station_bias_c": None,
                "intraday_max_timing_signal": "no_rows",
                "peak_hour_abs_error_corr": None,
                "peak_hour_mae_spread_c": None,
                "forecast_source_signal": "no_rows",
                "forecast_source_mae_spread_c": None,
                "forecast_source_count": 0,
                "forecast_max_bias_c": None,
                "dominant_diagnostic_signal": "no_rows",
            }

        working = frame.copy()
        numeric_columns = [
            "lead_time_hours",
            "abs_error_c",
            "error_c",
            "month",
            "peak_hour_local",
            "forecast_max_temp_c",
            "actual_max_c",
        ]
        for column in numeric_columns:
            if column in working.columns:
                working[column] = pd.to_numeric(working[column], errors="coerce")
        working["target_date"] = pd.to_datetime(working["target_date"]).dt.date
        working["season"] = working["season"].astype(str)
        working["forecast_source"] = working["forecast_source"].astype(str)

        lead_corr = self._safe_corr(working, "lead_time_hours", "abs_error_c")
        peak_corr = self._safe_corr(working, "peak_hour_local", "abs_error_c")
        month_spread = self._group_mae_spread(working, "month")
        season_spread = self._group_mae_spread(working, "season")
        source_spread = self._group_mae_spread(working, "forecast_source")
        residual_bias = self._series_mean(working.get("error_c"))
        forecast_max_bias = None
        if {"actual_max_c", "forecast_max_temp_c"}.issubset(working.columns):
            forecast_max_bias = self._series_mean(
                working["actual_max_c"] - working["forecast_max_temp_c"]
            )
        peak_spread = self._peak_hour_mae_spread(working)

        signal_strengths = {
            "lead_time": self._corr_signal(lead_corr),
            "month": self._spread_signal(month_spread),
            "season": self._spread_signal(season_spread),
            "station_bias": self._bias_signal(residual_bias),
            "intraday_max_timing": self._corr_signal(peak_corr, fallback_spread=peak_spread),
            "forecast_source": self._source_signal(
                source_spread,
                source_count=int(working["forecast_source"].nunique()),
            ),
        }
        dominant_signal = max(
            signal_strengths.items(),
            key=lambda item: self._signal_rank(item[1]),
        )[0]

        return {
            "prediction_rows": int(working.shape[0]),
            "prediction_unique_target_dates": int(working["target_date"].nunique()),
            "lead_time_signal": signal_strengths["lead_time"],
            "lead_time_abs_error_corr": lead_corr,
            "month_signal": signal_strengths["month"],
            "month_mae_spread_c": month_spread,
            "season_signal": signal_strengths["season"],
            "season_mae_spread_c": season_spread,
            "station_bias_signal": signal_strengths["station_bias"],
            "residual_bias_c": residual_bias,
            "station_bias_c": residual_bias,
            "intraday_max_timing_signal": signal_strengths["intraday_max_timing"],
            "peak_hour_abs_error_corr": peak_corr,
            "peak_hour_mae_spread_c": peak_spread,
            "forecast_source_signal": signal_strengths["forecast_source"],
            "forecast_source_mae_spread_c": source_spread,
            "forecast_source_count": int(working["forecast_source"].nunique()),
            "forecast_max_bias_c": forecast_max_bias,
            "dominant_diagnostic_signal": dominant_signal,
        }

    def _quality_gap_score(
        self,
        *,
        rmse: float | None,
        residual_std: float | None,
        bucket_log_loss: float | None,
        bucket_brier_score: float | None,
        below_threshold_rate: float | None,
    ) -> float:
        score = 0.0
        score += self._limit_exceedance(
            rmse,
            self.calibration_config.trusted_regime_max_rmse_c,
        )
        score += self._limit_exceedance(
            residual_std,
            self.calibration_config.trusted_regime_max_residual_std_c,
        )
        score += self._limit_exceedance(
            bucket_log_loss,
            self.calibration_config.trusted_regime_max_bucket_log_loss,
        )
        score += self._limit_exceedance(
            bucket_brier_score,
            self.calibration_config.trusted_regime_max_bucket_brier_score,
        )
        score += self._limit_exceedance(
            below_threshold_rate,
            self.calibration_config.trusted_regime_max_below_threshold_rate,
        )
        return float(score)

    @staticmethod
    def _limitation_class(
        *,
        trust_failure_reason: object,
        quality_limited: bool,
    ) -> str:
        reason = str(trust_failure_reason or "")
        if reason in _COVERAGE_REASONS and quality_limited:
            return "mixed"
        if reason in _COVERAGE_REASONS:
            return "low_coverage_limited"
        if reason in _QUALITY_REASONS or quality_limited:
            return "quality_limited"
        return "quality_limited"

    @staticmethod
    def _safe_corr(frame: pd.DataFrame, left: str, right: str) -> float | None:
        if left not in frame.columns or right not in frame.columns:
            return None
        subset = frame[[left, right]].dropna()
        if subset.empty or subset[left].nunique() < 2 or subset[right].nunique() < 2:
            return None
        return float(subset[left].corr(subset[right]))

    @staticmethod
    def _group_mae_spread(frame: pd.DataFrame, group_column: str) -> float | None:
        if group_column not in frame.columns or "abs_error_c" not in frame.columns:
            return None
        subset = frame[[group_column, "abs_error_c"]].dropna()
        if subset.empty or subset[group_column].nunique() < 2:
            return None
        grouped = subset.groupby(group_column)["abs_error_c"].mean()
        return float(grouped.max() - grouped.min())

    def _peak_hour_mae_spread(self, frame: pd.DataFrame) -> float | None:
        if "peak_hour_local" not in frame.columns or "abs_error_c" not in frame.columns:
            return None
        subset = frame[["peak_hour_local", "abs_error_c"]].dropna()
        if subset.empty:
            return None
        bins = pd.cut(
            subset["peak_hour_local"],
            bins=[-1, 9, 14, 24],
            labels=["morning", "midday", "late_day"],
        )
        if bins.nunique(dropna=True) < 2:
            return None
        grouped = subset.assign(peak_band=bins).groupby(
            "peak_band",
            observed=False,
        )["abs_error_c"].mean()
        if grouped.empty:
            return None
        return float(grouped.max() - grouped.min())

    @staticmethod
    def _series_mean(series: pd.Series | None) -> float | None:
        if series is None:
            return None
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if numeric.empty:
            return None
        return float(numeric.mean())

    @staticmethod
    def _corr_signal(value: float | None, *, fallback_spread: float | None = None) -> str:
        if value is None:
            if fallback_spread is None:
                return "insufficient_variation"
            return WeakRegimeDiagnosisService._spread_signal(fallback_spread)
        magnitude = abs(value)
        if magnitude >= 0.45:
            return "strong"
        if magnitude >= 0.25:
            return "moderate"
        return "weak"

    @staticmethod
    def _spread_signal(value: float | None) -> str:
        if value is None:
            return "insufficient_variation"
        magnitude = abs(value)
        if magnitude >= 2.0:
            return "strong"
        if magnitude >= 1.0:
            return "moderate"
        return "weak"

    @staticmethod
    def _bias_signal(value: float | None) -> str:
        if value is None:
            return "insufficient_variation"
        magnitude = abs(value)
        if magnitude >= 2.0:
            return "strong"
        if magnitude >= 1.0:
            return "moderate"
        return "weak"

    @staticmethod
    def _source_signal(value: float | None, *, source_count: int) -> str:
        if source_count <= 1:
            return "single_source"
        return WeakRegimeDiagnosisService._spread_signal(value)

    @staticmethod
    def _signal_rank(value: str) -> int:
        order = {
            "no_rows": 0,
            "insufficient_variation": 1,
            "single_source": 1,
            "weak": 2,
            "moderate": 3,
            "strong": 4,
        }
        return order.get(value, 0)

    @staticmethod
    def _limit_exceedance(value: float | None, limit: float) -> float:
        if value is None or limit <= 0:
            return 0.0
        ratio = float(value) / float(limit)
        return max(0.0, ratio - 1.0)

    @staticmethod
    def _optional_float(value: object) -> float | None:
        if value is None:
            return None
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        if np.isnan(numeric):
            return None
        return numeric
