"""Walk-forward calibration evaluation and trust diagnostics."""

from __future__ import annotations

import json
from collections.abc import Callable
from math import isfinite
from typing import Any

import numpy as np
import pandas as pd

from weather_polymarket_bot.config import CalibrationRuntimeConfig
from weather_polymarket_bot.domain.models import RoundingSpec, TemperatureBucket
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)


class CalibrationEvaluationService:
    """Run time-based calibration evaluation and summarize trust diagnostics."""

    def __init__(self, calibration_config: CalibrationRuntimeConfig) -> None:
        self.calibration_config = calibration_config

    def walk_forward_evaluate(
        self,
        frame: pd.DataFrame,
        *,
        feature_columns: list[str],
        categorical_feature_columns: list[str] | None = None,
        model_factory: Callable[[], BucketProbabilityModel] | None = None,
    ) -> tuple[dict[str, Any], pd.DataFrame, dict[str, pd.DataFrame]]:
        working = self._prepare_frame(frame)
        if working.empty:
            return self._insufficient_history_report(
                status="no_rows",
                available_rows=0,
                available_target_dates=0,
            ), pd.DataFrame(), {}

        unique_dates = sorted(pd.to_datetime(working["target_date"]).dt.date.unique())
        if len(unique_dates) <= self.calibration_config.min_walk_forward_train_dates:
            return self._insufficient_history_report(
                status="insufficient_unique_dates",
                available_rows=len(working),
                available_target_dates=len(unique_dates),
            ), pd.DataFrame(), {}

        records: list[dict[str, Any]] = []
        folds: list[dict[str, Any]] = []
        test_dates_per_fold = max(1, self.calibration_config.walk_forward_test_dates)
        step_dates = max(1, self.calibration_config.walk_forward_step_dates)
        trust_config = self._trust_config()

        for index in range(
            self.calibration_config.min_walk_forward_train_dates,
            len(unique_dates),
            step_dates,
        ):
            test_dates = unique_dates[index : index + test_dates_per_fold]
            if not test_dates:
                break
            train_dates = unique_dates[:index]
            train_frame = working[working["target_date"].isin(train_dates)].copy()
            test_frame = working[working["target_date"].isin(test_dates)].copy()
            if train_frame.empty or test_frame.empty:
                continue
            model = (
                model_factory()
                if model_factory is not None
                else BucketProbabilityModel(trust_config=trust_config)
            )
            model.fit(
                train_frame,
                feature_columns=feature_columns,
                target_column="realized_max_temperature_c",
                categorical_feature_columns=categorical_feature_columns,
                trust_config=trust_config,
            )
            fold_predictions = self._score_frame(
                model,
                test_frame,
                fold_index=len(folds),
            )
            if fold_predictions.empty:
                continue
            records.extend(fold_predictions.to_dict(orient="records"))
            fold_summary = self._prediction_metrics(fold_predictions)
            fold_summary.update(
                {
                    "fold_index": len(folds),
                    "train_start_date": train_dates[0].isoformat(),
                    "train_end_date": train_dates[-1].isoformat(),
                    "test_start_date": test_dates[0].isoformat(),
                    "test_end_date": test_dates[-1].isoformat(),
                    "train_rows": len(train_frame),
                    "test_rows": len(test_frame),
                }
            )
            folds.append(fold_summary)

        predictions = pd.DataFrame.from_records(records)
        if predictions.empty:
            return {}, predictions, {}

        grouped_frames = self._grouped_frames(predictions)
        report = {
            "mode": "walk_forward",
            "status": "ok",
            "minimum_history_thresholds": self.calibration_config.model_dump(mode="json"),
            "fold_count": len(folds),
            "overall": self._prediction_metrics(predictions),
            "folds": folds,
            "by_station": self._group_summary_map(grouped_frames["by_station"]),
            "by_city": self._group_summary_map(grouped_frames["by_city"]),
            "by_month": self._group_summary_map(grouped_frames["by_month"]),
            "by_season": self._group_summary_map(grouped_frames["by_season"]),
            "by_lead_time_bucket": self._group_summary_map(grouped_frames["by_lead_time_bucket"]),
            "by_realized_outcome": self._group_summary_map(grouped_frames["by_realized_outcome"]),
            "by_coverage_band": self._group_summary_map(grouped_frames["by_coverage_band"]),
            "by_station_lead_time_bucket": self._group_summary_map(
                grouped_frames["by_station_lead_time_bucket"]
            ),
            "confidence_vs_error": self._group_summary_map(grouped_frames["confidence_vs_error"]),
            "backtest_style_edge_analysis": self._group_summary_map(
                grouped_frames["edge_analysis"]
            ),
            "trust_summary": self._trust_summary(predictions, grouped_frames),
            "sample_predictions": predictions.head(5).to_dict(orient="records"),
        }
        return report, predictions, grouped_frames

    def summarize_predictions(
        self,
        predictions: pd.DataFrame,
        *,
        mode: str,
    ) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
        if predictions.empty:
            return self._insufficient_history_report(
                status="no_rows",
                available_rows=0,
                available_target_dates=0,
            ), {}
        grouped_frames = self._grouped_frames(predictions)
        report = {
            "mode": mode,
            "status": "ok",
            "minimum_history_thresholds": self.calibration_config.model_dump(mode="json"),
            "fold_count": int(
                pd.to_numeric(
                    predictions.get("fold_index"),
                    errors="coerce",
                ).dropna().nunique()
            ),
            "overall": self._prediction_metrics(predictions),
            "by_station": self._group_summary_map(grouped_frames["by_station"]),
            "by_city": self._group_summary_map(grouped_frames["by_city"]),
            "by_month": self._group_summary_map(grouped_frames["by_month"]),
            "by_season": self._group_summary_map(grouped_frames["by_season"]),
            "by_lead_time_bucket": self._group_summary_map(grouped_frames["by_lead_time_bucket"]),
            "by_realized_outcome": self._group_summary_map(grouped_frames["by_realized_outcome"]),
            "by_coverage_band": self._group_summary_map(grouped_frames["by_coverage_band"]),
            "by_station_lead_time_bucket": self._group_summary_map(
                grouped_frames["by_station_lead_time_bucket"]
            ),
            "confidence_vs_error": self._group_summary_map(grouped_frames["confidence_vs_error"]),
            "backtest_style_edge_analysis": self._group_summary_map(
                grouped_frames["edge_analysis"]
            ),
            "trust_summary": self._trust_summary(predictions, grouped_frames),
            "sample_predictions": predictions.head(5).to_dict(orient="records"),
        }
        return report, grouped_frames

    def _insufficient_history_report(
        self,
        *,
        status: str,
        available_rows: int,
        available_target_dates: int,
    ) -> dict[str, Any]:
        return {
            "mode": "walk_forward",
            "status": status,
            "minimum_history_thresholds": self.calibration_config.model_dump(mode="json"),
            "fold_count": 0,
            "overall": {
                "rows": 0,
                "rmse": None,
                "mae": None,
                "residual_mean": None,
                "residual_std": None,
                "bucket_probability_metrics": {},
            },
            "available_training_rows": available_rows,
            "available_target_dates": available_target_dates,
            "trust_summary": {
                "trusted_stations": [],
                "weak_stations": [],
                "trusted_station_lead_regimes": [],
                "weak_station_lead_regimes": [],
            },
        }

    def _score_frame(
        self,
        model: BucketProbabilityModel,
        frame: pd.DataFrame,
        *,
        fold_index: int,
    ) -> pd.DataFrame:
        records: list[dict[str, Any]] = []
        for row in frame.to_dict(orient="records"):
            records.append(self._score_row(model, row, fold_index=fold_index))
        return pd.DataFrame.from_records(records)

    def _score_row(
        self,
        model: BucketProbabilityModel,
        row: dict[str, Any],
        *,
        fold_index: int,
    ) -> dict[str, Any]:
        feature_row = model._prepare_feature_row(row)
        warm_day_anomaly = float(feature_row.get("warm_day_anomaly_c") or 0.0)
        forecast_max_temp_c = float(row.get("forecast_max_temp_c") or 0.0)
        warm_day_score = float(
            feature_row.get("warm_day_score")
            or self._fallback_warm_day_score(
                forecast_max_temp_c=forecast_max_temp_c,
                warm_day_anomaly_c=warm_day_anomaly,
            )
        )
        warm_day_band = str(
            feature_row.get("warm_day_band")
            or self._fallback_warm_day_band(
                forecast_max_temp_c=forecast_max_temp_c,
                warm_day_anomaly_c=warm_day_anomaly,
            )
        )
        distribution = model.predict_distribution(row)
        regime = model.inspect_regime(row)
        actual_value = float(row["realized_max_temperature_c"])
        month = int(float(row.get("month", pd.to_datetime(row["target_date"]).month)))
        probabilities: dict[str, float] = {}
        realized_label: str | None = None
        top_label: str | None = None
        top_probability: float | None = None
        realized_probability: float | None = None
        bucket_count = 0
        entropy = None
        sharpness = None
        confidence_edge_cents = None
        top_margin_cents = None
        hit_top_outcome = None
        per_row_brier = None
        per_row_log_loss = None
        bucket_position = None

        bucket_payload = row.get("bucket_metadata")
        rounding_payload = row.get("rounding_metadata")
        if isinstance(bucket_payload, list) and bucket_payload:
            buckets = [
                TemperatureBucket.model_validate(item)
                for item in bucket_payload
                if isinstance(item, dict)
            ]
            rounding = (
                RoundingSpec.model_validate(rounding_payload)
                if isinstance(rounding_payload, dict)
                else None
            )
            if buckets:
                probabilities = model.bucket_probabilities(
                    distribution,
                    buckets,
                    rounding=rounding,
                )
                realized_label = model._realized_label(
                    buckets=buckets,
                    realized_temperature_c=actual_value,
                    rounding=rounding,
                )
                if realized_label is not None:
                    sorted_probs = sorted(
                        probabilities.items(),
                        key=lambda item: item[1],
                        reverse=True,
                    )
                    top_label, top_probability = sorted_probs[0]
                    second_probability = sorted_probs[1][1] if len(sorted_probs) > 1 else 0.0
                    realized_probability = probabilities.get(realized_label)
                    bucket_count = len(probabilities)
                    entropy = model._entropy(list(probabilities.values()))
                    max_entropy = np.log(bucket_count) if bucket_count > 1 else 1.0
                    sharpness = (
                        1.0 - (entropy / max_entropy)
                        if max_entropy > 0.0
                        else 0.0
                    )
                    uniform_probability = 1.0 / max(bucket_count, 1)
                    confidence_edge_cents = max(
                        0.0,
                        (top_probability - uniform_probability) * 100.0,
                    )
                    top_margin_cents = max(0.0, (top_probability - second_probability) * 100.0)
                    hit_top_outcome = top_label == realized_label
                    one_hot = np.array(
                        [1.0 if label == realized_label else 0.0 for label in probabilities],
                        dtype=float,
                    )
                    prob_vector = np.array(list(probabilities.values()), dtype=float)
                    per_row_brier = float(np.sum((prob_vector - one_hot) ** 2))
                    per_row_log_loss = float(-np.log(max(realized_probability or 0.0, 1e-12)))
                    bucket_position = self._bucket_position(buckets, realized_label)

        return {
            "fold_index": fold_index,
            "target_date": pd.to_datetime(row["target_date"]).date().isoformat(),
            "forecast_init_time": pd.to_datetime(row["forecast_init_time"]).isoformat(),
            "station_code": str(row.get("station_code") or ""),
            "city": str(row.get("city") or ""),
            "month": month,
            "season": model._season_label(month),
            "lead_time_bucket": str(row.get("lead_time_bucket") or ""),
            "station_lead_time_bucket": (
                f"{row.get('station_code') or ''}|{row.get('lead_time_bucket') or ''}"
            ),
            "forecast_source": str(row.get("forecast_source") or ""),
            "model_variant": model.model_variant,
            "probability_mode": model.mode_name,
            "lead_time_hours": float(row.get("lead_time_hours") or 0.0),
            "forecast_max_temp_c": forecast_max_temp_c,
            "forecast_mean_temp_c": float(row.get("forecast_mean_temp_c") or 0.0),
            "forecast_min_temp_c": float(row.get("forecast_min_temp_c") or 0.0),
            "forecast_first_temp_c": float(row.get("forecast_first_temp_c") or 0.0),
            "forecast_last_temp_c": float(row.get("forecast_last_temp_c") or 0.0),
            "recent_obs_last_c": float(row.get("recent_obs_last_c") or 0.0),
            "recent_obs_3day_mean_c": float(row.get("recent_obs_3day_mean_c") or 0.0),
            "peak_hour_local": float(row.get("peak_hour_local") or 0.0),
            "local_gradient_c": float(row.get("local_gradient_c") or 0.0),
            "diurnal_spread_c": float(row.get("diurnal_spread_c") or 0.0),
            "warm_day_score": warm_day_score,
            "warm_day_band": warm_day_band,
            "warm_day_anomaly_c": warm_day_anomaly,
            "station_region_group": str(feature_row.get("station_region_group") or "unknown"),
            "station_climate_band": str(feature_row.get("station_climate_band") or "unknown"),
            "station_country": str(feature_row.get("station_country") or "UNKNOWN"),
            "station_subd": str(feature_row.get("station_subd") or "UNKNOWN"),
            "station_lat": float(feature_row.get("station_lat") or 0.0),
            "station_lon": float(feature_row.get("station_lon") or 0.0),
            "station_elevation_m": float(feature_row.get("station_elevation_m") or 0.0),
            "station_month_climo_uplift_c": float(
                feature_row.get("station_month_climo_uplift_c") or 0.0
            ),
            "warm_uplift_proxy_c": float(feature_row.get("warm_uplift_proxy_c") or 0.0),
            "historical_station_lead_bias_c": float(
                feature_row.get("historical_station_lead_bias_c") or 0.0
            ),
            "predicted_mean_c": float(distribution.mean),
            "predicted_std_c": float(distribution.std),
            "actual_max_c": actual_value,
            "error_c": float(actual_value - distribution.mean),
            "abs_error_c": float(abs(actual_value - distribution.mean)),
            "squared_error_c": float((actual_value - distribution.mean) ** 2),
            "coverage_count": int(regime["coverage_count"]),
            "station_history_count": int(regime["station_history_count"]),
            "station_lead_history_count": int(regime["station_lead_history_count"]),
            "station_month_lead_history_count": int(regime["station_month_lead_history_count"]),
            "below_minimum_history_threshold": bool(
                regime["below_minimum_history_threshold"]
            ),
            "uncertainty_fallback_level": str(regime["selected_level"]),
            "calibration_quality_flag": str(regime["calibration_quality_flag"]),
            "model_confidence_flag": str(regime["model_confidence_flag"]),
            "coverage_band": self._coverage_band(int(regime["coverage_count"])),
            "realized_outcome_label": realized_label,
            "bucket_position": bucket_position,
            "top_outcome_label": top_label,
            "top_probability": top_probability,
            "realized_outcome_probability": realized_probability,
            "bucket_count": bucket_count,
            "entropy": entropy,
            "sharpness": sharpness,
            "brier_score_row": per_row_brier,
            "log_loss_row": per_row_log_loss,
            "confidence_edge_cents": confidence_edge_cents,
            "top_margin_cents": top_margin_cents,
            "hit_top_outcome": hit_top_outcome,
            "probabilities_json": json.dumps(probabilities, sort_keys=True),
        }

    @staticmethod
    def _fallback_warm_day_score(
        *,
        forecast_max_temp_c: float,
        warm_day_anomaly_c: float,
    ) -> float:
        return max(0.0, warm_day_anomaly_c) / 4.0 + max(0.0, forecast_max_temp_c - 27.0) / 8.0

    @staticmethod
    def _fallback_warm_day_band(
        *,
        forecast_max_temp_c: float,
        warm_day_anomaly_c: float,
    ) -> str:
        if warm_day_anomaly_c >= 6.0 or forecast_max_temp_c >= 33.0:
            return "extreme_hot"
        if warm_day_anomaly_c >= 3.0 or forecast_max_temp_c >= 28.0:
            return "hot"
        if warm_day_anomaly_c >= 1.0 or forecast_max_temp_c >= 24.0:
            return "warm"
        return "baseline"

    def _prediction_metrics(self, frame: pd.DataFrame) -> dict[str, Any]:
        if frame.empty:
            return {}
        actual = frame["actual_max_c"].astype(float).to_numpy(dtype=float)
        predicted = frame["predicted_mean_c"].astype(float).to_numpy(dtype=float)
        residuals = frame["error_c"].astype(float).to_numpy(dtype=float)
        helper_model = BucketProbabilityModel()
        probability_rows, realized_labels = self._bucket_probability_rows(frame)
        bucket_metrics = helper_model.evaluate_bucket_predictions(probability_rows, realized_labels)
        unique_target_dates = (
            int(pd.to_datetime(frame["target_date"]).nunique())
            if "target_date" in frame.columns
            else 0
        )
        return {
            "rows": len(frame),
            "unique_target_dates": unique_target_dates,
            "rmse": float(np.sqrt(np.mean((predicted - actual) ** 2))),
            "mae": float(np.mean(np.abs(predicted - actual))),
            "residual_mean": float(np.mean(residuals)),
            "residual_std": float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0,
            "average_predicted_std_c": float(frame["predicted_std_c"].astype(float).mean()),
            "average_entropy": self._safe_mean(frame.get("entropy")),
            "average_sharpness": self._safe_mean(frame.get("sharpness")),
            "top_outcome_hit_rate": self._safe_mean(frame.get("hit_top_outcome")),
            "below_threshold_rate": self._safe_mean(frame.get("below_minimum_history_threshold")),
            "coverage_count_mean": self._safe_mean(frame.get("coverage_count")),
            "coverage_count_median": self._safe_median(frame.get("coverage_count")),
            "confidence_vs_error": self._confidence_error_summary(frame),
            "bucket_brier_score": bucket_metrics.get("brier_score"),
            "bucket_log_loss": bucket_metrics.get("log_loss"),
            "bucket_average_entropy": bucket_metrics.get("average_entropy"),
            "bucket_average_sharpness": bucket_metrics.get("average_sharpness"),
            "bucket_probability_metrics": bucket_metrics,
        }

    def _grouped_frames(self, predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
        return {
            "by_station": self._summarize_by_group(predictions, "station_code"),
            "by_city": self._summarize_by_group(predictions, "city"),
            "by_month": self._summarize_by_group(predictions, "month"),
            "by_season": self._summarize_by_group(predictions, "season"),
            "by_lead_time_bucket": self._summarize_by_group(predictions, "lead_time_bucket"),
            "by_realized_outcome": self._summarize_by_group(
                predictions[predictions["realized_outcome_label"].notna()].copy(),
                "realized_outcome_label",
            ),
            "by_coverage_band": self._summarize_by_group(predictions, "coverage_band"),
            "by_station_lead_time_bucket": self._summarize_by_group(
                predictions,
                "station_lead_time_bucket",
            ),
            "confidence_vs_error": self._confidence_vs_error_table(predictions),
            "edge_analysis": self._edge_analysis(predictions),
        }

    def _summarize_by_group(
        self,
        frame: pd.DataFrame,
        group_column: str,
    ) -> pd.DataFrame:
        if frame.empty or group_column not in frame.columns:
            return pd.DataFrame()
        rows: list[dict[str, Any]] = []
        for group_value, group_frame in frame.groupby(group_column, dropna=False):
            if pd.isna(group_value):
                continue
            metrics = self._prediction_metrics(group_frame.copy())
            rows.append(
                {
                    "group": str(group_value),
                    **metrics,
                }
            )
        result = pd.DataFrame.from_records(rows)
        if result.empty:
            return result
        return result.sort_values(by=["rows", "group"], ascending=[False, True]).reset_index(
            drop=True
        )

    @staticmethod
    def _group_summary_map(frame: pd.DataFrame) -> dict[str, Any]:
        if frame.empty:
            return {}
        result: dict[str, Any] = {}
        for row in frame.to_dict(orient="records"):
            group = str(row.pop("group"))
            result[group] = row
        return result

    def _trust_summary(
        self,
        predictions: pd.DataFrame,
        grouped_frames: dict[str, pd.DataFrame],
    ) -> dict[str, Any]:
        overall_rmse = float(self._prediction_metrics(predictions).get("rmse", 0.0) or 0.0)
        trusted_stations, weak_stations = self._trust_partition(
            grouped_frames["by_station"],
            overall_rmse=overall_rmse,
            level="station",
        )
        trusted_regimes, weak_regimes = self._trust_partition(
            grouped_frames["by_station_lead_time_bucket"],
            overall_rmse=overall_rmse,
            level="regime",
        )
        return {
            "trusted_stations": trusted_stations,
            "weak_stations": weak_stations,
            "trusted_station_lead_regimes": trusted_regimes,
            "weak_station_lead_regimes": weak_regimes,
        }

    def _trust_partition(
        self,
        frame: pd.DataFrame,
        *,
        overall_rmse: float,
        level: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        trusted: list[dict[str, Any]] = []
        weak: list[dict[str, Any]] = []
        if frame.empty:
            return trusted, weak
        is_regime = level == "regime"
        min_rows = (
            self.calibration_config.min_station_lead_history
            if is_regime
            else self.calibration_config.min_station_history
        )
        min_unique_dates = (
            self.calibration_config.trusted_regime_min_unique_dates
            if is_regime
            else self.calibration_config.trusted_station_min_unique_dates
        )
        absolute_rmse_limit = (
            self.calibration_config.trusted_regime_max_rmse_c
            if is_regime
            else self.calibration_config.trusted_station_max_rmse_c
        )
        residual_std_limit = (
            self.calibration_config.trusted_regime_max_residual_std_c
            if is_regime
            else self.calibration_config.trusted_station_max_residual_std_c
        )
        bucket_log_loss_limit = (
            self.calibration_config.trusted_regime_max_bucket_log_loss
            if is_regime
            else self.calibration_config.trusted_station_max_bucket_log_loss
        )
        bucket_brier_limit = (
            self.calibration_config.trusted_regime_max_bucket_brier_score
            if is_regime
            else self.calibration_config.trusted_station_max_bucket_brier_score
        )
        rmse_limit = absolute_rmse_limit
        scaled_limit = overall_rmse * self.calibration_config.trusted_regime_max_rmse_multiplier
        if overall_rmse > 0.0:
            rmse_limit = min(rmse_limit, scaled_limit)
        for row in frame.to_dict(orient="records"):
            rows = int(row.get("rows", 0) or 0)
            unique_target_dates = int(row.get("unique_target_dates", 0) or 0)
            reason = self._weak_reason(
                row,
                min_rows=min_rows,
                min_unique_dates=min_unique_dates,
                rmse_limit=rmse_limit,
                residual_std_limit=residual_std_limit,
                bucket_log_loss_limit=bucket_log_loss_limit,
                bucket_brier_limit=bucket_brier_limit,
            )
            payload = {
                "group": row["group"],
                "rows": rows,
                "unique_target_dates": unique_target_dates,
                "rmse": row.get("rmse"),
                "residual_std": row.get("residual_std"),
                "below_threshold_rate": row.get("below_threshold_rate"),
                "bucket_log_loss": row.get("bucket_log_loss"),
                "bucket_brier_score": row.get("bucket_brier_score"),
                "rows_needed_for_trust": max(0, min_rows - rows),
                "unique_dates_needed_for_trust": max(0, min_unique_dates - unique_target_dates),
            }
            if reason is None:
                trusted.append(payload)
            else:
                payload["reason"] = reason
                weak.append(payload)
        return trusted, weak

    def _confidence_vs_error_table(self, predictions: pd.DataFrame) -> pd.DataFrame:
        return self._summarize_by_group(predictions, "model_confidence_flag")

    def _edge_analysis(self, predictions: pd.DataFrame) -> pd.DataFrame:
        if predictions.empty:
            return pd.DataFrame()
        working = predictions.copy()
        working["edge_band"] = working["confidence_edge_cents"].apply(self._edge_band)
        return self._summarize_by_group(working, "edge_band")

    def _confidence_error_summary(self, frame: pd.DataFrame) -> dict[str, Any]:
        if frame.empty:
            return {}
        groups: dict[str, dict[str, Any]] = {}
        for flag, group in frame.groupby("model_confidence_flag", dropna=False):
            if pd.isna(flag):
                continue
            groups[str(flag)] = {
                "rows": len(group),
                "mean_abs_error_c": float(group["abs_error_c"].astype(float).mean()),
                "mean_predicted_std_c": float(group["predicted_std_c"].astype(float).mean()),
            }
        return groups

    @staticmethod
    def _bucket_probability_rows(frame: pd.DataFrame) -> tuple[list[dict[str, float]], list[str]]:
        probability_rows: list[dict[str, float]] = []
        realized_labels: list[str] = []
        for row in frame.to_dict(orient="records"):
            realized_label = row.get("realized_outcome_label")
            probabilities_payload = row.get("probabilities_json")
            if not realized_label or not probabilities_payload:
                continue
            payload = json.loads(probabilities_payload)
            probability_rows.append({str(key): float(value) for key, value in payload.items()})
            realized_labels.append(str(realized_label))
        return probability_rows, realized_labels

    @staticmethod
    def _prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
        working = frame.copy()
        if "realized_max_temperature_c" in working.columns:
            working = working[working["realized_max_temperature_c"].notna()].copy()
        working["target_date"] = pd.to_datetime(working["target_date"]).dt.date
        if "month" not in working.columns:
            working["month"] = pd.to_datetime(working["target_date"]).map(
                lambda item: float(item.month)
            )
        return working.sort_values(
            ["target_date", "station_code", "forecast_init_time"]
        ).reset_index(
            drop=True,
        )

    def _trust_config(self) -> dict[str, Any]:
        return {
            "min_station_history": self.calibration_config.min_station_history,
            "min_station_lead_history": self.calibration_config.min_station_lead_history,
            "min_station_month_lead_history": (
                self.calibration_config.min_station_month_lead_history
            ),
            "min_lead_time_history": self.calibration_config.min_lead_time_history,
            "min_month_history": self.calibration_config.min_month_history,
            "high_confidence_std_c": self.calibration_config.high_confidence_std_c,
            "medium_confidence_std_c": self.calibration_config.medium_confidence_std_c,
            "trusted_station_min_unique_dates": (
                self.calibration_config.trusted_station_min_unique_dates
            ),
            "trusted_regime_min_unique_dates": (
                self.calibration_config.trusted_regime_min_unique_dates
            ),
            "trusted_regime_max_rmse_multiplier": (
                self.calibration_config.trusted_regime_max_rmse_multiplier
            ),
            "trusted_station_max_rmse_c": self.calibration_config.trusted_station_max_rmse_c,
            "trusted_regime_max_rmse_c": self.calibration_config.trusted_regime_max_rmse_c,
            "trusted_station_max_residual_std_c": (
                self.calibration_config.trusted_station_max_residual_std_c
            ),
            "trusted_regime_max_residual_std_c": (
                self.calibration_config.trusted_regime_max_residual_std_c
            ),
            "trusted_station_max_bucket_log_loss": (
                self.calibration_config.trusted_station_max_bucket_log_loss
            ),
            "trusted_regime_max_bucket_log_loss": (
                self.calibration_config.trusted_regime_max_bucket_log_loss
            ),
            "trusted_station_max_bucket_brier_score": (
                self.calibration_config.trusted_station_max_bucket_brier_score
            ),
            "trusted_regime_max_bucket_brier_score": (
                self.calibration_config.trusted_regime_max_bucket_brier_score
            ),
            "trusted_regime_max_below_threshold_rate": (
                self.calibration_config.trusted_regime_max_below_threshold_rate
            ),
        }

    @staticmethod
    def _coverage_band(value: int) -> str:
        if value < 5:
            return "lt_5"
        if value < 10:
            return "5_9"
        if value < 20:
            return "10_19"
        return "20_plus"

    @staticmethod
    def _edge_band(value: float | None) -> str:
        if value is None or not isfinite(float(value)):
            return "unknown"
        edge = float(value)
        if edge < 1.0:
            return "0_1c"
        if edge < 2.0:
            return "1_2c"
        if edge < 4.0:
            return "2_4c"
        return "4c_plus"

    @staticmethod
    def _bucket_position(buckets: list[TemperatureBucket], realized_label: str) -> str | None:
        for index, bucket in enumerate(buckets):
            if bucket.display_label != realized_label:
                continue
            if index == 0:
                return "lower_tail"
            if index == len(buckets) - 1:
                return "upper_tail"
            return "interior"
        return None

    @staticmethod
    def _safe_mean(series: pd.Series | None) -> float | None:
        if series is None:
            return None
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if numeric.empty:
            return None
        return float(numeric.mean())

    @staticmethod
    def _safe_median(series: pd.Series | None) -> float | None:
        if series is None:
            return None
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if numeric.empty:
            return None
        return float(numeric.median())

    def _weak_reason(
        self,
        row: dict[str, Any],
        *,
        min_rows: int,
        min_unique_dates: int,
        rmse_limit: float,
        residual_std_limit: float,
        bucket_log_loss_limit: float,
        bucket_brier_limit: float,
    ) -> str | None:
        rows = int(row.get("rows", 0) or 0)
        if rows < min_rows:
            return "low_coverage"
        unique_target_dates = int(row.get("unique_target_dates", 0) or 0)
        if unique_target_dates < min_unique_dates:
            return "insufficient_dates"
        below_threshold_rate = float(row.get("below_threshold_rate", 0.0) or 0.0)
        if below_threshold_rate > self.calibration_config.trusted_regime_max_below_threshold_rate:
            return "high_below_threshold_rate"
        rmse = row.get("rmse")
        if rmse is not None and rmse_limit > 0.0 and float(rmse) > rmse_limit:
            return "high_rmse"
        residual_std = row.get("residual_std")
        if (
            residual_std is not None
            and residual_std_limit > 0.0
            and float(residual_std) > residual_std_limit
        ):
            return "high_residual_variance"
        bucket_log_loss = row.get("bucket_log_loss")
        bucket_brier_score = row.get("bucket_brier_score")
        if (
            bucket_log_loss is not None
            and bucket_log_loss_limit > 0.0
            and float(bucket_log_loss) > bucket_log_loss_limit
        ):
            return "poor_bucket_metrics"
        if (
            bucket_brier_score is not None
            and bucket_brier_limit > 0.0
            and float(bucket_brier_score) > bucket_brier_limit
        ):
            return "poor_bucket_metrics"
        return None
