"""Pipeline entry point for fitting and evaluating calibration artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)
from weather_polymarket_bot.pipelines import build_training_data as build_training_data_pipeline
from weather_polymarket_bot.services.calibration_evaluation_service import (
    CalibrationEvaluationService,
)
from weather_polymarket_bot.services.training_integrity import filter_active_forecast_source


def build_training_data(settings: AppSettings, runtime_config: RuntimeConfig) -> pd.DataFrame:
    frame, _ = build_training_data_pipeline.run(settings, runtime_config)
    realized_frame = frame[frame["realized_max_temperature_c"].notna()].copy()
    return filter_active_forecast_source(realized_frame, settings)


def select_feature_columns(frame: pd.DataFrame) -> list[str]:
    ignore_columns = {
        "market_group_id",
        "city",
        "target_date",
        "station_timezone",
        "forecast_init_time",
        "forecast_source",
        "forecast_source_version",
        "realized_max_temperature_c",
        "realized_source_name",
        "realized_source_url",
        "realized_retrieval_time",
        "realized_parsing_status",
        "realized_confidence",
        "bucket_metadata",
        "rounding_metadata",
        "settlement_source_url",
    }
    return [
        column
        for column in frame.columns
        if column not in ignore_columns
        and pd.api.types.is_numeric_dtype(frame[column])
    ]


def evaluate(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    model: BucketProbabilityModel | None = None,
    mode: str = "walk_forward",
    report_path: str | None = None,
    predictions_path: str | None = None,
    summary_dir: str | None = None,
    baseline_report_path: str | None = None,
    model_variant: str = BucketProbabilityModel.BASELINE_VARIANT,
) -> dict[str, Any]:
    frame = build_training_data(settings, runtime_config)
    if mode == "in_sample":
        if frame.empty:
            return {}
        resolved_model = model or _load_model(settings)
        if resolved_model is None:
            return {}
        return resolved_model.evaluate_frame(
            frame,
            target_column="realized_max_temperature_c",
        )

    evaluator = CalibrationEvaluationService(runtime_config.calibration)
    report, predictions, grouped_frames = evaluator.walk_forward_evaluate(
        frame,
        feature_columns=select_feature_columns(frame),
        categorical_feature_columns=["station_code", "lead_time_bucket"],
        model_factory=lambda: build_model(runtime_config, model_variant=model_variant),
    )
    if not report:
        return {}
    if baseline_report_path:
        baseline_path = Path(baseline_report_path)
        if baseline_path.exists():
            baseline_report = json.loads(baseline_path.read_text(encoding="utf-8"))
            report["baseline_comparison"] = _compare_evaluation_reports(
                baseline_report,
                report,
                baseline_report_path=baseline_report_path,
            )
    _save_evaluation_outputs(
        settings,
        report=report,
        predictions=predictions,
        grouped_frames=grouped_frames,
        report_path=report_path,
        predictions_path=predictions_path,
        summary_dir=summary_dir,
    )
    return report


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    artifact_path: str | None = None,
    diagnostics_path: str | None = None,
    model_variant: str = BucketProbabilityModel.BASELINE_VARIANT,
) -> tuple[BucketProbabilityModel | None, dict[str, Any]]:
    frame = build_training_data(settings, runtime_config)
    if frame.empty:
        return None, {}

    feature_columns = select_feature_columns(frame)
    model = build_model(runtime_config, model_variant=model_variant)
    model.fit(
        frame,
        feature_columns=feature_columns,
        target_column="realized_max_temperature_c",
        categorical_feature_columns=["station_code", "lead_time_bucket"],
        trust_config=_trust_config(runtime_config),
    )

    walk_forward_report, predictions, grouped_frames = CalibrationEvaluationService(
        runtime_config.calibration
    ).walk_forward_evaluate(
        frame,
        feature_columns=feature_columns,
        categorical_feature_columns=["station_code", "lead_time_bucket"],
        model_factory=lambda: build_model(runtime_config, model_variant=model_variant),
    )
    model.out_of_sample_summary = walk_forward_report

    output_path = (
        Path(artifact_path)
        if artifact_path
        else settings.resolved_model_artifact_dir / "bucket_probability_model.pkl"
    )
    report_path = (
        Path(diagnostics_path)
        if diagnostics_path
        else settings.resolved_model_artifact_dir / "calibration_diagnostics.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(output_path)

    _save_evaluation_outputs(
        settings,
        report=walk_forward_report,
        predictions=predictions,
        grouped_frames=grouped_frames,
    )

    diagnostics = {
        **model.fit_diagnostics,
        "artifact_path": str(output_path),
        "diagnostics_path": str(report_path),
        "model_variant": model_variant,
        "training_rows": len(frame),
        "walk_forward_overall": walk_forward_report.get("overall"),
        "out_of_sample": walk_forward_report,
    }
    report_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    return model, diagnostics


def build_model(
    runtime_config: RuntimeConfig,
    *,
    model_variant: str = BucketProbabilityModel.BASELINE_VARIANT,
) -> BucketProbabilityModel:
    return BucketProbabilityModel(
        trust_config=_trust_config(runtime_config),
        model_variant=model_variant,
    )


def _trust_config(runtime_config: RuntimeConfig) -> dict[str, Any]:
    config = runtime_config.calibration
    return {
        "min_station_history": config.min_station_history,
        "min_station_lead_history": config.min_station_lead_history,
        "min_station_month_lead_history": config.min_station_month_lead_history,
        "min_lead_time_history": config.min_lead_time_history,
        "min_month_history": config.min_month_history,
        "high_confidence_std_c": config.high_confidence_std_c,
        "medium_confidence_std_c": config.medium_confidence_std_c,
        "trusted_station_min_unique_dates": config.trusted_station_min_unique_dates,
        "trusted_regime_min_unique_dates": config.trusted_regime_min_unique_dates,
        "trusted_regime_max_rmse_multiplier": config.trusted_regime_max_rmse_multiplier,
        "trusted_station_max_rmse_c": config.trusted_station_max_rmse_c,
        "trusted_regime_max_rmse_c": config.trusted_regime_max_rmse_c,
        "trusted_station_max_residual_std_c": config.trusted_station_max_residual_std_c,
        "trusted_regime_max_residual_std_c": config.trusted_regime_max_residual_std_c,
        "trusted_station_max_bucket_log_loss": config.trusted_station_max_bucket_log_loss,
        "trusted_regime_max_bucket_log_loss": config.trusted_regime_max_bucket_log_loss,
        "trusted_station_max_bucket_brier_score": (
            config.trusted_station_max_bucket_brier_score
        ),
        "trusted_regime_max_bucket_brier_score": (
            config.trusted_regime_max_bucket_brier_score
        ),
        "trusted_regime_max_below_threshold_rate": (
            config.trusted_regime_max_below_threshold_rate
        ),
    }
def _save_evaluation_outputs(
    settings: AppSettings,
    *,
    report: dict[str, Any],
    predictions: pd.DataFrame,
    grouped_frames: dict[str, pd.DataFrame],
    report_path: str | None = None,
    predictions_path: str | None = None,
    summary_dir: str | None = None,
) -> None:
    if not report:
        return
    resolved_report_path = (
        Path(report_path)
        if report_path
        else settings.resolved_model_artifact_dir / "calibration_walk_forward_report.json"
    )
    resolved_predictions_path = (
        Path(predictions_path)
        if predictions_path
        else settings.resolved_model_artifact_dir / "calibration_walk_forward_predictions.csv"
    )
    resolved_summary_dir = (
        Path(summary_dir)
        if summary_dir
        else settings.resolved_model_artifact_dir / "calibration_walk_forward_summaries"
    )
    resolved_report_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_predictions_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_summary_dir.mkdir(parents=True, exist_ok=True)

    resolved_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not predictions.empty:
        predictions.to_csv(resolved_predictions_path, index=False)
    for name, group_frame in grouped_frames.items():
        if group_frame.empty:
            continue
        group_frame.to_csv(resolved_summary_dir / f"{name}.csv", index=False)


def _load_model(settings: AppSettings) -> BucketProbabilityModel | None:
    artifact_path = settings.resolved_model_artifact_dir / "bucket_probability_model.pkl"
    if not artifact_path.exists():
        return None
    return BucketProbabilityModel.load(artifact_path)


def _compare_evaluation_reports(
    baseline_report: dict[str, Any],
    current_report: dict[str, Any],
    *,
    baseline_report_path: str,
) -> dict[str, Any]:
    baseline_trust = baseline_report.get("trust_summary", {})
    current_trust = current_report.get("trust_summary", {})
    baseline_trusted_stations = {
        str(item.get("group"))
        for item in baseline_trust.get("trusted_stations", [])
        if item.get("group")
    }
    current_trusted_stations = {
        str(item.get("group"))
        for item in current_trust.get("trusted_stations", [])
        if item.get("group")
    }
    baseline_trusted_regimes = {
        str(item.get("group"))
        for item in baseline_trust.get("trusted_station_lead_regimes", [])
        if item.get("group")
    }
    current_trusted_regimes = {
        str(item.get("group"))
        for item in current_trust.get("trusted_station_lead_regimes", [])
        if item.get("group")
    }
    return {
        "baseline_report_path": baseline_report_path,
        "delta_trusted_station_count": len(current_trusted_stations)
        - len(baseline_trusted_stations),
        "delta_trusted_regime_count": len(current_trusted_regimes)
        - len(baseline_trusted_regimes),
        "newly_trusted_stations": sorted(current_trusted_stations - baseline_trusted_stations),
        "newly_trusted_regimes": sorted(current_trusted_regimes - baseline_trusted_regimes),
        "no_longer_trusted_stations": sorted(
            baseline_trusted_stations - current_trusted_stations
        ),
        "no_longer_trusted_regimes": sorted(
            baseline_trusted_regimes - current_trusted_regimes
        ),
    }
