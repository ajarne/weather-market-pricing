"""Compare deterministic calibration model variants on walk-forward performance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    ObservationRepository,
    TrainingRepository,
)
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)
from weather_polymarket_bot.pipelines import fit_calibration
from weather_polymarket_bot.services.model_selection_service import ModelSelectionService


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    report_path: str | None = None,
    summary_dir: str | None = None,
    variants: list[str] | None = None,
    priority_regimes: list[str] | None = None,
    guard_stations: list[str] | None = None,
) -> dict[str, Any]:
    frame = fit_calibration.build_training_data(settings, runtime_config)
    if frame.empty:
        return {}

    init_db(settings)
    with session_scope(settings) as session:
        service = ModelSelectionService(
            settings=settings,
            runtime_config=runtime_config,
            forecast_repository=ForecastRepository(session),
            observation_repository=ObservationRepository(session),
            training_repository=TrainingRepository(session),
        )
        report, artifacts = service.compare_variants(
            frame,
            feature_columns=fit_calibration.select_feature_columns(frame),
            categorical_feature_columns=["station_code", "lead_time_bucket"],
            variants=variants or BucketProbabilityModel.supported_model_variants(),
            priority_regimes=priority_regimes,
            guard_stations=guard_stations,
        )
    if not report:
        return {}
    resolved_report_path = (
        Path(report_path)
        if report_path
        else settings.resolved_model_artifact_dir / "calibration_model_comparison.json"
    )
    resolved_summary_dir = (
        Path(summary_dir)
        if summary_dir
        else settings.resolved_model_artifact_dir / "calibration_model_comparison"
    )
    resolved_report_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_summary_dir.mkdir(parents=True, exist_ok=True)
    resolved_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for variant, artifact in artifacts.items():
        variant_dir = resolved_summary_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        if not artifact.predictions.empty:
            artifact.predictions.to_csv(variant_dir / "walk_forward_predictions.csv", index=False)
        for name, frame in artifact.grouped_frames.items():
            if frame.empty:
                continue
            frame.to_csv(variant_dir / f"{name}.csv", index=False)
        for name, frame in artifact.bias_tables.items():
            if frame.empty:
                continue
            frame.to_csv(variant_dir / f"{name}.csv", index=False)
        for name, frame in artifact.weak_regime_diagnosis.tables.items():
            if frame.empty:
                continue
            frame.to_csv(variant_dir / f"weak_{name}.csv", index=False)
        (variant_dir / "walk_forward_report.json").write_text(
            json.dumps(artifact.walk_forward_report, indent=2),
            encoding="utf-8",
        )
        (variant_dir / "weak_regime_diagnosis.json").write_text(
            json.dumps(artifact.weak_regime_diagnosis.report, indent=2),
            encoding="utf-8",
        )
        (variant_dir / "fit_diagnostics.json").write_text(
            json.dumps(artifact.diagnostics, indent=2),
            encoding="utf-8",
        )
    return report
