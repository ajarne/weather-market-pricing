"""Pipeline entry point for weak-regime diagnosis reports."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    ObservationRepository,
    TrainingRepository,
)
from weather_polymarket_bot.services.weak_regime_diagnosis_service import (
    WeakRegimeDiagnosisService,
)


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    evaluation_report_path: str | None = None,
    predictions_path: str | None = None,
    report_path: str | None = None,
    summary_dir: str | None = None,
    station_codes: list[str] | None = None,
) -> dict[str, object]:
    resolved_evaluation_report_path = (
        Path(evaluation_report_path)
        if evaluation_report_path
        else settings.resolved_model_artifact_dir / "current_walk_forward_report.json"
    )
    resolved_predictions_path = (
        Path(predictions_path)
        if predictions_path
        else settings.resolved_model_artifact_dir / "current_walk_forward_predictions.csv"
    )
    if not resolved_evaluation_report_path.exists():
        raise FileNotFoundError(
            f"Evaluation report not found at {resolved_evaluation_report_path}"
        )
    if not resolved_predictions_path.exists():
        raise FileNotFoundError(
            f"Prediction CSV not found at {resolved_predictions_path}"
        )
    evaluation_report = json.loads(
        resolved_evaluation_report_path.read_text(encoding="utf-8")
    )
    predictions_frame = pd.read_csv(resolved_predictions_path)

    init_db(settings)
    with session_scope(settings) as session:
        service = WeakRegimeDiagnosisService(
            settings=settings,
            calibration_config=runtime_config.calibration,
            forecast_repository=ForecastRepository(session),
            observation_repository=ObservationRepository(session),
            training_repository=TrainingRepository(session),
        )
        artifacts = service.build_report(
            evaluation_report=evaluation_report,
            predictions_frame=predictions_frame,
            station_codes=station_codes,
        )

    resolved_report_path = (
        Path(report_path)
        if report_path
        else settings.resolved_model_artifact_dir / "weak_regime_diagnosis_report.json"
    )
    resolved_summary_dir = (
        Path(summary_dir)
        if summary_dir
        else settings.resolved_model_artifact_dir / "weak_regime_diagnosis_summaries"
    )
    resolved_report_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_summary_dir.mkdir(parents=True, exist_ok=True)

    payload = dict(artifacts.report)
    payload["evaluation_report_path"] = str(resolved_evaluation_report_path)
    payload["predictions_path"] = str(resolved_predictions_path)
    resolved_report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for name, frame in artifacts.tables.items():
        if frame.empty:
            continue
        frame.to_csv(resolved_summary_dir / f"{name}.csv", index=False)
    return payload
