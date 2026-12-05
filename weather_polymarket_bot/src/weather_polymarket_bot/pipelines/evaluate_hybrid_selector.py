"""Fit and evaluate a guarded hybrid selector."""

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
from weather_polymarket_bot.pipelines import fit_calibration
from weather_polymarket_bot.services.hybrid_selector_service import (
    HybridSelectorService,
)


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    artifact_path: str | None = None,
    report_path: str | None = None,
    summary_dir: str | None = None,
    priority_regimes: list[str] | None = None,
    guard_stations: list[str] | None = None,
    min_rmse_improvement_c: float = 5.0,
    min_mae_improvement_c: float = 5.0,
    min_abs_bias_improvement_c: float = 5.0,
    min_validation_rows: int = 6,
) -> dict[str, Any]:
    frame = fit_calibration.build_training_data(settings, runtime_config)
    if frame.empty:
        return {}

    init_db(settings)
    with session_scope(settings) as session:
        artifacts = HybridSelectorService(
            settings=settings,
            runtime_config=runtime_config,
            forecast_repository=ForecastRepository(session),
            observation_repository=ObservationRepository(session),
            training_repository=TrainingRepository(session),
        ).build_selector(
            frame,
            feature_columns=fit_calibration.select_feature_columns(frame),
            categorical_feature_columns=["station_code", "lead_time_bucket"],
            priority_regimes=priority_regimes,
            guard_stations=guard_stations,
            min_rmse_improvement_c=min_rmse_improvement_c,
            min_mae_improvement_c=min_mae_improvement_c,
            min_abs_bias_improvement_c=min_abs_bias_improvement_c,
            min_validation_rows=min_validation_rows,
        )

    resolved_report_path = (
        Path(report_path)
        if report_path
        else settings.resolved_model_artifact_dir / "guarded_hybrid_selector_report.json"
    )
    resolved_summary_dir = (
        Path(summary_dir)
        if summary_dir
        else settings.resolved_model_artifact_dir / "guarded_hybrid_selector"
    )
    resolved_report_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_summary_dir.mkdir(parents=True, exist_ok=True)
    resolved_report_path.write_text(json.dumps(artifacts.report, indent=2), encoding="utf-8")

    if artifact_path:
        artifacts.selector.save(artifact_path)

    for name, frame in artifacts.tables.items():
        if frame.empty:
            continue
        frame.to_csv(resolved_summary_dir / f"{name}.csv", index=False)
    (resolved_summary_dir / "comparison_report.json").write_text(
        json.dumps(artifacts.comparison_report, indent=2),
        encoding="utf-8",
    )
    return artifacts.report
