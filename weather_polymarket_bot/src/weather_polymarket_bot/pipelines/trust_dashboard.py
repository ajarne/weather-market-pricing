"""Pipeline entry point for the regime trust dashboard."""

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
from weather_polymarket_bot.services.regime_trust_dashboard_service import (
    RegimeTrustDashboardService,
)


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    evaluation_report_path: str | None = None,
    baseline_report_path: str | None = None,
    report_path: str | None = None,
    summary_dir: str | None = None,
) -> dict[str, Any]:
    """Build the full regime trust dashboard and write outputs."""

    resolved_evaluation_path = (
        Path(evaluation_report_path)
        if evaluation_report_path
        else settings.resolved_model_artifact_dir / "current_walk_forward_report.json"
    )
    if not resolved_evaluation_path.exists():
        raise FileNotFoundError(
            f"Evaluation report not found at {resolved_evaluation_path}"
        )
    evaluation_report = json.loads(
        resolved_evaluation_path.read_text(encoding="utf-8")
    )

    baseline_report: dict[str, Any] | None = None
    if baseline_report_path:
        baseline_path = Path(baseline_report_path)
        if baseline_path.exists():
            baseline_report = json.loads(
                baseline_path.read_text(encoding="utf-8")
            )

    init_db(settings)
    with session_scope(settings) as session:
        service = RegimeTrustDashboardService(
            settings=settings,
            calibration_config=runtime_config.calibration,
            forecast_repository=ForecastRepository(session),
            observation_repository=ObservationRepository(session),
            training_repository=TrainingRepository(session),
        )
        artifacts = service.build_dashboard(
            evaluation_report=evaluation_report,
            baseline_report=baseline_report,
        )

    resolved_report_path = (
        Path(report_path)
        if report_path
        else settings.resolved_model_artifact_dir / "trust_dashboard_report.json"
    )
    resolved_summary_dir = (
        Path(summary_dir)
        if summary_dir
        else settings.resolved_model_artifact_dir / "trust_dashboard_summaries"
    )
    resolved_report_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_summary_dir.mkdir(parents=True, exist_ok=True)

    payload = dict(artifacts.report)
    payload["evaluation_report_path"] = str(resolved_evaluation_path)
    resolved_report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for name, frame in artifacts.tables.items():
        if frame.empty:
            continue
        frame.to_csv(resolved_summary_dir / f"{name}.csv", index=False)

    return payload
