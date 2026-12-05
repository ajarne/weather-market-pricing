"""Pipeline entry point for historical-data coverage audits."""

from __future__ import annotations

import json
from pathlib import Path

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    ObservationRepository,
    TrainingRepository,
)
from weather_polymarket_bot.services.coverage_audit_service import CoverageAuditService


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    report_path: str | None = None,
    summary_dir: str | None = None,
    baseline_report_path: str | None = None,
) -> dict[str, object]:
    init_db(settings)
    with session_scope(settings) as session:
        service = CoverageAuditService(
            settings=settings,
            calibration_config=runtime_config.calibration,
            forecast_repository=ForecastRepository(session),
            observation_repository=ObservationRepository(session),
            training_repository=TrainingRepository(session),
        )
        artifacts = service.build_report()

    resolved_report_path = (
        Path(report_path)
        if report_path
        else settings.resolved_model_artifact_dir / "coverage_audit_report.json"
    )
    resolved_summary_dir = (
        Path(summary_dir)
        if summary_dir
        else settings.resolved_model_artifact_dir / "coverage_audit_summaries"
    )
    resolved_report_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_summary_dir.mkdir(parents=True, exist_ok=True)

    report_payload = dict(artifacts.report)
    if baseline_report_path:
        baseline_path = Path(baseline_report_path)
        if baseline_path.exists():
            baseline_report = json.loads(baseline_path.read_text(encoding="utf-8"))
            report_payload["baseline_comparison"] = _compare_reports(
                baseline_report,
                artifacts.report,
                baseline_report_path=baseline_report_path,
            )
    resolved_report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    for name, frame in artifacts.tables.items():
        if frame.empty:
            continue
        frame.to_csv(resolved_summary_dir / f"{name}.csv", index=False)
    return report_payload


def _compare_reports(
    baseline_report: dict[str, object],
    current_report: dict[str, object],
    *,
    baseline_report_path: str,
) -> dict[str, object]:
    baseline_overall = baseline_report.get("overall", {})
    current_overall = current_report.get("overall", {})
    baseline_progress = baseline_report.get("trust_progress", {})
    current_progress = current_report.get("trust_progress", {})
    return {
        "baseline_report_path": baseline_report_path,
        "delta_active_source_joined_rows": int(
            current_overall.get("active_source_joined_rows", 0)
        )
        - int(baseline_overall.get("active_source_joined_rows", 0)),
        "delta_active_source_unique_target_dates": int(
            current_overall.get("active_source_unique_target_dates", 0)
        )
        - int(baseline_overall.get("active_source_unique_target_dates", 0)),
        "delta_stations_meeting_min_station_history": int(
            current_progress.get("stations_meeting_min_station_history", 0)
        )
        - int(baseline_progress.get("stations_meeting_min_station_history", 0)),
        "delta_station_lead_regimes_meeting_min_station_lead_history": int(
            current_progress.get("station_lead_regimes_meeting_min_station_lead_history", 0)
        )
        - int(baseline_progress.get("station_lead_regimes_meeting_min_station_lead_history", 0)),
    }
