"""Pipeline entry point for regime-focused coverage and trust audits."""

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
from weather_polymarket_bot.services.regime_coverage_service import RegimeCoverageService


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    evaluation_report_path: str | None = None,
    report_path: str | None = None,
    summary_dir: str | None = None,
    baseline_report_path: str | None = None,
    station_codes: list[str] | None = None,
) -> dict[str, object]:
    resolved_evaluation_report_path = (
        Path(evaluation_report_path)
        if evaluation_report_path
        else settings.resolved_model_artifact_dir / "current_walk_forward_report.json"
    )
    if not resolved_evaluation_report_path.exists():
        raise FileNotFoundError(
            f"Evaluation report not found at {resolved_evaluation_report_path}"
        )
    evaluation_report = json.loads(
        resolved_evaluation_report_path.read_text(encoding="utf-8")
    )

    init_db(settings)
    with session_scope(settings) as session:
        service = RegimeCoverageService(
            settings=settings,
            calibration_config=runtime_config.calibration,
            forecast_repository=ForecastRepository(session),
            observation_repository=ObservationRepository(session),
            training_repository=TrainingRepository(session),
        )
        artifacts = service.build_report(
            evaluation_report=evaluation_report,
            station_codes=station_codes,
        )

    resolved_report_path = (
        Path(report_path)
        if report_path
        else settings.resolved_model_artifact_dir / "regime_coverage_report.json"
    )
    resolved_summary_dir = (
        Path(summary_dir)
        if summary_dir
        else settings.resolved_model_artifact_dir / "regime_coverage_summaries"
    )
    resolved_report_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_summary_dir.mkdir(parents=True, exist_ok=True)

    report_payload = dict(artifacts.report)
    report_payload["evaluation_report_path"] = str(resolved_evaluation_report_path)
    if baseline_report_path:
        baseline_path = Path(baseline_report_path)
        if baseline_path.exists():
            baseline_report = json.loads(baseline_path.read_text(encoding="utf-8"))
            report_payload["baseline_comparison"] = _compare_reports(
                baseline_report,
                report_payload,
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
    baseline_summary = baseline_report.get("summary", {})
    current_summary = current_report.get("summary", {})
    baseline_trusted = {
        str(item.get("regime_key"))
        for item in baseline_report.get("trusted_regimes", [])
        if item.get("regime_key")
    }
    current_trusted = {
        str(item.get("regime_key"))
        for item in current_report.get("trusted_regimes", [])
        if item.get("regime_key")
    }
    return {
        "baseline_report_path": baseline_report_path,
        "delta_trusted_regime_count": int(current_summary.get("trusted_regime_count", 0))
        - int(baseline_summary.get("trusted_regime_count", 0)),
        "delta_weak_regime_count": int(current_summary.get("weak_regime_count", 0))
        - int(baseline_summary.get("weak_regime_count", 0)),
        "newly_trusted_regimes": sorted(current_trusted - baseline_trusted),
        "no_longer_trusted_regimes": sorted(baseline_trusted - current_trusted),
    }
