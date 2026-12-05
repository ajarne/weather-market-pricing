from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    ObservationRepository,
    TrainingRepository,
)
from weather_polymarket_bot.domain.models import TrainingDatasetRow
from weather_polymarket_bot.pipelines.regime_coverage_audit import _compare_reports
from weather_polymarket_bot.services.regime_coverage_service import RegimeCoverageService


def _sqlite_settings(tmp_path: Path) -> AppSettings:
    db_path = tmp_path / "regime_coverage.db"
    return AppSettings(
        database_url=f"sqlite+pysqlite:///{db_path.as_posix()}",
        debug=False,
    )


def test_regime_coverage_report_surfaces_near_threshold_and_quality_limited(
    tmp_path: Path,
) -> None:
    settings = _sqlite_settings(tmp_path)
    runtime_config = RuntimeConfig()
    init_db(settings)

    with session_scope(settings) as session:
        training_repo = TrainingRepository(session)
        training_rows: list[TrainingDatasetRow] = []
        for index in range(4):
            training_rows.append(
                TrainingDatasetRow(
                    market_group_id=f"epwa-{index}",
                    station_code="EPWA",
                    city="Warsaw",
                    target_date=date(2026, 3, 10) + timedelta(days=index),
                    station_timezone="Europe/Warsaw",
                    forecast_init_time=datetime(2026, 3, 9 + index, 0, 0, tzinfo=UTC),
                    lead_time_hours=30.0,
                    lead_time_bucket="24_48h",
                    forecast_source="open_meteo_gfs_graphcast025",
                    forecast_features={"forecast_max_temp_c": 12.0 + index},
                    realized_max_temperature_c=13.0 + index,
                )
            )
        training_rows.append(
            TrainingDatasetRow(
                market_group_id="epwa-missing",
                station_code="EPWA",
                city="Warsaw",
                target_date=date(2026, 3, 20),
                station_timezone="Europe/Warsaw",
                forecast_init_time=datetime(2026, 3, 19, 0, 0, tzinfo=UTC),
                lead_time_hours=30.0,
                lead_time_bucket="24_48h",
                forecast_source="open_meteo_gfs_graphcast025",
                forecast_features={"forecast_max_temp_c": 16.0},
                realized_max_temperature_c=None,
            )
        )
        for index in range(8):
            training_rows.append(
                TrainingDatasetRow(
                    market_group_id=f"kord-{index}",
                    station_code="KORD",
                    city="Chicago",
                    target_date=date(2026, 3, 10) + timedelta(days=index),
                    station_timezone="America/Chicago",
                    forecast_init_time=datetime(2026, 3, 9 + index, 0, 0, tzinfo=UTC),
                    lead_time_hours=30.0,
                    lead_time_bucket="24_48h",
                    forecast_source="open_meteo_gfs_graphcast025",
                    forecast_features={"forecast_max_temp_c": 8.0 + index},
                    realized_max_temperature_c=18.0 + index,
                )
            )
        training_repo.upsert_training_rows(training_rows)

        service = RegimeCoverageService(
            settings=settings,
            calibration_config=runtime_config.calibration,
            forecast_repository=ForecastRepository(session),
            observation_repository=ObservationRepository(session),
            training_repository=training_repo,
        )
        artifacts = service.build_report(
            evaluation_report={
                "by_station_lead_time_bucket": {
                    "EPWA|24_48h": {
                        "rows": 4,
                        "unique_target_dates": 4,
                        "rmse": 1.3,
                        "mae": 1.1,
                        "residual_std": 0.8,
                        "below_threshold_rate": 0.0,
                        "top_outcome_hit_rate": 0.4,
                        "bucket_brier_score": 0.2,
                        "bucket_log_loss": 0.7,
                    },
                    "KORD|24_48h": {
                        "rows": 8,
                        "unique_target_dates": 8,
                        "rmse": 18.0,
                        "mae": 16.0,
                        "residual_std": 12.0,
                        "below_threshold_rate": 1.0,
                        "top_outcome_hit_rate": 0.0,
                        "bucket_brier_score": 1.1,
                        "bucket_log_loss": 3.0,
                    },
                },
                "trust_summary": {
                    "trusted_station_lead_regimes": [],
                    "weak_station_lead_regimes": [
                        {
                            "group": "EPWA|24_48h",
                            "rows": 4,
                            "unique_target_dates": 4,
                            "reason": "low_coverage",
                        },
                        {
                            "group": "KORD|24_48h",
                            "rows": 8,
                            "unique_target_dates": 8,
                            "reason": "high_rmse",
                        },
                    ],
                },
            },
            station_codes=["EPWA", "KORD"],
        )

    regime_status = artifacts.tables["regime_status"].set_index("regime_key")
    assert regime_status.loc["EPWA|24_48h", "missing_realized_rows"] == 1
    assert regime_status.loc["EPWA|24_48h", "trust_failure_reason"] == "low_coverage"
    assert regime_status.loc["KORD|24_48h", "quality_limited"]
    assert artifacts.report["closest_to_trusted"][0]["regime_key"] == "EPWA|24_48h"
    assert artifacts.report["quality_limited_regimes"][0]["regime_key"] == "KORD|24_48h"


def test_regime_report_comparison_surfaces_newly_trusted_regimes() -> None:
    baseline = {
        "summary": {
            "trusted_regime_count": 1,
            "weak_regime_count": 3,
        },
        "trusted_regimes": [
            {"regime_key": "EDDM|24_48h"},
        ],
    }
    current = {
        "summary": {
            "trusted_regime_count": 2,
            "weak_regime_count": 2,
        },
        "trusted_regimes": [
            {"regime_key": "EDDM|24_48h"},
            {"regime_key": "RJTT|24_48h"},
        ],
    }

    comparison = _compare_reports(
        baseline,
        current,
        baseline_report_path="artifacts/baseline_regime_report.json",
    )

    assert comparison["delta_trusted_regime_count"] == 1
    assert comparison["delta_weak_regime_count"] == -1
    assert comparison["newly_trusted_regimes"] == ["RJTT|24_48h"]
