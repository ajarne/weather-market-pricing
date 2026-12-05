from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    ObservationRepository,
    TrainingRepository,
)
from weather_polymarket_bot.domain.models import TrainingDatasetRow
from weather_polymarket_bot.services.weak_regime_diagnosis_service import (
    WeakRegimeDiagnosisService,
)


def _sqlite_settings(tmp_path: Path) -> AppSettings:
    db_path = tmp_path / "weak_regime_diagnosis.db"
    return AppSettings(
        database_url=f"sqlite+pysqlite:///{db_path.as_posix()}",
        debug=False,
    )


def test_weak_regime_diagnosis_separates_data_quality_and_mixed_limits(
    tmp_path: Path,
) -> None:
    settings = _sqlite_settings(tmp_path)
    runtime_config = RuntimeConfig()
    init_db(settings)

    with session_scope(settings) as session:
        training_repo = TrainingRepository(session)
        rows: list[TrainingDatasetRow] = []
        for index in range(4):
            rows.append(
                TrainingDatasetRow(
                    market_group_id=f"epwa-{index}",
                    station_code="EPWA",
                    city="Warsaw",
                    target_date=date(2026, 3, 1) + timedelta(days=index),
                    station_timezone="Europe/Warsaw",
                    forecast_init_time=datetime(2026, 3, 1 + index, 0, 0, tzinfo=UTC),
                    lead_time_hours=30.0,
                    lead_time_bucket="24_48h",
                    forecast_source="open_meteo_gfs_graphcast025",
                    forecast_features={
                        "forecast_max_temp_c": 10.0 + index,
                        "peak_hour_local": 14.0,
                    },
                    realized_max_temperature_c=10.5 + index,
                )
            )
        for index in range(8):
            rows.append(
                TrainingDatasetRow(
                    market_group_id=f"kord-{index}",
                    station_code="KORD",
                    city="Chicago",
                    target_date=date(2026, 3, 1) + timedelta(days=index),
                    station_timezone="America/Chicago",
                    forecast_init_time=datetime(2026, 3, 1 + index, 0, 0, tzinfo=UTC),
                    lead_time_hours=30.0,
                    lead_time_bucket="24_48h",
                    forecast_source="open_meteo_gfs_graphcast025",
                    forecast_features={
                        "forecast_max_temp_c": 8.0 + index,
                        "peak_hour_local": 15.0,
                    },
                    realized_max_temperature_c=20.0 + index,
                )
            )
        for index in range(10):
            rows.append(
                TrainingDatasetRow(
                    market_group_id=f"rjtt-{index}",
                    station_code="RJTT",
                    city="Tokyo",
                    target_date=date(2026, 3, 1) + timedelta(days=index),
                    station_timezone="Asia/Tokyo",
                    forecast_init_time=datetime(2026, 3, 1 + index, 0, 0, tzinfo=UTC),
                    lead_time_hours=30.0 + (index % 3),
                    lead_time_bucket="24_48h",
                    forecast_source="open_meteo_gfs_graphcast025",
                    forecast_features={
                        "forecast_max_temp_c": 11.0 + index,
                        "peak_hour_local": 10.0 + index,
                    },
                    realized_max_temperature_c=16.0 + index,
                )
            )
        training_repo.upsert_training_rows(rows)

        predictions_frame = pd.DataFrame(
            [
                {
                    "station_code": "EPWA",
                    "lead_time_bucket": "24_48h",
                    "target_date": (date(2026, 3, 1) + timedelta(days=index)).isoformat(),
                    "forecast_init_time": datetime(
                        2026, 3, 1 + index, 0, 0, tzinfo=UTC
                    ).isoformat(),
                    "forecast_source": "open_meteo_gfs_graphcast025",
                    "actual_max_c": 10.5 + index,
                    "error_c": 0.2,
                    "abs_error_c": 0.2,
                    "season": "MAM",
                }
                for index in range(4)
            ]
            + [
                {
                    "station_code": "KORD",
                    "lead_time_bucket": "24_48h",
                    "target_date": (date(2026, 3, 1) + timedelta(days=index)).isoformat(),
                    "forecast_init_time": datetime(
                        2026, 3, 1 + index, 0, 0, tzinfo=UTC
                    ).isoformat(),
                    "forecast_source": "open_meteo_gfs_graphcast025",
                    "actual_max_c": 20.0 + index,
                    "error_c": 12.0,
                    "abs_error_c": 12.0,
                    "season": "MAM",
                }
                for index in range(8)
            ]
            + [
                {
                    "station_code": "RJTT",
                    "lead_time_bucket": "24_48h",
                    "target_date": (date(2026, 3, 1) + timedelta(days=index)).isoformat(),
                    "forecast_init_time": datetime(
                        2026, 3, 1 + index, 0, 0, tzinfo=UTC
                    ).isoformat(),
                    "forecast_source": "open_meteo_gfs_graphcast025",
                    "actual_max_c": 16.0 + index,
                    "error_c": 5.0,
                    "abs_error_c": 5.0,
                    "season": "MAM",
                }
                for index in range(10)
            ]
        )

        service = WeakRegimeDiagnosisService(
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
                        "rmse": 0.4,
                        "mae": 0.2,
                        "residual_std": 0.1,
                        "below_threshold_rate": 0.0,
                        "bucket_brier_score": 0.1,
                        "bucket_log_loss": 0.2,
                    },
                    "KORD|24_48h": {
                        "rows": 8,
                        "unique_target_dates": 8,
                        "rmse": 12.0,
                        "mae": 12.0,
                        "residual_std": 6.0,
                        "below_threshold_rate": 1.0,
                        "bucket_brier_score": 0.9,
                        "bucket_log_loss": 2.0,
                    },
                    "RJTT|24_48h": {
                        "rows": 5,
                        "unique_target_dates": 5,
                        "rmse": 5.0,
                        "mae": 5.0,
                        "residual_std": 3.5,
                        "below_threshold_rate": 0.4,
                        "bucket_brier_score": 0.8,
                        "bucket_log_loss": 1.8,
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
                            "rows_needed_for_trust": 4,
                            "unique_dates_needed_for_trust": 2,
                        },
                        {
                            "group": "KORD|24_48h",
                            "rows": 8,
                            "unique_target_dates": 8,
                            "reason": "high_rmse",
                            "rows_needed_for_trust": 0,
                            "unique_dates_needed_for_trust": 0,
                        },
                        {
                            "group": "RJTT|24_48h",
                            "rows": 5,
                            "unique_target_dates": 5,
                            "reason": "low_coverage",
                            "rows_needed_for_trust": 0,
                            "unique_dates_needed_for_trust": 1,
                        },
                    ],
                },
            },
            predictions_frame=predictions_frame,
            station_codes=["EPWA", "KORD", "RJTT"],
        )

    weak = artifacts.tables["weak_regimes"].set_index("regime_key")
    assert weak.loc["EPWA|24_48h", "limitation_class"] == "low_coverage_limited"
    assert weak.loc["KORD|24_48h", "limitation_class"] == "quality_limited"
    assert weak.loc["KORD|24_48h", "station_bias_signal"] == "strong"
    assert weak.loc["RJTT|24_48h", "limitation_class"] == "mixed"
    assert artifacts.report["likely_data_only_regimes"][0]["regime_key"] == "EPWA|24_48h"
    assert artifacts.report["unlikely_without_model_changes"][0]["regime_key"] == "KORD|24_48h"
    assert artifacts.report["mixed_regimes"][0]["regime_key"] == "RJTT|24_48h"
