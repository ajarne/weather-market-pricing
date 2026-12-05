from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    ObservationRepository,
    TrainingRepository,
)
from weather_polymarket_bot.domain.enums import TemperatureUnit
from weather_polymarket_bot.domain.models import FeatureSnapshot, HistoricalObservation
from weather_polymarket_bot.pipelines.coverage_audit import _compare_reports
from weather_polymarket_bot.services.coverage_audit_service import CoverageAuditService
from weather_polymarket_bot.services.historical_data_service import HistoricalDataService


class _UnusedForecastService:
    def compute_features(self, *args, **kwargs):  # pragma: no cover - defensive
        raise AssertionError("compute_features should not be called in this test")


def _sqlite_settings(tmp_path: Path) -> AppSettings:
    db_path = tmp_path / "coverage.db"
    return AppSettings(
        database_url=f"sqlite+pysqlite:///{db_path.as_posix()}",
        debug=False,
    )


def test_coverage_audit_reports_active_source_and_excluded_rows(tmp_path: Path) -> None:
    settings = _sqlite_settings(tmp_path)
    runtime_config = RuntimeConfig()
    init_db(settings)

    with session_scope(settings) as session:
        forecast_repo = ForecastRepository(session)
        observation_repo = ObservationRepository(session)
        training_repo = TrainingRepository(session)

        forecast_repo.save_feature_snapshot(
            FeatureSnapshot(
                market_group_id="nyc-2026-03-29",
                station_code="KJFK",
                target_date=date(2026, 3, 29),
                init_time=datetime(2026, 3, 29, 0, 0, tzinfo=UTC),
                features={"forecast_max_temp_c": 20.0, "lead_time_hours": 6.0},
                metadata={
                    "city": "NYC",
                    "station_timezone": "America/New_York",
                    "source_model": "open_meteo_gfs_graphcast025",
                    "source_version": "v1",
                },
            )
        )
        forecast_repo.save_feature_snapshot(
            FeatureSnapshot(
                market_group_id="la-2026-03-29",
                station_code="KLAX",
                target_date=date(2026, 3, 29),
                init_time=datetime(2026, 3, 29, 0, 0, tzinfo=UTC),
                features={"forecast_max_temp_c": 24.0, "lead_time_hours": 6.0},
                metadata={
                    "city": "Los Angeles",
                    "station_timezone": "America/Los_Angeles",
                    "source_model": "open_meteo_gfs_graphcast025",
                    "source_version": "v1",
                },
            )
        )
        forecast_repo.save_feature_snapshot(
            FeatureSnapshot(
                market_group_id="legacy-2026-03-29",
                station_code="KORD",
                target_date=date(2026, 3, 29),
                init_time=datetime(2026, 3, 29, 0, 0, tzinfo=UTC),
                features={"forecast_max_temp_c": 18.0, "lead_time_hours": 6.0},
                metadata={
                    "city": "Chicago",
                    "station_timezone": "America/Chicago",
                    "source_model": "mock_graphcast",
                    "source_version": "v1",
                },
            )
        )
        observation_repo.upsert_observations(
            [
                HistoricalObservation(
                    station_code="KJFK",
                    observed_date=date(2026, 3, 29),
                    max_temperature=68.0,
                    unit=TemperatureUnit.FAHRENHEIT,
                    source_name="weather_gov_wrh_timeseries",
                    source_url="https://example.test/kjfk",
                    parsing_status="weather_gov_timeseries",
                    confidence=1.0,
                ),
                HistoricalObservation(
                    station_code="KSFO",
                    observed_date=date(2026, 3, 29),
                    max_temperature=60.0,
                    unit=TemperatureUnit.FAHRENHEIT,
                    source_name="manual_csv",
                    source_url="https://example.test/ksfo",
                    parsing_status="manual_import",
                    confidence=1.0,
                ),
            ]
        )
        HistoricalDataService(
            market_repository=None,  # type: ignore[arg-type]
            forecast_repository=forecast_repo,
            observation_repository=observation_repo,
            training_repository=training_repo,
            forecast_service=_UnusedForecastService(),
        ).build_training_dataset(persist=True)

        report = CoverageAuditService(
            settings=settings,
            calibration_config=runtime_config.calibration,
            forecast_repository=forecast_repo,
            observation_repository=observation_repo,
            training_repository=training_repo,
        ).build_report()

    assert report.report["overall"]["active_source_training_rows"] == 2
    assert report.report["overall"]["active_source_joined_rows"] == 1
    assert report.report["overall"]["excluded_other_source_rows"] == 1
    station_coverage = report.tables["station_coverage"].set_index("station_code")
    assert station_coverage.loc["KJFK", "joined_rows"] == 1
    assert station_coverage.loc["KLAX", "blocked_by_missing_observations"]
    assert station_coverage.loc["KSFO", "blocked_by_missing_forecast_history"]


def test_compare_reports_surfaces_coverage_deltas() -> None:
    baseline = {
        "overall": {
            "active_source_joined_rows": 10,
            "active_source_unique_target_dates": 4,
        },
        "trust_progress": {
            "stations_meeting_min_station_history": 1,
            "station_lead_regimes_meeting_min_station_lead_history": 2,
        },
    }
    current = {
        "overall": {
            "active_source_joined_rows": 15,
            "active_source_unique_target_dates": 6,
        },
        "trust_progress": {
            "stations_meeting_min_station_history": 3,
            "station_lead_regimes_meeting_min_station_lead_history": 5,
        },
    }

    comparison = _compare_reports(
        baseline,
        current,
        baseline_report_path="artifacts/baseline.json",
    )

    assert comparison["delta_active_source_joined_rows"] == 5
    assert comparison["delta_active_source_unique_target_dates"] == 2
    assert comparison["delta_stations_meeting_min_station_history"] == 2
    assert comparison["delta_station_lead_regimes_meeting_min_station_lead_history"] == 3
