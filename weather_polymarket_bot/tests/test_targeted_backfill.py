from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.domain.models import ForecastBackfillResult
from weather_polymarket_bot.pipelines import targeted_backfill


def test_targeted_backfill_batches_dates_and_stations(
    monkeypatch,
    tmp_path: Path,
) -> None:
    settings = AppSettings(
        debug=False,
        model_artifact_dir=tmp_path.as_posix(),
    )
    runtime_config = RuntimeConfig()
    calls: list[tuple[str, date, date, tuple[str, ...]]] = []

    def fake_ingest(*args, start_date, end_date, station_codes, **kwargs):
        calls.append(("obs", start_date, end_date, tuple(station_codes or [])))
        return [object()] * len(station_codes or [])

    def fake_backfill(*args, start_date, end_date, station_codes, **kwargs):
        calls.append(("backfill", start_date, end_date, tuple(station_codes or [])))
        return ForecastBackfillResult(
            requested_runs=6,
            completed_runs=6,
            fetched_runs=3,
            skipped_existing_runs=2,
            failed_runs=1,
            rate_limited_runs=1,
            rate_limit_events=2,
            stations_covered=list(station_codes or []),
            target_dates_covered=[start_date, end_date],
        )

    def fake_build(*args, **kwargs):
        frame = pd.DataFrame([{"station_code": "EPWA"}])
        coverage = {"joined_rows": 10, "total_feature_rows": 12}
        return frame, coverage

    monkeypatch.setattr(targeted_backfill.ingest_realized_obs, "run", fake_ingest)
    monkeypatch.setattr(targeted_backfill.backfill_forecast_history, "run", fake_backfill)
    monkeypatch.setattr(targeted_backfill.build_training_data, "run", fake_build)

    aggregate_report_path = tmp_path / "aggregate.json"
    report = targeted_backfill.run(
        settings,
        runtime_config,
        station_codes=["EPWA", "KORD", "KATL"],
        start_date=date(2026, 3, 1),
        end_date=date(2026, 3, 4),
        batch_days=2,
        station_batch_size=2,
        aggregate_report_path=aggregate_report_path.as_posix(),
    )

    backfill_calls = [call for call in calls if call[0] == "backfill"]
    assert len(backfill_calls) == 4
    assert report["window_count"] == 2
    assert report["station_batch_count"] == 2
    assert report["batch_count"] == 4
    assert report["total_requested_runs"] == 24
    assert report["total_completed_runs"] == 24
    assert report["total_fetched_runs"] == 12
    assert report["total_skipped_existing_runs"] == 8
    assert report["total_failed_runs"] == 4
    assert report["stations_covered"] == ["EPWA", "KATL", "KORD"]
    assert aggregate_report_path.exists()
    assert report["training_rebuild"] == {
        "rows_written": 1,
        "output_path": None,
        "coverage": {"joined_rows": 10, "total_feature_rows": 12},
    }
