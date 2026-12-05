"""Batch-oriented targeted backfill orchestration for selected stations."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.domain.models import ForecastBackfillResult
from weather_polymarket_bot.pipelines import (
    backfill_forecast_history,
    build_training_data,
    ingest_realized_obs,
)


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    station_codes: list[str],
    start_date: date,
    end_date: date,
    lookback_days: int = 2,
    init_hours: list[int] | None = None,
    with_observations: bool = True,
    rebuild_training: bool = True,
    training_output_path: str | None = None,
    checkpoint_path: str | None = None,
    report_path: str | None = None,
    progress_every: int = 25,
    batch_days: int = 0,
    station_batch_size: int = 0,
    continue_on_error: bool = True,
    checkpoint_dir: str | None = None,
    report_dir: str | None = None,
    aggregate_report_path: str | None = None,
) -> dict[str, Any]:
    windows = _date_windows(start_date, end_date, batch_days=batch_days)
    station_batches = _station_batches(station_codes, station_batch_size=station_batch_size)
    batch_checkpoint_dir = _resolved_dir(
        settings,
        checkpoint_dir,
        default_name="targeted_backfill_checkpoints",
    )
    batch_report_dir = _resolved_dir(
        settings,
        report_dir,
        default_name="targeted_backfill_reports",
    )
    aggregate_batches: list[dict[str, Any]] = []
    total_observations = 0
    total_requested = 0
    total_fetched = 0
    total_skipped = 0
    total_failed = 0
    total_rate_limited_runs = 0
    total_rate_limit_events = 0
    total_completed_runs = 0
    covered_station_codes: set[str] = set()
    covered_target_dates: set[str] = set()
    overall_status = "ok"

    batch_plan = [
        (window_start, window_end, station_batch)
        for window_start, window_end in windows
        for station_batch in station_batches
    ]

    for index, (window_start, window_end, station_batch) in enumerate(batch_plan, start=1):
        station_label = "_".join(station_batch)
        batch_name = (
            f"batch_{index:02d}_{window_start.isoformat()}_{window_end.isoformat()}_{station_label}"
        )
        observation_count = 0
        batch_error: str | None = None
        result: ForecastBackfillResult | None = None
        try:
            if with_observations:
                observations = ingest_realized_obs.run(
                    settings,
                    runtime_config,
                    start_date=window_start,
                    end_date=window_end,
                    station_codes=station_batch,
                )
                observation_count = len(observations)
                total_observations += observation_count

            resolved_checkpoint_path = _single_or_batched_path(
                single_path=checkpoint_path,
                directory=batch_checkpoint_dir,
                filename=f"{batch_name}_checkpoint.json",
                use_batching=len(windows) > 1,
            )
            resolved_report_path = _single_or_batched_path(
                single_path=report_path,
                directory=batch_report_dir,
                filename=f"{batch_name}_report.json",
                use_batching=len(windows) > 1,
            )
            result = backfill_forecast_history.run(
                settings,
                runtime_config,
                start_date=window_start,
                end_date=window_end,
                lookback_days=lookback_days,
                init_hours=init_hours,
                station_codes=station_batch,
                force=False,
                resume=True,
                checkpoint_path=(
                    None
                    if resolved_checkpoint_path is None
                    else str(resolved_checkpoint_path)
                ),
                report_path=None if resolved_report_path is None else str(resolved_report_path),
                progress_every=progress_every,
            )
            total_completed_runs += result.completed_runs
            total_requested += result.requested_runs
            total_fetched += result.fetched_runs
            total_skipped += result.skipped_existing_runs
            total_failed += result.failed_runs
            total_rate_limited_runs += result.rate_limited_runs
            total_rate_limit_events += result.rate_limit_events
            covered_station_codes.update(result.stations_covered)
            covered_target_dates.update(item.isoformat() for item in result.target_dates_covered)
            batch_status = "ok" if result.failed_runs == 0 else "partial_success"
            if batch_status != "ok":
                overall_status = "partial_success"
        except Exception as exc:  # pragma: no cover - defensive wrapper
            batch_error = str(exc)
            batch_status = "failed"
            total_failed += 1
            overall_status = "partial_success"
            if not continue_on_error:
                raise

        aggregate_batches.append(
            {
                "batch_name": batch_name,
                "start_date": window_start.isoformat(),
                "end_date": window_end.isoformat(),
                "station_codes": station_batch,
                "observation_count": observation_count,
                "status": batch_status,
                "error": batch_error,
                "backfill_result": None
                if result is None
                else {
                    "requested_runs": result.requested_runs,
                    "completed_runs": result.completed_runs,
                    "fetched_runs": result.fetched_runs,
                    "skipped_existing_runs": result.skipped_existing_runs,
                    "failed_runs": result.failed_runs,
                    "rate_limited_runs": result.rate_limited_runs,
                    "rate_limit_events": result.rate_limit_events,
                    "stations_covered": result.stations_covered,
                    "target_dates_covered": [
                        item.isoformat() for item in result.target_dates_covered
                    ],
                    "checkpoint_path": result.checkpoint_path,
                    "report_path": result.report_path,
                    "metadata": result.metadata,
                },
            }
        )

    training_rebuild: dict[str, Any] | None = None
    if rebuild_training:
        frame, coverage = build_training_data.run(settings, runtime_config)
        if training_output_path is not None:
            output_path = Path(training_output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(output_path, index=False)
        training_rebuild = {
            "rows_written": len(frame),
            "output_path": training_output_path,
            "coverage": coverage,
        }

    payload = {
        "status": overall_status,
        "station_codes": station_codes,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "batch_days": batch_days,
        "station_batch_size": station_batch_size,
        "window_count": len(windows),
        "station_batch_count": len(station_batches),
        "batch_count": len(batch_plan),
        "with_observations": with_observations,
        "rebuild_training": rebuild_training,
        "total_observations_persisted": total_observations,
        "total_requested_runs": total_requested,
        "total_completed_runs": total_completed_runs,
        "total_fetched_runs": total_fetched,
        "total_skipped_existing_runs": total_skipped,
        "total_failed_runs": total_failed,
        "total_rate_limited_runs": total_rate_limited_runs,
        "total_rate_limit_events": total_rate_limit_events,
        "stations_covered": sorted(covered_station_codes),
        "target_dates_covered": sorted(covered_target_dates),
        "batches": aggregate_batches,
        "training_rebuild": training_rebuild,
    }
    if aggregate_report_path is not None:
        output_path = Path(aggregate_report_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _date_windows(
    start_date: date,
    end_date: date,
    *,
    batch_days: int,
) -> list[tuple[date, date]]:
    if batch_days <= 0:
        return [(start_date, end_date)]
    windows: list[tuple[date, date]] = []
    current_start = start_date
    while current_start <= end_date:
        current_end = min(current_start + timedelta(days=batch_days - 1), end_date)
        windows.append((current_start, current_end))
        current_start = current_end + timedelta(days=1)
    return windows


def _station_batches(
    station_codes: list[str],
    *,
    station_batch_size: int,
) -> list[list[str]]:
    normalized = [
        code.strip().upper()
        for code in station_codes
        if code.strip()
    ]
    if not normalized:
        return [[]]
    if station_batch_size <= 0 or station_batch_size >= len(normalized):
        return [normalized]
    return [
        normalized[index : index + station_batch_size]
        for index in range(0, len(normalized), station_batch_size)
    ]


def _resolved_dir(
    settings: AppSettings,
    path_value: str | None,
    *,
    default_name: str,
) -> Path:
    if path_value is not None:
        path = Path(path_value)
        return path if path.is_absolute() else (settings.project_root / path).resolve()
    return (settings.resolved_model_artifact_dir / default_name).resolve()


def _single_or_batched_path(
    *,
    single_path: str | None,
    directory: Path,
    filename: str,
    use_batching: bool,
) -> Path | None:
    if single_path is not None and not use_batching:
        path = Path(single_path)
        return path.resolve() if path.is_absolute() else path
    directory.mkdir(parents=True, exist_ok=True)
    return directory / filename
