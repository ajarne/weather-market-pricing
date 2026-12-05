"""Pipeline entry point for archived forecast-history backfills."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    MarketRepository,
    ObservationRepository,
    StationRepository,
    TrainingRepository,
)
from weather_polymarket_bot.domain.models import ForecastBackfillResult
from weather_polymarket_bot.integrations.graphcast.feature_extractor import (
    GraphCastFeatureExtractor,
)
from weather_polymarket_bot.integrations.graphcast.graphcast_runner import GraphCastRunner
from weather_polymarket_bot.integrations.graphcast.station_mapper import StationMapper
from weather_polymarket_bot.services.forecast_service import ForecastService
from weather_polymarket_bot.services.historical_data_service import HistoricalDataService


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    lookback_days: int = 2,
    init_hours: list[int] | None = None,
    station_codes: list[str] | None = None,
    force: bool = False,
    resume: bool = True,
    checkpoint_path: str | None = None,
    report_path: str | None = None,
    progress_every: int = 25,
) -> ForecastBackfillResult:
    init_db(settings)
    resolved_checkpoint_path = None
    if resume:
        resolved_checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else _default_backfill_path(settings, "checkpoint", start_date, end_date)
        )
    resolved_report_path = (
        Path(report_path)
        if report_path is not None
        else _default_backfill_path(settings, "report", start_date, end_date)
    )
    with session_scope(settings) as session:
        service = HistoricalDataService(
            market_repository=MarketRepository(session),
            forecast_repository=ForecastRepository(session),
            observation_repository=ObservationRepository(session),
            training_repository=TrainingRepository(session),
            station_repository=StationRepository(session),
            station_mapper=StationMapper(runtime_config),
            forecast_service=ForecastService(
                forecast_repository=ForecastRepository(session),
                observation_repository=ObservationRepository(session),
                graphcast_runner=GraphCastRunner(settings, runtime_config),
                feature_extractor=GraphCastFeatureExtractor(),
            ),
        )
        return service.run_forecast_history_backfill(
            start_date=start_date,
            end_date=end_date,
            lookback_days=lookback_days,
            init_hours=init_hours,
            station_codes=station_codes,
            force=force,
            resume=resume,
            checkpoint_path=resolved_checkpoint_path,
            report_path=resolved_report_path,
            progress_every=progress_every,
        )


def _default_backfill_path(
    settings: AppSettings,
    suffix: str,
    start_date: date | None,
    end_date: date | None,
) -> Path:
    date_label = (
        f"{start_date.isoformat() if start_date is not None else 'open'}_"
        f"{end_date.isoformat() if end_date is not None else 'open'}"
    )
    return settings.resolved_model_artifact_dir / (
        f"forecast_history_backfill_{date_label}_{suffix}.json"
    )
