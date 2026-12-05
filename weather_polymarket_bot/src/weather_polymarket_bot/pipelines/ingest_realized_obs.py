"""Pipeline entry point for finalized realized-observation ingestion."""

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
from weather_polymarket_bot.domain.enums import TemperatureUnit
from weather_polymarket_bot.domain.models import HistoricalObservation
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
    station_codes: list[str] | None = None,
    csv_path: str | None = None,
    station_code: str | None = None,
    timezone_name: str = "UTC",
    unit: TemperatureUnit = TemperatureUnit.CELSIUS,
    station_code_column: str = "station_code",
    date_column: str = "observed_date",
    value_column: str = "max_temperature",
    timestamp_column: str | None = None,
    timezone_column: str | None = None,
    unit_column: str | None = None,
    source_name: str | None = "manual_csv",
    source_name_column: str | None = None,
    source_url: str | None = None,
    source_url_column: str | None = None,
    confidence: float | None = 1.0,
    confidence_column: str | None = None,
    parsing_status: str | None = "manual_import",
    parsing_status_column: str | None = None,
) -> list[HistoricalObservation]:
    init_db(settings)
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
        if csv_path is not None:
            return service.ingest_realized_observations_from_csv(
                Path(csv_path),
                station_code=station_code,
                timezone_name=timezone_name,
                unit=unit,
                station_code_column=station_code_column,
                date_column=date_column,
                value_column=value_column,
                timestamp_column=timestamp_column,
                timezone_column=timezone_column,
                unit_column=unit_column,
                source_name=source_name,
                source_name_column=source_name_column,
                source_url=source_url,
                source_url_column=source_url_column,
                confidence=confidence,
                confidence_column=confidence_column,
                parsing_status=parsing_status,
                parsing_status_column=parsing_status_column,
            )
        return service.ingest_realized_observations(
            start_date=start_date,
            end_date=end_date,
            station_codes=station_codes,
        )
