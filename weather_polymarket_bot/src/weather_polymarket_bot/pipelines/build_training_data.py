"""Pipeline entry point for assembling persistent training data."""

from __future__ import annotations

import pandas as pd

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    MarketRepository,
    ObservationRepository,
    TrainingRepository,
)
from weather_polymarket_bot.integrations.graphcast.feature_extractor import (
    GraphCastFeatureExtractor,
)
from weather_polymarket_bot.integrations.graphcast.graphcast_runner import GraphCastRunner
from weather_polymarket_bot.services.forecast_service import ForecastService
from weather_polymarket_bot.services.historical_data_service import HistoricalDataService


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
) -> tuple[pd.DataFrame, dict[str, object]]:
    init_db(settings)
    with session_scope(settings) as session:
        service = HistoricalDataService(
            market_repository=MarketRepository(session),
            forecast_repository=ForecastRepository(session),
            observation_repository=ObservationRepository(session),
            training_repository=TrainingRepository(session),
            forecast_service=ForecastService(
                forecast_repository=ForecastRepository(session),
                observation_repository=ObservationRepository(session),
                graphcast_runner=GraphCastRunner(settings, runtime_config),
                feature_extractor=GraphCastFeatureExtractor(),
            ),
        )
        result = service.build_training_dataset()
        frame = TrainingRepository(session).training_frame(realized_only=False)
        return frame, result.coverage.model_dump(mode="json")
