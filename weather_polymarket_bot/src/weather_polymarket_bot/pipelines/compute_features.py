"""Pipeline entry point for station-day feature computation."""

from __future__ import annotations

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import ForecastRepository, MarketRepository, ObservationRepository
from weather_polymarket_bot.domain.models import FeatureSnapshot
from weather_polymarket_bot.integrations.graphcast.feature_extractor import GraphCastFeatureExtractor
from weather_polymarket_bot.integrations.graphcast.graphcast_runner import GraphCastRunner
from weather_polymarket_bot.services.forecast_service import ForecastService
from weather_polymarket_bot.services.market_scope import filter_markets_in_scope


def run(settings: AppSettings, runtime_config: RuntimeConfig) -> list[FeatureSnapshot]:
    init_db(settings)
    with session_scope(settings) as session:
        market_repo = MarketRepository(session)
        forecast_service = ForecastService(
            forecast_repository=ForecastRepository(session),
            observation_repository=ObservationRepository(session),
            graphcast_runner=GraphCastRunner(settings, runtime_config),
            feature_extractor=GraphCastFeatureExtractor(),
        )
        snapshots: list[FeatureSnapshot] = []
        markets = filter_markets_in_scope(
            market_repo.list_markets_with_rules(active_only=False),
            runtime_config.discovery.target_date,
            settings.default_timezone,
        )
        for market in markets:
            snapshots.append(forecast_service.compute_features(market))
        return snapshots
