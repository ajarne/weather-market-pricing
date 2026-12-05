"""Pipeline entry point for rules parsing and station extraction."""

from __future__ import annotations

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import MarketRepository, StationRepository
from weather_polymarket_bot.domain.models import WeatherMarket
from weather_polymarket_bot.integrations.polymarket.gamma_client import GammaClient
from weather_polymarket_bot.services.market_service import MarketService


def run(settings: AppSettings, runtime_config: RuntimeConfig) -> list[WeatherMarket]:
    init_db(settings)
    with session_scope(settings) as session:
        service = MarketService(
            gamma_client=GammaClient(settings),
            market_repository=MarketRepository(session),
            station_repository=StationRepository(session),
            settings=settings,
            runtime_config=runtime_config,
        )
        return service.parse_market_rules()
