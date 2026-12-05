"""Market discovery, grouping, and rules parsing service."""

from __future__ import annotations

from collections.abc import Iterable

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.repositories import MarketRepository, StationRepository
from weather_polymarket_bot.domain.enums import MarketStatus
from weather_polymarket_bot.domain.models import WeatherMarket
from weather_polymarket_bot.integrations.graphcast.station_mapper import StationMapper
from weather_polymarket_bot.integrations.polymarket.gamma_client import GammaClient
from weather_polymarket_bot.integrations.polymarket.market_parser import parse_market_rules
from weather_polymarket_bot.services.market_scope import (
    discovery_date_candidates,
    market_is_in_scope,
)


class MarketService:
    """Discover Polymarket weather markets and enrich them with parsed rules."""

    def __init__(
        self,
        *,
        gamma_client: GammaClient,
        market_repository: MarketRepository,
        station_repository: StationRepository,
        settings: AppSettings,
        runtime_config: RuntimeConfig,
    ) -> None:
        self.gamma_client = gamma_client
        self.market_repository = market_repository
        self.station_repository = station_repository
        self.station_mapper = StationMapper(runtime_config)
        self.settings = settings
        self.runtime_config = runtime_config

    def discover_markets(self) -> list[WeatherMarket]:
        date_candidates = discovery_date_candidates(
            self.runtime_config.discovery.target_date,
            self.settings.default_timezone,
        )
        discovered_by_id: dict[str, WeatherMarket] = {}
        if date_candidates is None:
            markets = self.gamma_client.discover_weather_markets(
                page_size=self.runtime_config.discovery.page_size,
                max_pages=self.runtime_config.discovery.max_pages,
                custom_patterns=self.runtime_config.discovery.weather_patterns,
                event_date=None,
            )
            discovered_by_id = {market.market_group_id: market for market in markets}
        else:
            for candidate_date in date_candidates:
                markets = self.gamma_client.discover_weather_markets(
                    page_size=self.runtime_config.discovery.page_size,
                    max_pages=self.runtime_config.discovery.max_pages,
                    custom_patterns=self.runtime_config.discovery.weather_patterns,
                    event_date=candidate_date.isoformat(),
                )
                for market in markets:
                    discovered_by_id[market.market_group_id] = market
        markets = list(discovered_by_id.values())
        discovered = [self.market_repository.upsert_market(market) for market in markets]
        self.market_repository.mark_all_markets_inactive_except(
            {market.market_group_id for market in discovered}
        )
        return discovered

    def parse_market_rules(self, markets: Iterable[WeatherMarket] | None = None) -> list[WeatherMarket]:
        source_markets = (
            list(markets)
            if markets is not None
            else self.market_repository.list_markets(active_only=True)
        )
        parsed_markets: list[WeatherMarket] = []
        for market in source_markets:
            bucket_labels = [contract.bucket_label for contract in market.contracts if contract.bucket_label]
            if not bucket_labels:
                continue
            fallback_datetime = next(
                (
                    contract.resolution_time or contract.end_time
                    for contract in market.contracts
                    if contract.resolution_time or contract.end_time
                ),
                None,
            )
            rules = parse_market_rules(
                question=market.question,
                rules_text=market.rules_text or "",
                bucket_labels=bucket_labels,
                fallback_datetime=fallback_datetime,
            )
            station = self.station_mapper.resolve_station(rules)
            rules.station = station
            market.parsed_rules = rules
            market.status = MarketStatus.PARSED
            self.station_repository.upsert_station(station)
            parsed_markets.append(self.market_repository.upsert_market(market))
        return self.refresh_market_scope(parsed_markets)

    def refresh_market_scope(
        self,
        markets: Iterable[WeatherMarket] | None = None,
    ) -> list[WeatherMarket]:
        """Recompute active flags using station-local date scope."""

        source_markets = (
            list(markets)
            if markets is not None
            else self.market_repository.list_markets()
        )
        refreshed: list[WeatherMarket] = []
        for market in source_markets:
            market.active = market_is_in_scope(
                market,
                self.runtime_config.discovery.target_date,
                self.settings.default_timezone,
            )
            refreshed.append(self.market_repository.upsert_market(market))
        return refreshed
