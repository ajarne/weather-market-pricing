"""Pipeline entry point for settlement checks against station observations."""

from __future__ import annotations

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import MarketRepository, ObservationRepository
from weather_polymarket_bot.services.market_scope import filter_markets_in_scope
from weather_polymarket_bot.utils.temperature import (
    observation_temperature_c,
    observation_temperature_in_unit,
)


def run(settings: AppSettings, runtime_config: RuntimeConfig) -> list[dict[str, object]]:
    init_db(settings)
    with session_scope(settings) as session:
        market_repo = MarketRepository(session)
        observation_repo = ObservationRepository(session)
        results: list[dict[str, object]] = []
        markets = filter_markets_in_scope(
            market_repo.list_markets_with_rules(active_only=False),
            runtime_config.discovery.target_date,
            settings.default_timezone,
        )
        for market in markets:
            if (
                market.parsed_rules is None
                or market.parsed_rules.station is None
                or market.target_date is None
            ):
                continue
            observations = observation_repo.list_observations(
                market.parsed_rules.station.station_code
            )
            target_observation = next(
                (item for item in observations if item.observed_date == market.target_date),
                None,
            )
            if target_observation is None:
                continue
            settled_label = next(
                (
                    bucket.display_label
                    for bucket in market.parsed_rules.buckets
                    if bucket.contains(
                        observation_temperature_in_unit(target_observation, bucket.unit),
                        market.parsed_rules.rounding,
                    )
                ),
                None,
            )
            results.append(
                {
                    "market_group_id": market.market_group_id,
                    "target_date": market.target_date.isoformat(),
                    "station_code": market.parsed_rules.station.station_code,
                    "realized_temperature_c": observation_temperature_c(target_observation),
                    "settled_label": settled_label,
                }
            )
        return results
