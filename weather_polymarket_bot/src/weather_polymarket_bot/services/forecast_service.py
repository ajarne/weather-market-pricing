"""Forecast ingestion and feature engineering service."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from weather_polymarket_bot.data.repositories import ForecastRepository, ObservationRepository
from weather_polymarket_bot.domain.enums import MarketStatus
from weather_polymarket_bot.domain.models import (
    FeatureSnapshot,
    ForecastRun,
    WeatherMarket,
)
from weather_polymarket_bot.integrations.graphcast.feature_extractor import (
    GraphCastFeatureExtractor,
)
from weather_polymarket_bot.integrations.graphcast.graphcast_runner import GraphCastRunner
from weather_polymarket_bot.integrations.weather_obs.intraday_observer import (
    SettlementIntradayObserver,
)
from weather_polymarket_bot.utils.temperature import observation_temperature_c


class ForecastService:
    """Fetch GraphCast-style forecasts and convert them into station-day features."""

    def __init__(
        self,
        *,
        forecast_repository: ForecastRepository,
        observation_repository: ObservationRepository,
        graphcast_runner: GraphCastRunner,
        feature_extractor: GraphCastFeatureExtractor,
        intraday_observer: SettlementIntradayObserver | None = None,
    ) -> None:
        self.forecast_repository = forecast_repository
        self.observation_repository = observation_repository
        self.graphcast_runner = graphcast_runner
        self.feature_extractor = feature_extractor
        self.intraday_observer = intraday_observer or SettlementIntradayObserver()

    def fetch_forecast(
        self,
        market: WeatherMarket,
        *,
        init_time: datetime | None = None,
    ) -> ForecastRun:
        if (
            market.parsed_rules is None
            or market.parsed_rules.station is None
            or market.target_date is None
        ):
            raise ValueError(
                "Market must have parsed rules and a resolved station before forecasting"
            )
        run = self.graphcast_runner.fetch_station_forecast(
            market_group_id=market.market_group_id,
            station=market.parsed_rules.station,
            target_date=market.target_date,
            init_time=init_time,
        )
        run.metadata.setdefault("city", market.city)
        run.metadata.setdefault("station_timezone", market.parsed_rules.station.timezone)
        run.metadata.setdefault("settlement_source_url", market.parsed_rules.settlement_source_url)
        market.status = MarketStatus.FORECASTED
        return self.forecast_repository.save_forecast_run(run)

    def compute_features(
        self,
        market: WeatherMarket,
        *,
        init_time: datetime | None = None,
    ) -> FeatureSnapshot:
        if (
            market.parsed_rules is None
            or market.parsed_rules.station is None
            or market.target_date is None
        ):
            raise ValueError(
                "Market must have parsed rules and a resolved station before feature engineering"
            )
        if init_time is None:
            latest_forecast = self.forecast_repository.latest_forecast(market.market_group_id)
            if latest_forecast is None or not self.graphcast_runner.is_current_source_run(
                latest_forecast
            ):
                latest_forecast = self.fetch_forecast(market)
        else:
            latest_forecast = self.fetch_forecast(market, init_time=init_time)
        station_code = market.parsed_rules.station.station_code
        observations = self.observation_repository.list_observations(station_code)
        snapshot = self.feature_extractor.build_feature_snapshot(
            market_group_id=market.market_group_id,
            station=market.parsed_rules.station,
            target_date=market.target_date,
            forecast_run=latest_forecast,
            recent_observations=observations,
        )
        snapshot.metadata.update(
            {
                "city": market.city,
                "station_name": market.parsed_rules.station.name,
                "station_timezone": market.parsed_rules.station.timezone,
                "source_model": latest_forecast.source_model,
                "source_version": latest_forecast.source_version,
                "settlement_source_url": market.parsed_rules.settlement_source_url,
                "bucket_metadata": [
                    bucket.model_dump(mode="json") for bucket in market.parsed_rules.buckets
                ],
                "rounding_metadata": market.parsed_rules.rounding.model_dump(mode="json"),
            }
        )
        settled_observation = next(
            (
                observation
                for observation in observations
                if observation.observed_date == market.target_date
            ),
            None,
        )
        if settled_observation is not None:
            observed_temperature_c = observation_temperature_c(settled_observation)
            snapshot.observed_max_temperature_c = observed_temperature_c
            snapshot.features["observed_max_so_far_c"] = observed_temperature_c
            snapshot.metadata["intraday_observation"] = {
                "station_code": settled_observation.station_code,
                "observed_date": settled_observation.observed_date.isoformat(),
                "max_temperature_c": observed_temperature_c,
                "unit": settled_observation.unit.value,
                "source_url": settled_observation.source_url,
                "source_family": "historical_observation",
            }
        else:
            intraday_observation = self.intraday_observer.fetch_observed_max_so_far(
                station=market.parsed_rules.station,
                market_rules=market.parsed_rules,
                target_date=market.target_date,
            )
            if intraday_observation is not None:
                snapshot.features["observed_max_so_far_c"] = intraday_observation.max_temperature_c
                snapshot.metadata["intraday_observation"] = intraday_observation.model_dump(
                    mode="json"
                )
        return self.forecast_repository.save_feature_snapshot(snapshot)

    def build_training_frame(self, station_code: str | None = None) -> pd.DataFrame:
        feature_frame = self.forecast_repository.feature_frame(station_code)
        observations = self.observation_repository.list_observations(station_code)
        observation_frame = pd.DataFrame.from_records(
            [
                {
                    "station_code": observation.station_code,
                    "target_date": observation.observed_date,
                    "observed_max_temperature_c": observation_temperature_c(observation),
                }
                for observation in observations
            ]
        )
        if feature_frame.empty or observation_frame.empty:
            return pd.DataFrame()
        return feature_frame.merge(
            observation_frame,
            how="inner",
            on=["station_code", "target_date"],
        )
