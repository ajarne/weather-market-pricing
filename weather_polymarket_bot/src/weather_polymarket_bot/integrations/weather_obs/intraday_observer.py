"""Fetch intraday station observations from settlement-compatible source pages."""

from __future__ import annotations

import logging
import os
from datetime import date, datetime

from dateutil import parser as date_parser

from weather_polymarket_bot.domain.models import IntradayObservation, MarketRules, Station
from weather_polymarket_bot.integrations.geospatial.timezone_utils import to_local_datetime
from weather_polymarket_bot.integrations.weather_obs.weather_gov_scraper import (
    WeatherGovTimeseriesScraper,
)
from weather_polymarket_bot.integrations.weather_obs.wunderground_scraper import WundergroundScraper
from weather_polymarket_bot.utils.clock import ensure_utc, local_today, utc_now

logger = logging.getLogger(__name__)


class SettlementIntradayObserver:
    """Resolve same-day observed maxima from supported settlement sources."""

    def __init__(
        self,
        scraper: WundergroundScraper | None = None,
        weather_gov_scraper: WeatherGovTimeseriesScraper | None = None,
    ) -> None:
        self.scraper = scraper or WundergroundScraper()
        self.weather_gov_scraper = weather_gov_scraper or WeatherGovTimeseriesScraper()

    def fetch_observed_max_so_far(
        self,
        *,
        station: Station,
        market_rules: MarketRules,
        target_date: date,
        now: datetime | None = None,
    ) -> IntradayObservation | None:
        source_url = market_rules.settlement_source_url
        if not source_url:
            return None
        if target_date != local_today(station.timezone, now=now):
            return None
        lowered_source_url = source_url.lower()
        if "wunderground.com" in lowered_source_url:
            return self._fetch_wunderground_observation(
                station=station,
                source_url=source_url,
                target_date=target_date,
                observed_at=utc_now() if now is None else ensure_utc(now),
            )
        if "weather.gov/wrh/timeseries" in lowered_source_url:
            return self._fetch_weather_gov_observation(
                station=station,
                source_url=source_url,
                target_date=target_date,
                observed_at=utc_now() if now is None else ensure_utc(now),
            )
        return None

    def _fetch_wunderground_observation(
        self,
        *,
        station: Station,
        source_url: str,
        target_date: date,
        observed_at: datetime,
    ) -> IntradayObservation | None:
        history_url = self.scraper.build_history_url(source_url, target_date)

        try:
            observed_max_c, basis = self._observed_max_from_current_conditions(
                station=station,
                observed_at=observed_at,
            )
        except Exception:  # pragma: no cover - defensive path around third-party HTML
            logger.warning(
                "Failed to fetch intraday observation",
                extra={
                    "station_code": station.station_code,
                    "target_date": target_date.isoformat(),
                    "history_url": history_url,
                },
                exc_info=True,
            )
            return None
        if observed_max_c is None:
            return None

        return IntradayObservation(
            station_code=station.station_code,
            observed_date=target_date,
            observed_at=observed_at,
            max_temperature_c=observed_max_c,
            source_url=history_url,
            source_family="wunderground",
            raw_payload={"history_url": history_url, "observation_basis": basis},
        )

    def _fetch_weather_gov_observation(
        self,
        *,
        station: Station,
        source_url: str,
        target_date: date,
        observed_at: datetime,
    ) -> IntradayObservation | None:
        try:
            token = os.environ.get("WPB_SYNOPTIC_TOKEN")
            if not token:
                return None
            timeseries_url = self.weather_gov_scraper.build_timeseries_url(station.station_code, token)
            payload = self.weather_gov_scraper.fetch_json(
                timeseries_url,
                headers=self.weather_gov_scraper.build_request_headers(source_url),
            )
            observed_max_c = self._observed_max_from_weather_gov_timeseries(payload, target_date)
        except Exception:  # pragma: no cover - defensive path around third-party APIs
            logger.warning(
                "Failed to fetch weather.gov intraday observation",
                extra={
                    "station_code": station.station_code,
                    "target_date": target_date.isoformat(),
                    "source_url": source_url,
                },
                exc_info=True,
            )
            return None
        if observed_max_c is None:
            return None
        return IntradayObservation(
            station_code=station.station_code,
            observed_date=target_date,
            observed_at=observed_at,
            max_temperature_c=observed_max_c,
            source_url=source_url,
            source_family="weather.gov",
            raw_payload={"observation_basis": "max_air_temp_timeseries"},
        )

    def _observed_max_from_current_conditions(
        self,
        *,
        station: Station,
        observed_at: datetime,
    ) -> tuple[float | None, str | None]:
        api_key = os.environ.get("WPB_WEATHER_COM_KEY")
        if not api_key:
            return None, None

        observation_url = self.scraper.build_current_observation_url(api_key, station.station_code)
        payload = self.scraper.fetch_json(observation_url)
        current_temp_f = self._coerce_float(payload.get("temperature"))
        max_since_7am_f = self._coerce_float(payload.get("temperatureMaxSince7Am"))
        observed_value_f = current_temp_f
        basis = "current_temperature"

        valid_time_local = payload.get("validTimeLocal")
        local_hour = None
        if isinstance(valid_time_local, str):
            local_hour = date_parser.isoparse(valid_time_local).hour
        if local_hour is None:
            local_hour = to_local_datetime(observed_at, station.timezone).hour
        if local_hour >= 7 and max_since_7am_f is not None:
            candidates = [item for item in [current_temp_f, max_since_7am_f] if item is not None]
            if not candidates:
                return None, None
            observed_value_f = max(candidates)
            basis = "temperature_max_since_7am"

        if observed_value_f is None:
            return None, None
        return (observed_value_f - 32.0) * 5.0 / 9.0, basis

    @staticmethod
    def _coerce_float(value: object) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _observed_max_from_weather_gov_timeseries(
        self,
        payload: object,
        target_date: date,
    ) -> float | None:
        if not isinstance(payload, dict):
            return None
        stations = payload.get("STATION")
        if not isinstance(stations, list) or not stations:
            return None
        observations = stations[0].get("OBSERVATIONS")
        if not isinstance(observations, dict):
            return None
        timestamps = observations.get("date_time")
        temperatures = observations.get("air_temp_set_1")
        if not isinstance(timestamps, list) or not isinstance(temperatures, list):
            return None

        observed_values_f: list[float] = []
        for raw_timestamp, raw_temperature in zip(timestamps, temperatures):
            if not isinstance(raw_timestamp, str):
                continue
            temperature_f = self._coerce_float(raw_temperature)
            if temperature_f is None:
                continue
            if date_parser.isoparse(raw_timestamp).date() != target_date:
                continue
            observed_values_f.append(temperature_f)
        if not observed_values_f:
            return None
        return (max(observed_values_f) - 32.0) * 5.0 / 9.0
