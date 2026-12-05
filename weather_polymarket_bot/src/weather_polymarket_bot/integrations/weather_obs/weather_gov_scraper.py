"""Helpers for weather.gov WRH timeseries station pages."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import httpx

from weather_polymarket_bot.utils.retry import retry


class WeatherGovTimeseriesScraper:
    """Fetch observation data for WRH timeseries-backed stations."""

    def __init__(self, timeout_seconds: float = 20.0) -> None:
        self.client = httpx.Client(timeout=timeout_seconds)

    @retry(exceptions=(httpx.HTTPError,), attempts=3)
    def fetch_html(self, url: str) -> str:
        response = self.client.get(url)
        response.raise_for_status()
        return response.text

    @retry(exceptions=(httpx.HTTPError,), attempts=3)
    def fetch_json(self, url: str, *, headers: dict[str, str] | None = None) -> Any:
        response = self.client.get(url, headers=headers)
        response.raise_for_status()
        return response.json()

    @staticmethod
    def build_timeseries_url(station_code: str, token: str, *, recent_minutes: int = 1440) -> str:
        return (
            "https://api.synopticdata.com/v2/stations/timeseries"
            f"?STID={station_code}"
            "&showemptystations=1"
            "&units=temp|F,speed|mph,english"
            f"&recent={recent_minutes}"
            "&complete=1"
            f"&token={token}"
            "&obtimezone=local"
        )

    @staticmethod
    def build_historical_timeseries_url(
        station_code: str,
        token: str,
        *,
        start_local: datetime,
        end_local: datetime,
    ) -> str:
        start_value = start_local.strftime("%Y%m%d%H%M")
        end_value = end_local.strftime("%Y%m%d%H%M")
        return (
            "https://api.synopticdata.com/v2/stations/timeseries"
            f"?STID={station_code}"
            "&showemptystations=1"
            "&units=temp|F,speed|mph,english"
            f"&start={start_value}"
            f"&end={end_value}"
            "&complete=1"
            f"&token={token}"
            "&obtimezone=local"
        )

    @staticmethod
    def build_request_headers(source_url: str) -> dict[str, str]:
        return {"User-Agent": "weather-market-pricing"}
