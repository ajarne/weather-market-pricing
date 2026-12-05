"""Station resolution from market rules to canonical station metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, urlparse

import airportsdata

from weather_polymarket_bot.domain.enums import TemperatureUnit
from weather_polymarket_bot.domain.models import MarketRules, Station

AIRPORT_DB = airportsdata.load()


@dataclass
class _KnownStation:
    """Lightweight station metadata for non-airport locations."""

    lat: float | None
    lon: float | None
    timezone: str


KNOWN_STATIONS: dict[str, _KnownStation] = {
    "HONGKONG": _KnownStation(lat=22.30194, lon=114.17417, timezone="Asia/Hong_Kong"),
}

_WUNDERGROUND_PATTERN = re.compile(
    r"wunderground\.com/history/daily/[a-z]{2}/[^/]+/([A-Z0-9]+)\.?$"
)
_WEATHER_GOV_SITE_PATTERN = re.compile(r"[?&]site=([A-Z0-9]+)", re.IGNORECASE)

_HONG_KONG_NAMES = {"hong kong observatory", "hk observatory"}


class StationMapper:
    """Resolve a settlement station from parsed market rules."""

    def __init__(self, runtime_config: Any | None = None) -> None:
        self.runtime_config = runtime_config

    def resolve_station(self, rules: MarketRules) -> Station:
        station_code = self._extract_station_code(rules)
        name = rules.station_name or rules.city or station_code
        timezone = "UTC"
        lat: float | None = None
        lon: float | None = None
        icao: str | None = None
        unit = TemperatureUnit.CELSIUS

        # Check Hong Kong special case.
        if name and name.strip().lower() in _HONG_KONG_NAMES:
            known = KNOWN_STATIONS["HONGKONG"]
            return Station(
                station_code="HONGKONG",
                name=name,
                lat=known.lat,
                lon=known.lon,
                timezone=known.timezone,
                source_page=rules.settlement_source_url,
                unit=unit,
            )

        # Enrich from airports database.
        airport = AIRPORT_DB.get(station_code)
        if airport is not None:
            lat = airport.get("lat")
            lon = airport.get("lon")
            timezone = airport.get("tz", "UTC")
            icao = station_code
            if not name or name == station_code:
                name = airport.get("name", station_code)

        # Check known stations table.
        known_station = KNOWN_STATIONS.get(station_code)
        if known_station is not None and lat is None:
            lat = known_station.lat
            lon = known_station.lon
            timezone = known_station.timezone

        return Station(
            station_code=station_code,
            name=name,
            lat=lat,
            lon=lon,
            timezone=timezone,
            source_page=rules.settlement_source_url,
            unit=unit,
            icao=icao,
        )

    def _extract_station_code(self, rules: MarketRules) -> str:
        url = rules.settlement_source_url or ""

        # Try Wunderground URL pattern.
        match = _WUNDERGROUND_PATTERN.search(url)
        if match:
            return match.group(1).rstrip(".")

        # Try Weather.gov site= query parameter.
        match = _WEATHER_GOV_SITE_PATTERN.search(url)
        if match:
            return match.group(1).upper()

        # Try generic URL path for ICAO-like code.
        if url:
            parsed = urlparse(url)
            path_parts = [p for p in parsed.path.rstrip("/").split("/") if p]
            if path_parts:
                candidate = path_parts[-1].rstrip(".").upper()
                if 3 <= len(candidate) <= 6 and candidate.isalnum():
                    return candidate

        # Fallback: generate from city name.
        city = rules.city or ""
        if city:
            sanitized = re.sub(r"[^A-Za-z]", "", city).upper()
            return sanitized[:8] if sanitized else "UNKNOWN"

        return "UNKNOWN"
