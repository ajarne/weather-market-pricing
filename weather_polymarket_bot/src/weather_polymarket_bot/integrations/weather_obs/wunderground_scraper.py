"""Settlement-source helpers for Wunderground station history pages."""

from __future__ import annotations

import json
import re
from urllib.parse import urlsplit
from datetime import date
from typing import Any

import httpx

from weather_polymarket_bot.domain.enums import TemperatureUnit
from weather_polymarket_bot.utils.retry import retry


class WundergroundScraper:
    """Fetch Wunderground history pages and the underlying weather.com history API."""

    app_state_pattern = re.compile(
        r'<script id="app-root-state" type="application/json">(?P<payload>.*?)</script>',
        re.DOTALL,
    )

    def __init__(self, timeout_seconds: float = 20.0) -> None:
        self.client = httpx.Client(
            timeout=timeout_seconds,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "text/html,application/json",
                "Accept-Language": "en-US,en;q=0.9",
            },
            follow_redirects=False,
        )

    @retry(exceptions=(httpx.HTTPError,), attempts=3)
    def fetch_html(self, url: str) -> str:
        page = urlsplit(url)
        if page.scheme != "https" or page.hostname not in {"www.wunderground.com", "wunderground.com"} or page.port not in {None, 443} or page.username or page.password:
            raise ValueError("Expected an HTTPS Wunderground station page")
        response = self.client.get(url)
        response.raise_for_status()
        return response.text

    @retry(exceptions=(httpx.HTTPError,), attempts=3)
    def fetch_json(self, url: str) -> Any:
        response = self.client.get(url)
        response.raise_for_status()
        return response.json()

    @retry(exceptions=(httpx.HTTPError,), attempts=3)
    def fetch_optional_json(self, url: str) -> Any | None:
        response = self.client.get(url)
        if response.status_code in {204, 404}:
            return None
        response.raise_for_status()
        if not response.text.strip():
            return None
        return response.json()

    @staticmethod
    def build_history_url(base_source_page: str, observed_date: date) -> str:
        base = base_source_page.rstrip("/")
        if "/date/" in base:
            return base
        return f"{base}/date/{observed_date.isoformat()}"

    @staticmethod
    def build_history_api_url(
        station_id: str,
        observed_date: date,
        *,
        unit: TemperatureUnit,
        api_key: str | None = None,
    ) -> str:
        api_unit = "e" if unit == TemperatureUnit.FAHRENHEIT else "m"
        if not api_key:
            raise ValueError("A Weather.com API key is required")
        return (
            "https://api.weather.com/v2/pws/history/all"
            f"?stationId={station_id}"
            "&format=json"
            f"&units={api_unit}"
            f"&date={observed_date.strftime('%Y%m%d')}"
            f"&apiKey={api_key}"
        )

    @staticmethod
    def build_current_observation_url(api_key: str, station_code: str) -> str:
        return (
            "https://api.weather.com/v3/wx/observations/current"
            f"?apiKey={api_key}&language=en-US&units=e&format=json&icaoCode={station_code}"
        )

    @classmethod
    def extract_app_root_state(cls, html: str) -> dict[str, Any]:
        match = cls.app_state_pattern.search(html)
        if match is None:
            raise ValueError("Wunderground app-root-state payload not found")
        return json.loads(match.group("payload"))

    @classmethod
    def _iter_state_entries(
        cls,
        html: str,
    ) -> list[tuple[str, Any]]:
        state = cls.extract_app_root_state(html)
        entries: list[tuple[str, Any]] = []
        for value in state.values():
            if not isinstance(value, dict):
                continue
            payload = value.get("value", value.get("b"))
            url = value.get("url", value.get("u"))
            if isinstance(url, str):
                entries.append((url, payload))
        return entries

    @classmethod
    def extract_location_point_payload(cls, html: str) -> dict[str, Any] | None:
        for url, payload in cls._iter_state_entries(html):
            if "v3/location/point" not in url:
                continue
            if not isinstance(payload, dict):
                continue
            location = payload.get("location")
            if isinstance(location, dict):
                return location
        return None

    @classmethod
    def extract_nearby_station_ids(cls, html: str) -> list[str]:
        candidates: list[str] = []
        for url, payload in cls._iter_state_entries(html):
            if "v3/location/near" not in url:
                continue
            if not isinstance(payload, dict):
                continue
            location = payload.get("location")
            if not isinstance(location, dict):
                continue
            station_ids = location.get("stationId")
            partner_ids = location.get("partnerId")
            qc_statuses = location.get("qcStatus")
            if not isinstance(station_ids, list):
                continue
            for index, station_id in enumerate(station_ids):
                if not isinstance(station_id, str):
                    continue
                partner_id = (
                    partner_ids[index]
                    if isinstance(partner_ids, list) and index < len(partner_ids)
                    else None
                )
                qc_status = (
                    qc_statuses[index]
                    if isinstance(qc_statuses, list) and index < len(qc_statuses)
                    else None
                )
                if partner_id not in {None, "WU"}:
                    continue
                if qc_status not in {None, 1}:
                    continue
                candidates.append(station_id)
        return _dedupe(candidates)

    @classmethod
    def extract_pws_id(cls, html: str) -> str | None:
        location = cls.extract_location_point_payload(html)
        if location is None:
            return None
        raw_value = location.get("pwsId")
        if raw_value is None:
            return None
        value = str(raw_value).strip()
        return value or None

    @classmethod
    def extract_history_station_candidates(
        cls,
        html: str,
        station_code: str,
    ) -> list[str]:
        candidates = [station_code]
        pws_id = cls.extract_pws_id(html)
        if pws_id:
            candidates.append(pws_id)
        candidates.extend(cls.extract_nearby_station_ids(html))
        return _dedupe(candidates)

    @staticmethod
    def extract_daily_max_temperature_from_history_payload(
        payload: Any,
        unit: TemperatureUnit,
    ) -> float | None:
        if not isinstance(payload, dict):
            return None
        observations = payload.get("observations")
        if not isinstance(observations, list):
            return None
        values: list[float] = []
        for observation in observations:
            if not isinstance(observation, dict):
                continue
            resolved = _extract_temp_high(observation, unit)
            if resolved is not None:
                values.append(resolved)
        if not values:
            return None
        return max(values)


def _extract_temp_high(
    observation: dict[str, Any],
    unit: TemperatureUnit,
) -> float | None:
    preferred_block = "metric" if unit == TemperatureUnit.CELSIUS else "imperial"
    fallback_block = "imperial" if preferred_block == "metric" else "metric"
    preferred_value = _extract_temp_high_from_block(observation.get(preferred_block))
    if preferred_value is not None:
        return preferred_value
    fallback_value = _extract_temp_high_from_block(observation.get(fallback_block))
    if fallback_value is None:
        return None
    if unit == TemperatureUnit.CELSIUS:
        return (fallback_value - 32.0) * 5.0 / 9.0
    return fallback_value * 9.0 / 5.0 + 32.0


def _extract_temp_high_from_block(block: Any) -> float | None:
    if not isinstance(block, dict):
        return None
    raw_value = block.get("tempHigh")
    if raw_value is None:
        return None
    try:
        return float(raw_value)
    except (TypeError, ValueError):
        return None


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        normalized = value.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(normalized)
    return ordered
