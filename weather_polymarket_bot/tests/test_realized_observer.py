from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from weather_polymarket_bot.domain.enums import TemperatureUnit
from weather_polymarket_bot.domain.models import MarketRules, Station
from weather_polymarket_bot.integrations.weather_obs.realized_observer import (
    CsvObservationLoader,
    WundergroundRealizedObservationAdapter,
)
from weather_polymarket_bot.integrations.weather_obs.wunderground_scraper import WundergroundScraper


def _wunderground_html() -> str:
    return """
    <html><body>
    <script id="app-root-state" type="application/json">
    {
      "location-point": {
        "u": "https://api.weather.com/v3/location/point?apiKey=demo-key&language=en-US&icaoCode=LFPG&format=json",
        "b": {"location": {"pwsId": "IPARIS123", "ianaTimeZone": "Europe/Paris"}}
      },
      "nearby-stations": {
        "u": "https://api.weather.com/v3/location/near?apiKey=demo-key&product=pws&format=json",
        "b": {
          "location": {
            "stationId": ["IPARIS123", "IPARIS999"],
            "partnerId": ["WU", "WU"],
            "qcStatus": [1, 1]
          }
        }
      }
    }
    </script>
    </body></html>
    """


class FakeWundergroundScraper(WundergroundScraper):
    def __init__(self) -> None:
        self.requested_urls: list[str] = []

    def fetch_html(self, url: str) -> str:
        self.requested_urls.append(url)
        return _wunderground_html()

    def fetch_optional_json(self, url: str):
        self.requested_urls.append(url)
        if "stationId=LFPG" in url:
            return None
        if "stationId=IPARIS123" in url:
            return {
                "observations": [
                    {"metric": {"tempHigh": 18.4}},
                    {"metric": {"tempHigh": 19.1}},
                    {"metric": {"tempHigh": 17.0}},
                ]
            }
        return None


def test_wunderground_realized_adapter_uses_history_api_fallback_station(monkeypatch) -> None:
    monkeypatch.setenv("WPB_WEATHER_COM_KEY", "demo-key")
    adapter = WundergroundRealizedObservationAdapter(scraper=FakeWundergroundScraper())
    station = Station(
        station_code="LFPG",
        name="Paris Charles de Gaulle Airport",
        timezone="Europe/Paris",
        source_page="https://www.wunderground.com/history/daily/fr/paris/LFPG",
    )
    rules = MarketRules(
        station=station,
        settlement_source_url=station.source_page,
        unit=TemperatureUnit.CELSIUS,
    )

    observation = adapter.fetch_daily_observation(
        station=station,
        market_rules=rules,
        observed_date=date(2026, 3, 29),
    )

    assert observation is not None
    assert observation.max_temperature == pytest.approx(19.1)
    assert observation.source_name == "wunderground_weather_com_history_api"
    assert observation.parsing_status == "wunderground_pws_history_fallback"
    assert observation.raw_payload["history_station_id"] == "IPARIS123"
    assert observation.confidence == pytest.approx(0.75)


def test_csv_observation_loader_supports_metadata_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "manual_obs.csv"
    pd.DataFrame(
        [
            {
                "station_code": "LEMD",
                "observed_date": "2026-03-29",
                "max_temperature": 25.5,
                "unit": "C",
                "source_name": "manual_review",
                "confidence": 0.9,
                "parsing_status": "verified_manual_import",
                "source_url": "https://example.test/lemd",
            }
        ]
    ).to_csv(csv_path, index=False)

    observations = CsvObservationLoader().load_csv(
        csv_path,
        unit_column="unit",
        source_name_column="source_name",
        confidence_column="confidence",
        parsing_status_column="parsing_status",
        source_url_column="source_url",
    )

    assert len(observations) == 1
    observation = observations[0]
    assert observation.unit == TemperatureUnit.CELSIUS
    assert observation.source_name == "manual_review"
    assert observation.confidence == pytest.approx(0.9)
    assert observation.parsing_status == "verified_manual_import"
    assert observation.source_url == "https://example.test/lemd"


def test_csv_observation_loader_validates_required_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad_obs.csv"
    pd.DataFrame([{"max_temperature": 25.5}]).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        CsvObservationLoader().load_csv(csv_path)
