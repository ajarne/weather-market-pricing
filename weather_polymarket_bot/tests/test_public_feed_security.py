import logging
from datetime import date

import pytest

from weather_polymarket_bot.domain.enums import TemperatureUnit
from weather_polymarket_bot.integrations.weather_obs.wunderground_scraper import WundergroundScraper
from weather_polymarket_bot.utils.logging import JsonFormatter


def test_missing_weather_credential_fails_closed():
    with pytest.raises(ValueError, match="API key"):
        WundergroundScraper.build_history_api_url("SAMPLE", date(2026, 1, 1), unit=TemperatureUnit.CELSIUS)


def test_api_urls_do_not_leak_query_credentials_into_logs():
    record = logging.LogRecord("test", 20, "", 1, "request ?apiKey=demo-value&units=e", (), None)
    record.source_url = "https://example.test/?token=demo-value"
    assert "demo-value" not in JsonFormatter().format(record)


def test_untrusted_station_page_is_rejected_before_fetch():
    with pytest.raises(ValueError, match="station page"):
        WundergroundScraper().fetch_html("https://example.test/path/wunderground.com")
