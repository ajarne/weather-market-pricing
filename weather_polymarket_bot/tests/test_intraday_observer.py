from datetime import UTC, date, datetime

from weather_polymarket_bot.domain.enums import TemperatureUnit
from weather_polymarket_bot.domain.models import MarketRules, Station
from weather_polymarket_bot.integrations.weather_obs.intraday_observer import (
    SettlementIntradayObserver,
)


class DummyScraper:
    def __init__(self) -> None:
        self.fetched_urls: list[str] = []
        self.json_urls: list[str] = []

    @staticmethod
    def build_history_url(base_source_page: str, observed_date: date) -> str:
        return f"{base_source_page}/date/{observed_date.isoformat()}"

    def fetch_html(self, url: str) -> str:
        self.fetched_urls.append(url)
        return '<script>window.env={"SUN_API_KEY":"demo-key"}</script>'

    @staticmethod
    def extract_sun_api_key(html: str) -> str | None:
        assert 'SUN_API_KEY' in html
        return "demo-key"

    @staticmethod
    def build_current_observation_url(api_key: str, station_code: str) -> str:
        return f"https://api.weather.test/current?apiKey={api_key}&icaoCode={station_code}"

    def fetch_json(self, url: str) -> dict[str, object]:
        self.json_urls.append(url)
        return {
            "temperature": 50.0,
            "temperatureMaxSince7Am": 53.0,
            "validTimeLocal": "2026-03-30T08:30:00+08:00",
        }


class DummyWeatherGovScraper:
    api_key_url = "https://www.weather.gov/source/wrh/apiKey.js"

    @staticmethod
    def fetch_html(url: str) -> str:
        assert url == DummyWeatherGovScraper.api_key_url
        return "var mesoToken='demo-token';"

    @staticmethod
    def extract_meso_token(js_text: str) -> str | None:
        assert "demo-token" in js_text
        return "demo-token"

    @staticmethod
    def build_timeseries_url(station_code: str, token: str, *, recent_minutes: int = 1440) -> str:
        assert token == "demo-token"
        assert recent_minutes == 1440
        return f"https://api.synopticdata.test/timeseries?station={station_code}"

    @staticmethod
    def build_request_headers(source_url: str) -> dict[str, str]:
        return {"Referer": source_url}

    @staticmethod
    def fetch_json(url: str, *, headers: dict[str, str] | None = None) -> dict[str, object]:
        assert url == "https://api.synopticdata.test/timeseries?station=LLBG"
        assert headers == {"Referer": "https://www.weather.gov/wrh/timeseries?site=LLBG"}
        return {
            "STATION": [
                {
                    "OBSERVATIONS": {
                        "date_time": [
                            "2026-03-29T23:50:00+03:00",
                            "2026-03-30T00:20:00+03:00",
                            "2026-03-30T01:20:00+03:00",
                        ],
                        "air_temp_set_1": [54.0, 55.4, 57.2],
                    }
                }
            ]
        }


def test_intraday_observer_fetches_same_day_wunderground_max(monkeypatch) -> None:
    monkeypatch.setenv("WPB_WEATHER_COM_KEY", "demo-key")
    observer = SettlementIntradayObserver(scraper=DummyScraper())
    station = Station(
        station_code="ZUUU",
        name="Chengdu Shuangliu International Airport",
        timezone="Asia/Shanghai",
    )
    rules = MarketRules(
        station=station,
        settlement_source_url="https://www.wunderground.com/history/daily/cn/chengdu/ZUUU",
        unit=TemperatureUnit.CELSIUS,
    )

    observation = observer.fetch_observed_max_so_far(
        station=station,
        market_rules=rules,
        target_date=date(2026, 3, 30),
        now=datetime(2026, 3, 30, 4, 0, tzinfo=UTC),
    )

    assert observation is not None
    assert round(observation.max_temperature_c, 3) == 11.667
    assert observation.source_family == "wunderground"
    assert observation.source_url == "https://www.wunderground.com/history/daily/cn/chengdu/ZUUU/date/2026-03-30"
    assert observation.raw_payload["observation_basis"] == "temperature_max_since_7am"


def test_intraday_observer_skips_markets_outside_station_local_today() -> None:
    observer = SettlementIntradayObserver(scraper=DummyScraper())
    station = Station(
        station_code="RJTT",
        name="Tokyo Haneda Airport",
        timezone="Asia/Tokyo",
    )
    rules = MarketRules(
        station=station,
        settlement_source_url="https://www.wunderground.com/history/daily/jp/tokyo/RJTT",
        unit=TemperatureUnit.CELSIUS,
    )

    observation = observer.fetch_observed_max_so_far(
        station=station,
        market_rules=rules,
        target_date=date(2026, 3, 29),
        now=datetime(2026, 3, 30, 4, 0, tzinfo=UTC),
    )

    assert observation is None


def test_intraday_observer_fetches_weather_gov_timeseries_max(monkeypatch) -> None:
    monkeypatch.setenv("WPB_SYNOPTIC_TOKEN", "demo-token")
    observer = SettlementIntradayObserver(
        scraper=DummyScraper(),
        weather_gov_scraper=DummyWeatherGovScraper(),
    )
    station = Station(
        station_code="LLBG",
        name="Ben Gurion International Airport",
        timezone="Asia/Jerusalem",
    )
    rules = MarketRules(
        station=station,
        settlement_source_url="https://www.weather.gov/wrh/timeseries?site=LLBG",
        unit=TemperatureUnit.CELSIUS,
    )

    observation = observer.fetch_observed_max_so_far(
        station=station,
        market_rules=rules,
        target_date=date(2026, 3, 30),
        now=datetime(2026, 3, 30, 1, 0, tzinfo=UTC),
    )

    assert observation is not None
    assert round(observation.max_temperature_c, 3) == 14.0
    assert observation.source_family == "weather.gov"
    assert observation.raw_payload["observation_basis"] == "max_air_temp_timeseries"
