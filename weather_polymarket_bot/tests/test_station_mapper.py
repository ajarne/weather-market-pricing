from weather_polymarket_bot.domain.models import MarketRules
from weather_polymarket_bot.integrations.graphcast.station_mapper import StationMapper


def test_station_mapper_resolves_known_station_from_url() -> None:
    rules = MarketRules(
        city="Madrid",
        station_name="Adolfo Suarez Madrid-Barajas Airport Station",
        settlement_source_url="https://www.wunderground.com/history/daily/es/madrid/LEMD",
    )
    station = StationMapper().resolve_station(rules)
    assert station.station_code == "LEMD"
    assert station.timezone == "Europe/Madrid"


def test_station_mapper_falls_back_for_unknown_station() -> None:
    rules = MarketRules(city="Example City", station_name="Example Custom Station")
    station = StationMapper().resolve_station(rules)
    assert station.station_code == "EXAMPLEC"
    assert station.name == "Example Custom Station"


def test_station_mapper_uses_trailing_station_code_from_wunderground_daily_url() -> None:
    rules = MarketRules(
        city="Miami",
        station_name="Miami Intl Airport Station",
        settlement_source_url="https://www.wunderground.com/history/daily/us/fl/miami/KMIA.",
    )
    station = StationMapper().resolve_station(rules)
    assert station.station_code == "KMIA"


def test_station_mapper_uses_noaa_site_query_param() -> None:
    rules = MarketRules(
        city="Tel Aviv",
        station_name="Ben Gurion International Airport",
        settlement_source_url="https://www.weather.gov/wrh/timeseries?site=LLBG",
    )
    station = StationMapper().resolve_station(rules)
    assert station.station_code == "LLBG"
    assert station.timezone == "Asia/Jerusalem"
    assert station.lat is not None
    assert station.lon is not None


def test_station_mapper_enriches_airport_metadata_from_icao_code() -> None:
    rules = MarketRules(
        city="Miami",
        station_name="Miami Intl Airport Station",
        settlement_source_url="https://www.wunderground.com/history/daily/us/fl/miami/KMIA",
    )
    station = StationMapper().resolve_station(rules)
    assert station.station_code == "KMIA"
    assert station.timezone == "America/New_York"
    assert station.lat is not None
    assert station.lon is not None


def test_station_mapper_resolves_hong_kong_observatory_override() -> None:
    rules = MarketRules(
        city="Hong Kong",
        station_name="Hong Kong Observatory",
        settlement_source_url="https://www.weather.gov.hk/en/cis/climat.htm",
    )
    station = StationMapper().resolve_station(rules)
    assert station.station_code == "HONGKONG"
    assert station.timezone == "Asia/Hong_Kong"
    assert station.lat == 22.30194
