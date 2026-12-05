from datetime import date

from weather_polymarket_bot.domain.enums import TemperatureUnit
from weather_polymarket_bot.integrations.polymarket.market_parser import parse_market_rules


def test_parse_market_rules_extracts_station_and_buckets() -> None:
    rules_text = """
    This market will resolve according to the highest temperature recorded at the
    Adolfo Suarez Madrid-Barajas Airport Station.
    Settlement source: https://www.wunderground.com/history/daily/es/madrid/LEMD
    Temperatures are measured in whole degrees Celsius.
    """
    parsed = parse_market_rules(
        question="Highest temperature in Madrid on July 14, 2026?",
        rules_text=rules_text,
        bucket_labels=["27°C or below", "28°C", "29-30°C", "31°C+"],
    )
    assert parsed.city == "Madrid"
    assert parsed.target_date == date(2026, 7, 14)
    assert parsed.station_name == "Adolfo Suarez Madrid-Barajas Airport Station"
    assert parsed.settlement_source_url == "https://www.wunderground.com/history/daily/es/madrid/LEMD"
    assert parsed.rounding.mode == "whole_degree"
    assert parsed.buckets[1].is_exact_value is True
    assert parsed.buckets[2].lower_bound == 29
    assert parsed.buckets[2].upper_bound == 30


def test_parse_market_rules_prefers_bucket_units_over_toggle_text() -> None:
    rules_text = """
    This market will resolve to the temperature range that contains the highest temperature
    recorded at the Esenboga Intl Airport Station in degrees Celsius on 29 Mar '26.

    To toggle between Fahrenheit and Celsius, click the gear icon next to the search bar and
    switch the Temperature setting between F and C.

    The resolution source for this market measures temperatures to whole degrees Celsius.
    Settlement source: https://www.wunderground.com/history/daily/tr/cubuk/LTAC.
    """
    parsed = parse_market_rules(
        question="Highest temperature in Ankara on March 29, 2026?",
        rules_text=rules_text,
        bucket_labels=["4C or below", "5C", "6C", "7C or higher"],
    )
    assert parsed.unit == TemperatureUnit.CELSIUS
    assert parsed.settlement_source_url == "https://www.wunderground.com/history/daily/tr/cubuk/LTAC"


def test_parse_market_rules_extracts_noaa_airport_station_name() -> None:
    rules_text = """
    This market will resolve to the temperature range that contains the highest temperature
    recorded by NOAA at the Ben Gurion International Airport in degrees Celsius on 29 Mar '26.

    The resolution source for this market will be information from NOAA, specifically the
    highest reading under the "Temp" column once information is finalized, available here:
    https://www.weather.gov/wrh/timeseries?site=LLBG
    """
    parsed = parse_market_rules(
        question="Highest temperature in Tel Aviv on March 29, 2026?",
        rules_text=rules_text,
        bucket_labels=["16C or below", "17C", "18C or higher"],
    )
    assert parsed.station_name == "Ben Gurion International Airport"
    assert parsed.settlement_source_url == "https://www.weather.gov/wrh/timeseries?site=LLBG"
