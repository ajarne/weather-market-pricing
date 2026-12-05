from datetime import UTC, date, datetime

from weather_polymarket_bot.domain.models import MarketRules, Station, WeatherMarket
from weather_polymarket_bot.services.market_scope import (
    discovery_date_candidates,
    market_is_in_scope,
)


def test_discovery_date_candidates_expand_today_window() -> None:
    candidates = discovery_date_candidates(
        "today",
        "Europe/Madrid",
        now=datetime(2026, 3, 29, 12, 0, tzinfo=UTC),
    )

    assert candidates == [
        date(2026, 3, 28),
        date(2026, 3, 29),
        date(2026, 3, 30),
    ]


def test_market_scope_uses_station_local_calendar_day() -> None:
    now = datetime(2026, 3, 29, 16, 30, tzinfo=UTC)
    tokyo_market = WeatherMarket(
        market_group_id="tokyo-2026-03-29",
        question="Highest temperature in Tokyo on March 29?",
        active=True,
        closed=False,
        parsed_rules=MarketRules(
            city="Tokyo",
            target_date=date(2026, 3, 29),
            station=Station(
                station_code="RJTT",
                name="Tokyo Haneda Airport",
                timezone="Asia/Tokyo",
            ),
        ),
    )
    madrid_market = WeatherMarket(
        market_group_id="madrid-2026-03-29",
        question="Highest temperature in Madrid on March 29?",
        active=True,
        closed=False,
        parsed_rules=MarketRules(
            city="Madrid",
            target_date=date(2026, 3, 29),
            station=Station(
                station_code="LEMD",
                name="Adolfo Suarez Madrid-Barajas Airport Station",
                timezone="Europe/Madrid",
            ),
        ),
    )

    assert (
        market_is_in_scope(
            tokyo_market,
            "today",
            "Europe/Madrid",
            now=now,
        )
        is False
    )
    assert (
        market_is_in_scope(
            madrid_market,
            "today",
            "Europe/Madrid",
            now=now,
        )
        is True
    )


def test_market_scope_excludes_inactive_market_even_when_date_matches() -> None:
    now = datetime(2026, 3, 31, 20, 0, tzinfo=UTC)
    market = WeatherMarket(
        market_group_id="toronto-2026-03-31",
        question="Highest temperature in Toronto on March 31?",
        active=False,
        closed=False,
        parsed_rules=MarketRules(
            city="Toronto",
            target_date=date(2026, 3, 31),
            station=Station(
                station_code="CYYZ",
                name="Toronto Pearson",
                timezone="America/Toronto",
            ),
        ),
    )

    assert market_is_in_scope(market, "today", "Europe/Madrid", now=now) is False
