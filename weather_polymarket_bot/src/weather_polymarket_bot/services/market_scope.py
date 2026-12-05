"""Helpers for discovery windows and station-local market scoping."""

from __future__ import annotations

from datetime import date, datetime, timedelta

from weather_polymarket_bot.domain.models import WeatherMarket
from weather_polymarket_bot.utils.clock import local_today


def discovery_date_candidates(
    selector: str | None,
    default_timezone: str,
    *,
    now: datetime | None = None,
) -> list[date] | None:
    """Return event dates to query for a discovery selector.

    For ``today`` we widen discovery to the adjacent calendar days so markets can
    roll across timezones before the operator's default timezone changes.
    """

    normalized = _normalize_selector(selector)
    if normalized is None:
        return None
    if normalized == "today":
        anchor = local_today(default_timezone, now=now)
        return [anchor - timedelta(days=1), anchor, anchor + timedelta(days=1)]
    return [date.fromisoformat(normalized)]


def market_scope_date(
    market: WeatherMarket,
    default_timezone: str,
    *,
    now: datetime | None = None,
) -> date:
    """Return the market's current local date based on its settlement station."""

    timezone_name = default_timezone
    if market.parsed_rules is not None and market.parsed_rules.station is not None:
        timezone_name = market.parsed_rules.station.timezone
    return local_today(timezone_name, now=now)


def market_is_in_scope(
    market: WeatherMarket,
    selector: str | None,
    default_timezone: str,
    *,
    now: datetime | None = None,
) -> bool:
    """Return whether a market belongs to the current working set."""

    if market.closed:
        return False
    if not market.active:
        return False
    normalized = _normalize_selector(selector)
    if normalized is None:
        return True
    if market.target_date is None:
        return True
    if normalized == "today":
        return market.target_date == market_scope_date(
            market,
            default_timezone,
            now=now,
        )
    return market.target_date == date.fromisoformat(normalized)


def filter_markets_in_scope(
    markets: list[WeatherMarket],
    selector: str | None,
    default_timezone: str,
    *,
    now: datetime | None = None,
) -> list[WeatherMarket]:
    """Filter markets to the current discovery/execution scope."""

    return [
        market
        for market in markets
        if market_is_in_scope(
            market,
            selector,
            default_timezone,
            now=now,
        )
    ]


def _normalize_selector(selector: str | None) -> str | None:
    if selector is None:
        return None
    normalized = selector.strip().lower()
    if not normalized or normalized == "all":
        return None
    return normalized
