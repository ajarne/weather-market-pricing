"""Timezone helpers for station-local daily aggregation."""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

from weather_polymarket_bot.domain.models import ForecastPoint
from weather_polymarket_bot.utils.clock import ensure_utc


def to_local_datetime(value: datetime, timezone_name: str) -> datetime:
    """Convert a UTC datetime to a local timezone."""

    return ensure_utc(value).astimezone(ZoneInfo(timezone_name))


def local_date(value: datetime, timezone_name: str) -> date:
    """Extract the local calendar date for a station timezone."""

    return to_local_datetime(value, timezone_name).date()


def local_hour(value: datetime, timezone_name: str) -> int:
    """Extract the local hour for a station timezone."""

    return to_local_datetime(value, timezone_name).hour


def select_points_for_local_day(
    points: list[ForecastPoint],
    *,
    target_date: date,
    timezone_name: str,
) -> list[ForecastPoint]:
    """Select forecast points whose valid times fall on a station-local day."""

    return [
        point for point in points if local_date(point.valid_time, timezone_name) == target_date
    ]
