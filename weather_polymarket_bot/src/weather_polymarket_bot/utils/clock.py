"""Time utilities."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo


def utc_now() -> datetime:
    """Return the current UTC time."""

    return datetime.now(tz=UTC)


def ensure_utc(value: datetime) -> datetime:
    """Attach or convert a datetime to UTC."""

    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def localize(value: datetime, timezone_name: str) -> datetime:
    """Convert a UTC datetime into a local timezone."""

    return ensure_utc(value).astimezone(ZoneInfo(timezone_name))


def local_today(timezone_name: str, *, now: datetime | None = None) -> date:
    """Return today's date in the configured local timezone."""

    if now is None:
        return datetime.now(ZoneInfo(timezone_name)).date()
    return ensure_utc(now).astimezone(ZoneInfo(timezone_name)).date()


def resolve_target_date(selector: str | None, timezone_name: str) -> date | None:
    """Resolve a date selector into a concrete date."""

    if selector is None:
        return None
    normalized = selector.strip().lower()
    if not normalized or normalized == "all":
        return None
    if normalized == "today":
        return local_today(timezone_name)
    return date.fromisoformat(selector)


def local_day_window(target_date: date, timezone_name: str) -> tuple[datetime, datetime]:
    """Return the UTC window covering a station-local calendar day."""

    tz = ZoneInfo(timezone_name)
    local_start = datetime.combine(target_date, datetime.min.time(), tzinfo=tz)
    local_end = local_start + timedelta(days=1)
    return local_start.astimezone(UTC), local_end.astimezone(UTC)
