"""Helpers for converting raw CLOB payloads into typed order book models."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from dateutil import parser as date_parser

from weather_polymarket_bot.domain.models import OrderLevel, OutcomeOrderBook


def parse_levels(levels: list[dict[str, Any]] | None, *, descending: bool) -> list[OrderLevel]:
    """Normalize raw price levels into sorted order levels."""

    if not levels:
        return []
    parsed = [
        OrderLevel(price=float(level["price"]), size=float(level.get("size", 0.0)))
        for level in levels
        if level.get("price") is not None
    ]
    return sorted(parsed, key=lambda level: level.price, reverse=descending)


def parse_timestamp(value: Any) -> datetime | None:
    """Parse order book timestamps when provided."""

    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        timestamp = float(value)
        if timestamp > 1e14:
            timestamp /= 1_000_000.0
        elif timestamp > 1e11:
            timestamp /= 1_000.0
        return datetime.fromtimestamp(timestamp, tz=UTC)
    raw = str(value).strip()
    if raw.isdigit():
        return parse_timestamp(int(raw))
    return date_parser.parse(raw)


def build_outcome_orderbook(
    *,
    market_id: str,
    token_id: str,
    outcome_label: str,
    payload: dict[str, Any],
) -> OutcomeOrderBook:
    """Convert a raw CLOB book payload into a typed outcome order book."""

    return OutcomeOrderBook(
        market_id=market_id,
        token_id=token_id,
        outcome_label=outcome_label,
        bids=parse_levels(payload.get("bids"), descending=True),
        asks=parse_levels(payload.get("asks"), descending=False),
        timestamp=parse_timestamp(payload.get("timestamp") or payload.get("ts")),
    )


def best_executable_price(levels: list[OrderLevel], desired_notional: float) -> float | None:
    """Compute the size-weighted fill price at a target notional depth."""

    if not levels or desired_notional <= 0:
        return None
    filled = 0.0
    notional = 0.0
    for level in levels:
        take = min(desired_notional - filled, level.size)
        filled += take
        notional += take * level.price
        if filled >= desired_notional:
            break
    if filled <= 0:
        return None
    return notional / filled


def total_depth(levels: list[OrderLevel]) -> float:
    """Return cumulative size for one side of the book."""

    return sum(level.size for level in levels)
