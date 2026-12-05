"""Trade filters that reject low-quality execution opportunities."""

from __future__ import annotations

from weather_polymarket_bot.domain.models import OutcomeOrderBook
from weather_polymarket_bot.models.risk.edge_policy import EdgeFilterResult
from weather_polymarket_bot.models.risk.limits import RiskLimits


def trade_rejection_reasons(
    *,
    book: OutcomeOrderBook,
    edge_filter: EdgeFilterResult,
    model_std_c: float,
    minutes_to_resolution: float,
    risk_limits: RiskLimits,
) -> list[str]:
    """Return reasons why an outcome should not be traded."""

    reasons: list[str] = []
    if book.best_ask is None:
        reasons.append("no_ask")
    if book.ask_depth < risk_limits.min_orderbook_depth:
        reasons.append("thin_ask_depth")
    reasons.extend(edge_filter.reasons)
    if model_std_c > risk_limits.max_model_std_c:
        reasons.append("model_uncertainty_too_high")
    if minutes_to_resolution < risk_limits.min_minutes_to_resolution:
        reasons.append("too_close_to_resolution")
    if book.best_bid is not None and book.best_ask is not None:
        spread = book.best_ask - book.best_bid
        if spread > risk_limits.max_spread:
            reasons.append("spread_too_wide")
    return reasons
