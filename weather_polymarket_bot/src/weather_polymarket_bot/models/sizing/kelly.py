"""Conservative fractional Kelly sizing for bucket contracts."""

from __future__ import annotations

from dataclasses import dataclass


def shrink_probability(fair_probability: float, market_probability: float, shrink: float) -> float:
    """Shrink model probabilities toward the market consensus."""

    bounded = min(max(shrink, 0.0), 1.0)
    return fair_probability * (1.0 - bounded) + market_probability * bounded


def kelly_fraction_for_buy(
    *,
    fair_probability: float,
    ask_probability: float,
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
) -> float:
    """Raw full-Kelly fraction for a binary contract bought at ask probability."""

    effective_ask = ask_probability + (fee_bps + slippage_bps) / 10_000.0
    if effective_ask <= 0 or effective_ask >= 1:
        return 0.0
    raw = (fair_probability - effective_ask) / (1.0 - effective_ask)
    return max(0.0, raw)


@dataclass
class FractionalKellySizer:
    """Apply fractional Kelly and portfolio caps."""

    fraction: float = 0.10
    max_fraction: float = 0.25

    def suggested_fraction(
        self,
        *,
        fair_probability: float,
        ask_probability: float,
        fee_bps: float = 0.0,
        slippage_bps: float = 0.0,
    ) -> float:
        raw_fraction = kelly_fraction_for_buy(
            fair_probability=fair_probability,
            ask_probability=ask_probability,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
        )
        return min(raw_fraction * self.fraction, self.max_fraction)

    def suggested_size_usd(
        self,
        *,
        bankroll_usd: float,
        fair_probability: float,
        ask_probability: float,
        fee_bps: float = 0.0,
        slippage_bps: float = 0.0,
    ) -> float:
        fraction = self.suggested_fraction(
            fair_probability=fair_probability,
            ask_probability=ask_probability,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
        )
        return bankroll_usd * fraction
