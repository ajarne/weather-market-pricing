"""Risk limits applied before order sizing is accepted."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RiskLimits:
    """Portfolio and market-level exposure caps."""

    bankroll_usd: float = 10_000.0
    kelly_fraction: float = 0.10
    max_kelly_fraction: float = 0.25
    max_position_fraction: float = 0.02
    max_city_day_fraction: float = 0.05
    max_total_exposure_fraction: float = 0.20
    edge_policy: str = "hybrid"
    min_edge_threshold: float = 0.03
    min_net_ev_threshold: float = 0.0
    standard_absolute_edge_floor: float = 0.01
    cheap_tail_absolute_edge_floor: float = 0.005
    min_relative_edge_threshold: float = 0.08
    cheap_tail_min_relative_edge_threshold: float = 0.25
    cheap_tail_price_cutoff: float = 0.10
    low_uncertainty_std_c: float = 1.5
    medium_uncertainty_std_c: float = 2.5
    medium_uncertainty_multiplier: float = 1.5
    high_uncertainty_multiplier: float = 2.0
    coarse_uncertainty_multiplier: float = 1.5
    min_orderbook_depth: float = 50.0
    max_spread: float = 0.08
    max_model_std_c: float = 4.0
    min_minutes_to_resolution: int = 180

    def capped_position_size(self, requested_size_usd: float) -> float:
        return min(requested_size_usd, self.bankroll_usd * self.max_position_fraction)
