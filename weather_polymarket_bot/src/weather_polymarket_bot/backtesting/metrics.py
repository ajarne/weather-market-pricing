"""Performance metrics used by the event-driven simulator."""

from __future__ import annotations

import math

import numpy as np


def max_drawdown(pnl_series: list[float], starting_bankroll: float) -> float:
    bankroll = starting_bankroll
    peak = starting_bankroll
    worst = 0.0
    for pnl in pnl_series:
        bankroll += pnl
        peak = max(peak, bankroll)
        if peak > 0:
            worst = min(worst, (bankroll - peak) / peak)
    return abs(worst)


def sharpe_like(pnl_series: list[float]) -> float:
    if len(pnl_series) < 2:
        return 0.0
    array = np.array(pnl_series, dtype=float)
    std = float(np.std(array, ddof=1))
    if std == 0:
        return 0.0
    return float(np.mean(array) / std * math.sqrt(len(array)))
