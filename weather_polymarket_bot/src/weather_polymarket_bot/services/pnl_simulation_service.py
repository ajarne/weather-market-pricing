"""Historical P&L simulation that replays past markets with archived signals.

WHY THIS MATTERS:
- Without a proper P&L simulation, risk parameters (Kelly fraction, edge thresholds)
  are tuned by intuition rather than data.
- This service answers the critical question: "If I'd run this bot for the last N days
  with these exact settings, what would my equity curve look like?"
- Outputs Sharpe ratio, max drawdown, hit rate, and per-station breakdowns — the
  metrics needed to confidently size real capital.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from math import sqrt
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SimulatedTrade:
    """One historical trade with realized outcome."""

    market_group_id: str
    outcome_label: str
    station_code: str
    target_date: date
    entry_price: float
    size_usd: float
    fair_probability: float
    realized_outcome: bool
    pnl: float
    created_at: datetime | None = None


@dataclass
class EquityPoint:
    """One point on the equity curve."""

    date: date
    equity: float
    daily_pnl: float
    cumulative_pnl: float
    trade_count: int
    win_count: int


@dataclass
class PnlSimulationResult:
    """Full P&L simulation output with metrics and equity curve."""

    total_pnl: float = 0.0
    total_return: float = 0.0
    trade_count: int = 0
    win_count: int = 0
    loss_count: int = 0
    hit_rate: float = 0.0
    average_pnl_per_trade: float = 0.0
    average_win: float = 0.0
    average_loss: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    profit_factor: float = 0.0
    calmar_ratio: float = 0.0
    best_day: float = 0.0
    worst_day: float = 0.0
    equity_curve: list[EquityPoint] = field(default_factory=list)
    trades: list[SimulatedTrade] = field(default_factory=list)
    by_station: dict[str, dict[str, Any]] = field(default_factory=dict)
    by_month: dict[int, dict[str, Any]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class PnlSimulationService:
    """Replay historical signals against realized outcomes to compute P&L metrics."""

    def __init__(self, *, initial_bankroll: float = 10_000.0) -> None:
        self.initial_bankroll = initial_bankroll

    def simulate(
        self,
        trades: list[SimulatedTrade],
    ) -> PnlSimulationResult:
        if not trades:
            return PnlSimulationResult(metadata={"initial_bankroll": self.initial_bankroll})

        sorted_trades = sorted(trades, key=lambda t: t.target_date)
        equity_curve = self._build_equity_curve(sorted_trades)
        daily_pnls = [point.daily_pnl for point in equity_curve]
        max_drawdown, max_drawdown_pct = self._compute_drawdown(equity_curve)

        wins = [t for t in sorted_trades if t.pnl > 0]
        losses = [t for t in sorted_trades if t.pnl <= 0]
        total_pnl = sum(t.pnl for t in sorted_trades)
        gross_profit = sum(t.pnl for t in wins)
        gross_loss = abs(sum(t.pnl for t in losses)) if losses else 0.0

        trade_count = len(sorted_trades)
        win_count = len(wins)
        loss_count = len(losses)

        result = PnlSimulationResult(
            total_pnl=total_pnl,
            total_return=total_pnl / self.initial_bankroll if self.initial_bankroll > 0 else 0.0,
            trade_count=trade_count,
            win_count=win_count,
            loss_count=loss_count,
            hit_rate=win_count / trade_count if trade_count > 0 else 0.0,
            average_pnl_per_trade=total_pnl / trade_count if trade_count > 0 else 0.0,
            average_win=gross_profit / win_count if win_count > 0 else 0.0,
            average_loss=-gross_loss / loss_count if loss_count > 0 else 0.0,
            max_drawdown=max_drawdown,
            max_drawdown_pct=max_drawdown_pct,
            sharpe_ratio=self._compute_sharpe(daily_pnls),
            profit_factor=gross_profit / gross_loss if gross_loss > 0 else float("inf"),
            calmar_ratio=(
                (total_pnl / self.initial_bankroll) / max_drawdown_pct
                if max_drawdown_pct > 0
                else 0.0
            ),
            best_day=max(daily_pnls) if daily_pnls else 0.0,
            worst_day=min(daily_pnls) if daily_pnls else 0.0,
            equity_curve=equity_curve,
            trades=sorted_trades,
            by_station=self._breakdown_by_station(sorted_trades),
            by_month=self._breakdown_by_month(sorted_trades),
            metadata={"initial_bankroll": self.initial_bankroll},
        )
        return result

    def simulate_from_signals(
        self,
        signals: list[dict[str, Any]],
        realized_outcomes: dict[str, str],
    ) -> PnlSimulationResult:
        """Build SimulatedTrade objects from raw signal dicts and realized bucket labels.

        Args:
            signals: List of dicts with keys: market_group_id, outcome_label,
                     station_code, target_date, entry_price, size_usd,
                     fair_probability, created_at (optional).
            realized_outcomes: Mapping of market_group_id → realized bucket label.
        """
        trades: list[SimulatedTrade] = []
        for signal in signals:
            market_id = str(signal["market_group_id"])
            outcome_label = str(signal["outcome_label"])
            realized_label = realized_outcomes.get(market_id)
            if realized_label is None:
                continue

            entry_price = float(signal["entry_price"])
            size_usd = float(signal["size_usd"])
            won = outcome_label == realized_label

            if won:
                pnl = size_usd * (1.0 - entry_price) / entry_price
            else:
                pnl = -size_usd

            target_date = signal["target_date"]
            if isinstance(target_date, str):
                target_date = date.fromisoformat(target_date)

            trades.append(
                SimulatedTrade(
                    market_group_id=market_id,
                    outcome_label=outcome_label,
                    station_code=str(signal.get("station_code", "UNKNOWN")),
                    target_date=target_date,
                    entry_price=entry_price,
                    size_usd=size_usd,
                    fair_probability=float(signal.get("fair_probability", 0.0)),
                    realized_outcome=won,
                    pnl=pnl,
                    created_at=signal.get("created_at"),
                )
            )
        return self.simulate(trades)

    def _build_equity_curve(self, trades: list[SimulatedTrade]) -> list[EquityPoint]:
        daily_trades: dict[date, list[SimulatedTrade]] = {}
        for trade in trades:
            daily_trades.setdefault(trade.target_date, []).append(trade)

        equity = self.initial_bankroll
        cumulative_pnl = 0.0
        curve: list[EquityPoint] = []

        for day in sorted(daily_trades.keys()):
            day_trades = daily_trades[day]
            daily_pnl = sum(t.pnl for t in day_trades)
            day_wins = sum(1 for t in day_trades if t.pnl > 0)
            equity += daily_pnl
            cumulative_pnl += daily_pnl
            curve.append(
                EquityPoint(
                    date=day,
                    equity=equity,
                    daily_pnl=daily_pnl,
                    cumulative_pnl=cumulative_pnl,
                    trade_count=len(day_trades),
                    win_count=day_wins,
                )
            )
        return curve

    @staticmethod
    def _compute_drawdown(curve: list[EquityPoint]) -> tuple[float, float]:
        if not curve:
            return 0.0, 0.0
        peak = curve[0].equity
        max_dd = 0.0
        max_dd_pct = 0.0
        for point in curve:
            peak = max(peak, point.equity)
            dd = peak - point.equity
            dd_pct = dd / peak if peak > 0 else 0.0
            max_dd = max(max_dd, dd)
            max_dd_pct = max(max_dd_pct, dd_pct)
        return max_dd, max_dd_pct

    @staticmethod
    def _compute_sharpe(daily_pnls: list[float], annualization_factor: float = 365.0) -> float:
        if len(daily_pnls) < 2:
            return 0.0
        arr = np.array(daily_pnls, dtype=float)
        mean_pnl = float(np.mean(arr))
        std_pnl = float(np.std(arr, ddof=1))
        if std_pnl < 1e-9:
            return 0.0
        return (mean_pnl / std_pnl) * sqrt(annualization_factor)

    @staticmethod
    def _breakdown_by_station(trades: list[SimulatedTrade]) -> dict[str, dict[str, Any]]:
        by_station: dict[str, list[SimulatedTrade]] = {}
        for trade in trades:
            by_station.setdefault(trade.station_code, []).append(trade)

        result: dict[str, dict[str, Any]] = {}
        for station, station_trades in sorted(by_station.items()):
            wins = [t for t in station_trades if t.pnl > 0]
            total_pnl = sum(t.pnl for t in station_trades)
            result[station] = {
                "trade_count": len(station_trades),
                "win_count": len(wins),
                "hit_rate": len(wins) / len(station_trades) if station_trades else 0.0,
                "total_pnl": total_pnl,
                "average_pnl": total_pnl / len(station_trades) if station_trades else 0.0,
            }
        return result

    @staticmethod
    def _breakdown_by_month(trades: list[SimulatedTrade]) -> dict[int, dict[str, Any]]:
        by_month: dict[int, list[SimulatedTrade]] = {}
        for trade in trades:
            by_month.setdefault(trade.target_date.month, []).append(trade)

        result: dict[int, dict[str, Any]] = {}
        for month, month_trades in sorted(by_month.items()):
            wins = [t for t in month_trades if t.pnl > 0]
            total_pnl = sum(t.pnl for t in month_trades)
            result[month] = {
                "trade_count": len(month_trades),
                "win_count": len(wins),
                "hit_rate": len(wins) / len(month_trades) if month_trades else 0.0,
                "total_pnl": total_pnl,
                "average_pnl": total_pnl / len(month_trades) if month_trades else 0.0,
            }
        return result
