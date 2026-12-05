"""Tests for the P&L simulation service."""

import math
from datetime import date, datetime, timezone

from weather_polymarket_bot.services.pnl_simulation_service import (
    PnlSimulationResult,
    PnlSimulationService,
    SimulatedTrade,
)


def _make_trade(
    *,
    market_id: str = "m1",
    outcome: str = "28-30C",
    station: str = "LEMD",
    target: date = date(2026, 4, 1),
    entry_price: float = 0.40,
    size_usd: float = 100.0,
    won: bool = True,
) -> SimulatedTrade:
    if won:
        pnl = size_usd * (1.0 - entry_price) / entry_price
    else:
        pnl = -size_usd
    return SimulatedTrade(
        market_group_id=market_id,
        outcome_label=outcome,
        station_code=station,
        target_date=target,
        entry_price=entry_price,
        size_usd=size_usd,
        fair_probability=0.55,
        realized_outcome=won,
        pnl=pnl,
    )


def test_empty_simulation() -> None:
    service = PnlSimulationService(initial_bankroll=10_000.0)
    result = service.simulate([])
    assert result.trade_count == 0
    assert result.total_pnl == 0.0
    assert result.sharpe_ratio == 0.0


def test_single_winning_trade() -> None:
    service = PnlSimulationService(initial_bankroll=10_000.0)
    trade = _make_trade(won=True, entry_price=0.40, size_usd=100.0)
    result = service.simulate([trade])
    assert result.trade_count == 1
    assert result.win_count == 1
    assert result.hit_rate == 1.0
    assert result.total_pnl > 0
    # Winning at 0.40 with $100: pnl = 100 * (1 - 0.40) / 0.40 = 150
    assert math.isclose(result.total_pnl, 150.0, rel_tol=1e-6)


def test_single_losing_trade() -> None:
    service = PnlSimulationService(initial_bankroll=10_000.0)
    trade = _make_trade(won=False, size_usd=100.0)
    result = service.simulate([trade])
    assert result.loss_count == 1
    assert result.total_pnl == -100.0
    assert result.hit_rate == 0.0


def test_mixed_trades_metrics() -> None:
    service = PnlSimulationService(initial_bankroll=10_000.0)
    trades = [
        _make_trade(market_id="m1", won=True, entry_price=0.50, size_usd=100.0,
                     target=date(2026, 4, 1)),
        _make_trade(market_id="m2", won=False, entry_price=0.40, size_usd=80.0,
                     target=date(2026, 4, 2)),
        _make_trade(market_id="m3", won=True, entry_price=0.30, size_usd=60.0,
                     target=date(2026, 4, 3)),
    ]
    result = service.simulate(trades)
    assert result.trade_count == 3
    assert result.win_count == 2
    assert result.loss_count == 1
    assert math.isclose(result.hit_rate, 2 / 3, rel_tol=1e-6)
    # Win1: 100 * 0.5 / 0.5 = 100. Win2: 60 * 0.7 / 0.3 = 140. Loss: -80.
    expected_pnl = 100.0 + 140.0 - 80.0
    assert math.isclose(result.total_pnl, expected_pnl, rel_tol=1e-6)


def test_equity_curve_tracks_daily() -> None:
    service = PnlSimulationService(initial_bankroll=10_000.0)
    trades = [
        _make_trade(market_id="m1", won=True, entry_price=0.50, size_usd=100.0,
                     target=date(2026, 4, 1)),
        _make_trade(market_id="m2", won=False, size_usd=50.0,
                     target=date(2026, 4, 2)),
    ]
    result = service.simulate(trades)
    assert len(result.equity_curve) == 2
    assert result.equity_curve[0].date == date(2026, 4, 1)
    assert result.equity_curve[1].date == date(2026, 4, 2)
    assert result.equity_curve[0].equity > 10_000.0
    assert result.equity_curve[0].trade_count == 1


def test_drawdown_calculation() -> None:
    service = PnlSimulationService(initial_bankroll=10_000.0)
    trades = [
        _make_trade(market_id="m1", won=True, entry_price=0.50, size_usd=200.0,
                     target=date(2026, 4, 1)),   # +200
        _make_trade(market_id="m2", won=False, size_usd=500.0,
                     target=date(2026, 4, 2)),    # -500
    ]
    result = service.simulate(trades)
    assert result.max_drawdown > 0
    # Peak after day 1: 10200. After day 2: 9700. DD = 500.
    assert math.isclose(result.max_drawdown, 500.0, rel_tol=1e-6)


def test_station_breakdown() -> None:
    service = PnlSimulationService(initial_bankroll=10_000.0)
    trades = [
        _make_trade(market_id="m1", station="LEMD", won=True, target=date(2026, 4, 1)),
        _make_trade(market_id="m2", station="KORD", won=False, target=date(2026, 4, 2)),
        _make_trade(market_id="m3", station="LEMD", won=True, target=date(2026, 4, 3)),
    ]
    result = service.simulate(trades)
    assert "LEMD" in result.by_station
    assert "KORD" in result.by_station
    assert result.by_station["LEMD"]["win_count"] == 2
    assert result.by_station["KORD"]["win_count"] == 0


def test_month_breakdown() -> None:
    service = PnlSimulationService(initial_bankroll=10_000.0)
    trades = [
        _make_trade(market_id="m1", won=True, target=date(2026, 4, 1)),
        _make_trade(market_id="m2", won=True, target=date(2026, 5, 1)),
    ]
    result = service.simulate(trades)
    assert 4 in result.by_month
    assert 5 in result.by_month


def test_simulate_from_signals() -> None:
    service = PnlSimulationService(initial_bankroll=10_000.0)
    signals = [
        {
            "market_group_id": "m1",
            "outcome_label": "28-30C",
            "station_code": "LEMD",
            "target_date": "2026-04-01",
            "entry_price": 0.40,
            "size_usd": 100.0,
            "fair_probability": 0.55,
        },
        {
            "market_group_id": "m2",
            "outcome_label": "30C+",
            "station_code": "KORD",
            "target_date": "2026-04-02",
            "entry_price": 0.20,
            "size_usd": 50.0,
            "fair_probability": 0.35,
        },
    ]
    realized = {"m1": "28-30C", "m2": "27-29C"}  # m1 wins, m2 loses
    result = service.simulate_from_signals(signals, realized)
    assert result.trade_count == 2
    assert result.win_count == 1
    assert result.loss_count == 1


def test_simulate_from_signals_skips_unresolved() -> None:
    service = PnlSimulationService(initial_bankroll=10_000.0)
    signals = [
        {
            "market_group_id": "m1",
            "outcome_label": "28-30C",
            "station_code": "LEMD",
            "target_date": "2026-04-01",
            "entry_price": 0.40,
            "size_usd": 100.0,
        },
    ]
    result = service.simulate_from_signals(signals, {})  # no realized outcomes
    assert result.trade_count == 0


def test_profit_factor() -> None:
    service = PnlSimulationService(initial_bankroll=10_000.0)
    trades = [
        _make_trade(market_id="m1", won=True, entry_price=0.50, size_usd=100.0,
                     target=date(2026, 4, 1)),  # +100
        _make_trade(market_id="m2", won=False, size_usd=50.0,
                     target=date(2026, 4, 2)),   # -50
    ]
    result = service.simulate(trades)
    assert result.profit_factor == 100.0 / 50.0


def test_total_return() -> None:
    service = PnlSimulationService(initial_bankroll=10_000.0)
    trades = [
        _make_trade(market_id="m1", won=True, entry_price=0.50, size_usd=100.0,
                     target=date(2026, 4, 1)),
    ]
    result = service.simulate(trades)
    assert math.isclose(result.total_return, 100.0 / 10_000.0, rel_tol=1e-6)
