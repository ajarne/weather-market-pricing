"""Tests for the intraday re-pricing service."""

from datetime import datetime, timezone

from weather_polymarket_bot.domain.enums import ExecutionMode, SignalAction
from weather_polymarket_bot.domain.models import (
    ContinuousDistribution,
    FeatureSnapshot,
    MarketSignal,
    OutcomeSignal,
)
from weather_polymarket_bot.services.intraday_repricer import (
    IntradayRepricer,
    OpenPosition,
)


def _make_signal(
    market_id: str = "m1",
    outcomes: list[dict] | None = None,
) -> MarketSignal:
    if outcomes is None:
        outcomes = [
            {
                "label": "28-30C",
                "fair": 0.55,
                "ask": 0.40,
                "bid": 0.38,
                "size": 100.0,
                "action": SignalAction.BUY,
            }
        ]
    outcome_signals = [
        OutcomeSignal(
            outcome_label=o["label"],
            market_id=market_id,
            token_id=f"tok_{o['label']}",
            fair_probability=o["fair"],
            market_ask_probability=o.get("ask"),
            market_bid_probability=o.get("bid"),
            selected_market_ask_probability=o.get("ask"),
            selected_market_bid_probability=o.get("bid"),
            selected_token_id=f"tok_{o['label']}",
            selected_direction="buy_yes",
            edge_buy=o["fair"] - (o.get("ask") or 0),
            action=o.get("action", SignalAction.BUY),
            size_usd=o.get("size", 100.0),
        )
        for o in outcomes
    ]
    from datetime import date

    return MarketSignal(
        market_group_id=market_id,
        question="Max temp in Madrid on April 5?",
        created_at=datetime(2026, 4, 5, 12, 0, tzinfo=timezone.utc),
        mode=ExecutionMode.PAPER,
        distribution=ContinuousDistribution(mean=28.5, std=1.5),
        fair_probabilities={o["label"]: o["fair"] for o in outcomes},
        market_probabilities={o["label"]: o.get("ask") for o in outcomes},
        feature_snapshot=FeatureSnapshot(
            market_group_id=market_id,
            station_code="LEMD",
            target_date=date(2026, 4, 5),
            init_time=datetime(2026, 4, 5, 6, 0, tzinfo=timezone.utc),
            features={"forecast_max_temp_c": 28.5},
        ),
        outcomes=outcome_signals,
    )


def test_register_entry() -> None:
    repricer = IntradayRepricer()
    signal = _make_signal()
    positions = repricer.register_entry(signal)
    assert len(positions) == 1
    assert repricer.open_position_count == 1
    assert positions[0].entry_price == 0.40
    assert positions[0].size_usd == 100.0


def test_register_entry_skips_duplicates() -> None:
    repricer = IntradayRepricer()
    signal = _make_signal()
    repricer.register_entry(signal)
    positions2 = repricer.register_entry(signal)
    assert len(positions2) == 0
    assert repricer.open_position_count == 1


def test_register_entry_skips_non_buy() -> None:
    repricer = IntradayRepricer()
    signal = _make_signal(outcomes=[
        {"label": "28-30C", "fair": 0.55, "ask": 0.40, "bid": 0.38,
         "size": 100.0, "action": SignalAction.SKIP},
    ])
    positions = repricer.register_entry(signal)
    assert len(positions) == 0


def test_register_entry_skips_zero_entry_price() -> None:
    repricer = IntradayRepricer()
    signal = _make_signal(outcomes=[
        {"label": "28-30C", "fair": 0.55, "ask": 0.0, "bid": None,
         "size": 100.0, "action": SignalAction.BUY},
    ])
    positions = repricer.register_entry(signal)
    assert len(positions) == 0
    assert repricer.open_position_count == 0


def test_register_entry_skips_missing_prices() -> None:
    repricer = IntradayRepricer()
    signal = _make_signal(outcomes=[
        {"label": "28-30C", "fair": 0.55, "ask": None, "bid": None,
         "size": 100.0, "action": SignalAction.BUY},
    ])
    positions = repricer.register_entry(signal)
    assert len(positions) == 0
    assert repricer.open_position_count == 0


def test_register_entry_skips_negative_entry_price() -> None:
    repricer = IntradayRepricer()
    signal = _make_signal(outcomes=[
        {"label": "28-30C", "fair": 0.55, "ask": -0.01, "bid": None,
         "size": 100.0, "action": SignalAction.BUY},
    ])
    positions = repricer.register_entry(signal)
    assert len(positions) == 0
    assert repricer.open_position_count == 0


def test_run_cycle_holds_with_edge() -> None:
    repricer = IntradayRepricer(min_edge_to_hold=0.01)
    signal = _make_signal()
    repricer.register_entry(signal)

    # Fresh signal where fair prob is still above entry price.
    fresh = _make_signal(outcomes=[
        {"label": "28-30C", "fair": 0.55, "ask": 0.42, "bid": 0.40,
         "size": 100.0, "action": SignalAction.BUY},
    ])
    result = repricer.run_cycle({"m1": fresh})
    assert result.positions_held == 1
    assert result.positions_unwound == 0
    hold_actions = [a for a in result.actions if a.action == "hold"]
    assert len(hold_actions) >= 1


def test_run_cycle_unwinds_inverted_edge() -> None:
    repricer = IntradayRepricer(unwind_edge_threshold=-0.02)
    signal = _make_signal()
    repricer.register_entry(signal)

    # Fresh signal where fair prob dropped well below entry price.
    fresh = _make_signal(outcomes=[
        {"label": "28-30C", "fair": 0.30, "ask": 0.42, "bid": 0.40,
         "size": 0.0, "action": SignalAction.SKIP},
    ])
    result = repricer.run_cycle({"m1": fresh})
    assert result.positions_unwound == 1
    assert repricer.open_position_count == 0
    unwind_actions = [a for a in result.actions if a.action == "unwind"]
    assert len(unwind_actions) == 1
    assert unwind_actions[0].reason == "edge_inverted"


def test_run_cycle_unwinds_max_holding() -> None:
    repricer = IntradayRepricer(max_cycles_to_hold=2)
    signal = _make_signal()
    repricer.register_entry(signal)

    fresh = _make_signal(outcomes=[
        {"label": "28-30C", "fair": 0.55, "ask": 0.42, "bid": 0.40,
         "size": 100.0, "action": SignalAction.BUY},
    ])
    # Cycle 1: hold.
    repricer.run_cycle({"m1": fresh})
    # Cycle 2: max holding reached → unwind.
    result = repricer.run_cycle({"m1": fresh})
    assert result.positions_unwound == 1
    unwind_actions = [a for a in result.actions if a.action == "unwind"]
    assert unwind_actions[0].reason == "max_holding_period_exceeded"


def test_run_cycle_unwinds_edge_evaporated() -> None:
    repricer = IntradayRepricer(min_edge_to_hold=0.05, unwind_edge_threshold=-0.10)
    signal = _make_signal()
    repricer.register_entry(signal)

    # Fair prob barely above entry → edge too thin.
    fresh = _make_signal(outcomes=[
        {"label": "28-30C", "fair": 0.41, "ask": 0.42, "bid": 0.39,
         "size": 0.0, "action": SignalAction.SKIP},
    ])
    result = repricer.run_cycle({"m1": fresh})
    assert result.positions_unwound == 1
    unwind_actions = [a for a in result.actions if a.action == "unwind"]
    assert unwind_actions[0].reason == "edge_evaporated"


def test_run_cycle_profit_take() -> None:
    repricer = IntradayRepricer(profit_take_multiple=2.0)
    signal = _make_signal(outcomes=[
        {"label": "28-30C", "fair": 0.55, "ask": 0.20, "bid": 0.18,
         "size": 100.0, "action": SignalAction.BUY},
    ])
    repricer.register_entry(signal)

    # Market moved 2.5x entry → profit take.
    fresh = _make_signal(outcomes=[
        {"label": "28-30C", "fair": 0.55, "ask": 0.52, "bid": 0.50,
         "size": 100.0, "action": SignalAction.BUY},
    ])
    result = repricer.run_cycle({"m1": fresh})
    assert result.positions_unwound == 1
    unwind_actions = [a for a in result.actions if a.action == "unwind"]
    assert unwind_actions[0].reason == "profit_take"


def test_run_cycle_identifies_new_opportunities() -> None:
    repricer = IntradayRepricer()
    fresh = _make_signal(
        market_id="m2",
        outcomes=[
            {"label": "30C+", "fair": 0.60, "ask": 0.45, "bid": 0.43,
             "size": 80.0, "action": SignalAction.BUY},
        ],
    )
    result = repricer.run_cycle({"m2": fresh})
    assert result.positions_added == 1
    add_actions = [a for a in result.actions if a.action == "add"]
    assert add_actions[0].reason == "new_opportunity"


def test_total_exposure_tracking() -> None:
    repricer = IntradayRepricer()
    s1 = _make_signal(market_id="m1", outcomes=[
        {"label": "28-30C", "fair": 0.55, "ask": 0.40, "bid": 0.38,
         "size": 100.0, "action": SignalAction.BUY},
    ])
    s2 = _make_signal(market_id="m2", outcomes=[
        {"label": "30C+", "fair": 0.60, "ask": 0.45, "bid": 0.43,
         "size": 80.0, "action": SignalAction.BUY},
    ])
    repricer.register_entry(s1)
    repricer.register_entry(s2)
    assert repricer.total_exposure_usd == 180.0


def test_hold_when_no_fresh_signal() -> None:
    repricer = IntradayRepricer()
    signal = _make_signal()
    repricer.register_entry(signal)

    # No fresh signals at all.
    result = repricer.run_cycle({})
    assert result.positions_held == 1
    assert result.positions_unwound == 0
    hold_actions = [a for a in result.actions if a.action == "hold"]
    assert hold_actions[0].reason == "no_fresh_signal"
