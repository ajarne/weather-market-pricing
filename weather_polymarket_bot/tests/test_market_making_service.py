from datetime import UTC, date, datetime

import pytest

from weather_polymarket_bot.domain.enums import ExecutionMode, SignalAction
from weather_polymarket_bot.domain.models import (
    ContinuousDistribution,
    FeatureSnapshot,
    MarketSignal,
    OutcomeSignal,
)
from weather_polymarket_bot.services.market_making_service import MarketMakingService


def _signal(
    *,
    market_group_id: str,
    station_code: str,
    lead_time_hours: float,
    fair_yes: float,
    yes_bid: float | None,
    yes_ask: float | None,
    no_bid: float | None,
    no_ask: float | None,
    selected_direction: str = "buy_yes",
    confidence: str = "high",
) -> MarketSignal:
    target_date = date(2026, 4, 6)
    created_at = datetime(2026, 4, 5, 8, 0, tzinfo=UTC)
    fair_no = 1.0 - fair_yes
    return MarketSignal(
        market_group_id=market_group_id,
        question="Weather market",
        created_at=created_at,
        mode=ExecutionMode.PAPER,
        distribution=ContinuousDistribution(mean=18.0, std=1.2),
        fair_probabilities={"18C": fair_yes},
        market_probabilities={"18C": yes_ask},
        feature_snapshot=FeatureSnapshot(
            market_group_id=market_group_id,
            station_code=station_code,
            target_date=target_date,
            init_time=created_at,
            features={"lead_time_hours": lead_time_hours, "forecast_max_temp_c": 18.0},
            metadata={"city": station_code, "station_timezone": "UTC"},
        ),
        outcomes=[
            OutcomeSignal(
                outcome_label="18C",
                market_id=f"{market_group_id}-market",
                token_id=f"{market_group_id}-selected",
                fair_probability=fair_yes,
                market_bid_probability=yes_bid,
                market_ask_probability=yes_ask,
                edge_buy=0.0,
                edge_sell=0.0,
                yes_token_id=f"{market_group_id}-yes",
                no_token_id=f"{market_group_id}-no",
                yes_market_bid_probability=yes_bid,
                yes_market_ask_probability=yes_ask,
                no_market_bid_probability=no_bid,
                no_market_ask_probability=no_ask,
                fair_no_probability=fair_no,
                buy_yes_edge=(None if yes_ask is None else fair_yes - yes_ask),
                buy_no_edge=(None if no_ask is None else fair_no - no_ask),
                buy_yes_relative_edge=(None if not yes_ask else (fair_yes - yes_ask) / yes_ask),
                buy_no_relative_edge=(None if not no_ask else (fair_no - no_ask) / no_ask),
                buy_yes_net_ev=(None if yes_ask is None else fair_yes - (yes_ask + 0.003)),
                buy_no_net_ev=(None if no_ask is None else fair_no - (no_ask + 0.003)),
                buy_yes_uncertainty_hurdle=0.01,
                buy_no_uncertainty_hurdle=0.01,
                buy_yes_relative_hurdle=0.08,
                buy_no_relative_hurdle=0.08,
                buy_yes_edge_attractive=selected_direction == "buy_yes",
                buy_no_edge_attractive=selected_direction == "buy_no",
                buy_yes_executable=yes_ask is not None,
                buy_no_executable=no_ask is not None,
                buy_yes_edge_policy_passed=True,
                buy_no_edge_policy_passed=True,
                edge_policy_name="hybrid",
                uncertainty_std_c=1.2,
                uncertainty_tier="low",
                uncertainty_fallback_level="station_lead_time",
                selected_direction=selected_direction,
                selected_token_id=(
                    f"{market_group_id}-yes"
                    if selected_direction == "buy_yes"
                    else f"{market_group_id}-no"
                    if selected_direction == "buy_no"
                    else None
                ),
                selected_fair_probability=(
                    fair_yes
                    if selected_direction == "buy_yes"
                    else fair_no
                    if selected_direction == "buy_no"
                    else None
                ),
                selected_market_bid_probability=(
                    yes_bid
                    if selected_direction == "buy_yes"
                    else no_bid
                    if selected_direction == "buy_no"
                    else None
                ),
                selected_market_ask_probability=(
                    yes_ask
                    if selected_direction == "buy_yes"
                    else no_ask
                    if selected_direction == "buy_no"
                    else None
                ),
                selected_edge=0.02 if selected_direction != "none" else None,
                selected_relative_edge=0.10 if selected_direction != "none" else None,
                selected_net_ev=0.015 if selected_direction != "none" else None,
                selected_net_relative_edge=0.08 if selected_direction != "none" else None,
                selected_uncertainty_hurdle=0.01 if selected_direction != "none" else None,
                selected_relative_hurdle=0.08 if selected_direction != "none" else None,
                selected_effective_ask_probability=(
                    yes_ask + 0.003
                    if selected_direction == "buy_yes" and yes_ask is not None
                    else no_ask + 0.003
                    if selected_direction == "buy_no" and no_ask is not None
                    else None
                ),
                selected_side_executable=selected_direction != "none",
                attractive_direction=selected_direction,
                attractive_side_executable=selected_direction != "none",
                action=SignalAction.BUY if selected_direction != "none" else SignalAction.SKIP,
                kelly_fraction=0.01,
                size_usd=10.0,
                reasons=[],
            )
        ],
        metadata={
            "probability_mode": "calibrated_deterministic_guarded_hybrid",
            "selected_model_variant": "guarded_hybrid_selector",
            "station_trust_status": "trusted",
            "regime_trust_status": "trusted",
            "model_confidence_flag": confidence,
            "calibration_quality_flag": "trusted",
            "trust_limitation_class": "trusted",
            "observed_max_so_far_c": None,
        },
    )


def _service(*, quoting_style: str = "flexible") -> MarketMakingService:
    return MarketMakingService(
        allowed_regimes=["RJTT|24_48h", "EDDM|12_24h"],
        quoting_style=quoting_style,
        lane_quote_preference_by_regime={
            "RJTT|24_48h": "two_sided_preferred",
            "EDDM|12_24h": "one_sided_preferred",
        },
        maker_safety_margin_default=0.008,
        maker_safety_margin_by_regime={"RJTT|24_48h": 0.005, "EDDM|12_24h": 0.012},
        extreme_probability_low_threshold=0.05,
        extreme_probability_high_threshold=0.95,
        clean_two_sided_max_spread_default=0.03,
        clean_two_sided_max_spread_by_regime={"RJTT|24_48h": 0.03, "EDDM|12_24h": 0.015},
        inventory_skew_fraction=0.30,
        fair_move_requote_threshold_default=0.006,
        fair_move_requote_threshold_by_regime={"RJTT|24_48h": 0.006, "EDDM|12_24h": 0.004},
        buffer_move_requote_threshold_default=0.003,
        buffer_move_requote_threshold_by_regime={"RJTT|24_48h": 0.003, "EDDM|12_24h": 0.002},
        tick_size=0.001,
        min_quote_price=0.001,
        max_quote_price=0.999,
        max_quote_size_usd=50.0,
        min_quote_size_usd=5.0,
        quote_edge_scale=0.05,
        estimated_maker_rebate_bps=2.0,
        max_inventory_per_outcome_usd=100.0,
        max_inventory_per_lane_usd=250.0,
        max_total_exposure_usd=400.0,
        max_live_quotes=24,
        size_uncertainty_shrink_high=0.50,
        size_uncertainty_shrink_medium=0.75,
        size_confidence_shrink_medium=0.75,
        size_confidence_shrink_low=0.50,
        max_spread=0.08,
    )


def test_market_maker_uses_regime_specific_buffers_and_non_crossing_quotes() -> None:
    service = _service()
    rjtt_signal = _signal(
        market_group_id="rjtt-market",
        station_code="RJTT",
        lead_time_hours=30.0,
        fair_yes=0.50,
        yes_bid=0.48,
        yes_ask=0.52,
        no_bid=0.46,
        no_ask=0.54,
    )
    eddm_signal = _signal(
        market_group_id="eddm-market",
        station_code="EDDM",
        lead_time_hours=18.0,
        fair_yes=0.50,
        yes_bid=0.48,
        yes_ask=0.52,
        no_bid=0.46,
        no_ask=0.54,
    )

    service.process_iteration(
        signals=[rjtt_signal, eddm_signal],
        iteration=0,
        run_timestamp=datetime(2026, 4, 5, 8, 0, tzinfo=UTC),
    )

    rjtt_pair = service.live_quote_pairs["rjtt-market::18C::yes"]
    eddm_pair = service.live_quote_pairs["eddm-market::18C::yes"]

    assert rjtt_pair.base_hybrid_buffer == 0.04
    assert rjtt_pair.final_quote_buffer == 0.045
    assert eddm_pair.final_quote_buffer == pytest.approx(0.052)
    assert rjtt_pair.final_quote_buffer < eddm_pair.final_quote_buffer
    assert rjtt_pair.bid_edge_ex_rebate == pytest.approx(0.045)
    assert rjtt_pair.ask_edge_including_rebate > rjtt_pair.ask_edge_ex_rebate
    assert rjtt_pair.quote_mode == "two_sided"
    assert eddm_pair.quote_mode == "ask_only"
    assert rjtt_pair.bid_quote < rjtt_pair.best_ask
    assert rjtt_pair.ask_quote > rjtt_pair.best_bid
    assert eddm_pair.bid_quote < eddm_pair.best_ask
    assert eddm_pair.ask_quote > eddm_pair.best_bid


def test_market_maker_can_quote_preferred_book_side_without_taker_selection() -> None:
    service = _service()
    neutral_signal = _signal(
        market_group_id="rjtt-neutral",
        station_code="RJTT",
        lead_time_hours=30.0,
        fair_yes=0.40,
        yes_bid=0.37,
        yes_ask=0.43,
        no_bid=None,
        no_ask=None,
        selected_direction="none",
    )

    service.process_iteration(
        signals=[neutral_signal],
        iteration=0,
        run_timestamp=datetime(2026, 4, 5, 8, 0, tzinfo=UTC),
    )

    assert "rjtt-neutral::18C::yes" in service.live_quote_pairs
    report = service.build_report()
    assert report["context_count"] == 1
    assert report["eligible_context_count"] == 1
    assert report["quote_mode_counts"]["two_sided"] == 1


def test_eddm_prefers_one_sided_quotes_when_context_is_not_unusually_clean() -> None:
    service = _service()
    eddm_signal = _signal(
        market_group_id="eddm-one-sided",
        station_code="EDDM",
        lead_time_hours=18.0,
        fair_yes=0.50,
        yes_bid=0.49,
        yes_ask=0.51,
        no_bid=0.49,
        no_ask=0.51,
    )

    service.process_iteration(
        signals=[eddm_signal],
        iteration=0,
        run_timestamp=datetime(2026, 4, 5, 8, 0, tzinfo=UTC),
    )

    pair = service.live_quote_pairs["eddm-one-sided::18C::yes"]
    assert pair.quote_mode in {"bid_only", "ask_only"}
    assert pair.ask_enabled != pair.bid_enabled
    assert pair.quote_selection_reason == "same_day_adverse_selection_risk"


def test_extreme_probability_boundary_drops_risky_side() -> None:
    service = _service()
    rjtt_signal = _signal(
        market_group_id="rjtt-boundary",
        station_code="RJTT",
        lead_time_hours=30.0,
        fair_yes=0.97,
        yes_bid=0.95,
        yes_ask=0.99,
        no_bid=0.01,
        no_ask=0.05,
    )

    service.process_iteration(
        signals=[rjtt_signal],
        iteration=0,
        run_timestamp=datetime(2026, 4, 5, 8, 0, tzinfo=UTC),
    )

    pair = service.live_quote_pairs["rjtt-boundary::18C::yes"]
    assert pair.quote_mode == "bid_only"
    assert pair.quote_selection_reason == "extreme_probability_boundary"
    assert pair.bid_enabled is True
    assert pair.ask_enabled is False


def test_strict_two_sided_mode_blocks_one_sided_contexts() -> None:
    service = _service(quoting_style="strict_two_sided")
    eddm_signal = _signal(
        market_group_id="eddm-strict",
        station_code="EDDM",
        lead_time_hours=18.0,
        fair_yes=0.50,
        yes_bid=0.495,
        yes_ask=0.505,
        no_bid=0.495,
        no_ask=0.505,
    )

    service.process_iteration(
        signals=[eddm_signal],
        iteration=0,
        run_timestamp=datetime(2026, 4, 5, 8, 0, tzinfo=UTC),
    )

    service.inventory_by_market_side["eddm-strict::18C::yes"] = 99.0
    service.inventory_by_lane["EDDM|12_24h"] = 99.0
    service.process_iteration(
        signals=[eddm_signal],
        iteration=1,
        run_timestamp=datetime(2026, 4, 5, 8, 1, tzinfo=UTC),
    )

    report = service.build_report()
    assert report["eligible_context_count"] == 1
    assert report["quote_block_reason_counts"]["strict_two_sided_requires_both_sides"] == 1
    assert service.live_quote_pairs == {}


def test_market_maker_updates_on_fair_move_and_kill_switch_cancels() -> None:
    service = _service()
    base_signal = _signal(
        market_group_id="rjtt-updating",
        station_code="RJTT",
        lead_time_hours=30.0,
        fair_yes=0.50,
        yes_bid=0.48,
        yes_ask=0.52,
        no_bid=0.46,
        no_ask=0.54,
    )
    moved_signal = _signal(
        market_group_id="rjtt-updating",
        station_code="RJTT",
        lead_time_hours=30.0,
        fair_yes=0.53,
        yes_bid=0.49,
        yes_ask=0.55,
        no_bid=0.43,
        no_ask=0.51,
    )

    service.process_iteration(
        signals=[base_signal],
        iteration=0,
        run_timestamp=datetime(2026, 4, 5, 8, 0, tzinfo=UTC),
    )
    service.process_iteration(
        signals=[moved_signal],
        iteration=1,
        run_timestamp=datetime(2026, 4, 5, 8, 1, tzinfo=UTC),
    )

    update_rows = [row for row in service.action_rows if row["action"] == "update"]
    assert update_rows
    assert "fair_value_moved" in update_rows[-1]["reason"]

    service.process_iteration(
        signals=[moved_signal],
        iteration=2,
        run_timestamp=datetime(2026, 4, 5, 8, 2, tzinfo=UTC),
        kill_switch=True,
    )

    cancel_rows = [
        row
        for row in service.action_rows
        if row["action"] == "cancel" and row["reason"] == "kill_switch_enabled"
    ]
    assert cancel_rows
    assert service.live_quote_pairs == {}
