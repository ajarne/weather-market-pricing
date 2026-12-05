from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from weather_polymarket_bot.services.market_maker_validation_service import (
    MarketMakerValidationService,
)


def test_market_maker_validation_scores_ready_lane_with_recurring_contexts() -> None:
    base = datetime(2026, 4, 5, 8, 0, tzinfo=UTC)
    contexts = pd.DataFrame(
        [
            {
                "regime_key": "RJTT|24_48h",
                "run_timestamp": base.isoformat(),
                "market_side_key": "rjtt::18::yes",
                "outcome_label": "18C",
                "token_side": "yes",
                "pair_eligible": True,
                "quote_mode": "bid_only",
                "station_trust_status": "trusted",
                "regime_trust_status": "trusted",
                "model_confidence_flag": "high",
                "uncertainty_tier": "low",
                "bid_enabled": True,
                "ask_enabled": False,
                "bid_quote": 0.42,
                "ask_quote": 0.58,
                "best_bid": 0.41,
                "best_ask": 0.59,
            },
            {
                "regime_key": "RJTT|24_48h",
                "run_timestamp": (base + timedelta(minutes=45)).isoformat(),
                "market_side_key": "rjtt::18::yes",
                "outcome_label": "18C",
                "token_side": "yes",
                "pair_eligible": True,
                "quote_mode": "bid_only",
                "station_trust_status": "trusted",
                "regime_trust_status": "trusted",
                "model_confidence_flag": "high",
                "uncertainty_tier": "low",
                "bid_enabled": True,
                "ask_enabled": False,
                "bid_quote": 0.43,
                "ask_quote": 0.59,
                "best_bid": 0.42,
                "best_ask": 0.60,
            },
            {
                "regime_key": "RJTT|24_48h",
                "run_timestamp": (base + timedelta(minutes=60)).isoformat(),
                "market_side_key": "rjtt::19::yes",
                "outcome_label": "19C",
                "token_side": "yes",
                "pair_eligible": True,
                "quote_mode": "two_sided",
                "station_trust_status": "trusted",
                "regime_trust_status": "trusted",
                "model_confidence_flag": "high",
                "uncertainty_tier": "low",
                "bid_enabled": True,
                "ask_enabled": True,
                "bid_quote": 0.32,
                "ask_quote": 0.68,
                "best_bid": 0.31,
                "best_ask": 0.69,
            },
        ]
        * 10
    )
    actions = pd.DataFrame(
        [
            {
                "regime_key": "RJTT|24_48h",
                "market_side_key": "rjtt::18::yes",
                "market_group_id": "rjtt",
                "outcome_label": "18C",
                "token_side": "yes",
                "quote_mode": "bid_only",
                "action": "place",
                "run_timestamp": base.isoformat(),
            },
            {
                "regime_key": "RJTT|24_48h",
                "market_side_key": "rjtt::18::yes",
                "market_group_id": "rjtt",
                "outcome_label": "18C",
                "token_side": "yes",
                "quote_mode": "bid_only",
                "action": "update",
                "run_timestamp": (base + timedelta(minutes=25)).isoformat(),
            },
            {
                "regime_key": "RJTT|24_48h",
                "market_side_key": "rjtt::18::yes",
                "market_group_id": "rjtt",
                "outcome_label": "18C",
                "token_side": "yes",
                "quote_mode": "bid_only",
                "action": "cancel",
                "run_timestamp": (base + timedelta(minutes=50)).isoformat(),
            },
        ]
    )
    fills = pd.DataFrame(
        [
            {
                "regime_key": "RJTT|24_48h",
                "run_timestamp": (base + timedelta(minutes=50)).isoformat(),
            }
        ]
    )
    iterations = pd.DataFrame([{"iteration": 0, "run_timestamp": base.isoformat()}])
    service = MarketMakerValidationService(
        target_regimes=["RJTT|24_48h"],
        max_live_quotes=24,
    )

    validation = service.build_validation(
        actions_frame=actions,
        contexts_frame=contexts,
        fills_frame=fills,
        iteration_frame=iterations,
        market_maker_report={"live_quote_pair_count": 2},
    )

    assert validation["live_readiness"]["RJTT|24_48h"]["pass"] is True
    assert validation["context_persistence"]["recurring_context_count"] >= 1


def test_market_maker_validation_marks_secondary_lane_not_ready_when_no_eligible_contexts() -> None:
    base = datetime(2026, 4, 5, 8, 0, tzinfo=UTC)
    contexts = pd.DataFrame(
        [
            {
                "regime_key": "EDDM|12_24h",
                "run_timestamp": base.isoformat(),
                "market_side_key": "eddm::6::yes",
                "outcome_label": "6C",
                "token_side": "yes",
                "pair_eligible": False,
                "quote_mode": "neither",
                "station_trust_status": "trusted",
                "regime_trust_status": "trusted",
                "model_confidence_flag": "medium",
                "uncertainty_tier": "medium",
            }
        ]
    )
    service = MarketMakerValidationService(
        target_regimes=["EDDM|12_24h"],
        max_live_quotes=24,
    )

    validation = service.build_validation(
        actions_frame=pd.DataFrame(),
        contexts_frame=contexts,
        fills_frame=pd.DataFrame(),
        iteration_frame=pd.DataFrame(),
        market_maker_report={"live_quote_pair_count": 0},
    )

    assert validation["live_readiness"]["EDDM|12_24h"]["pass"] is False
