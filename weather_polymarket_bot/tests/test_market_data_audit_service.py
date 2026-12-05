# ruff: noqa: S106

from datetime import datetime

from weather_polymarket_bot.domain.enums import ExecutionMode, SignalAction
from weather_polymarket_bot.domain.models import (
    BucketContract,
    ContinuousDistribution,
    FeatureSnapshot,
    MarketRules,
    MarketSignal,
    OrderBookSnapshot,
    OutcomeSignal,
    Station,
    TemperatureBucket,
    WeatherMarket,
)
from weather_polymarket_bot.services.market_data_audit_service import MarketDataAuditService


def test_market_data_audit_service_classifies_no_executable_market() -> None:
    market = WeatherMarket(
        market_group_id="toronto-2026-03-31",
        question="Highest temperature in Toronto on March 31?",
        contracts=[
            BucketContract(
                market_id="1",
                slug="10c",
                title="10C",
                question="Q",
                bucket_label="10C",
                token_ids={"Yes": "tok1"},
            )
        ],
        parsed_rules=MarketRules(
            city="Toronto",
            station=Station(station_code="CYYZ", name="Toronto Airport"),
            buckets=[
                TemperatureBucket(
                    outcome_name="10C",
                    display_label="10C",
                    lower_bound=10.0,
                    upper_bound=10.0,
                )
            ],
        ),
    )
    signal = MarketSignal(
        market_group_id=market.market_group_id,
        question=market.question,
        created_at=datetime(2026, 3, 31, 0, 0),
        mode=ExecutionMode.PAPER,
        distribution=ContinuousDistribution(mean=10.0, std=1.0),
        fair_probabilities={"10C": 0.60},
        market_probabilities={"10C": None},
        feature_snapshot=FeatureSnapshot(
            market_group_id=market.market_group_id,
            station_code="CYYZ",
            target_date=datetime(2026, 3, 31).date(),
            init_time=datetime(2026, 3, 31, 0, 0),
            features={"lead_time_hours": 2.0},
            metadata={"city": "Toronto"},
        ),
        outcomes=[
            OutcomeSignal(
                outcome_label="10C",
                market_id="1",
                token_id="tok1",
                fair_probability=0.60,
                market_bid_probability=None,
                market_ask_probability=None,
                edge_buy=0.10,
                action=SignalAction.SKIP,
                reasons=["no_orderbook"],
            )
        ],
        metadata={
            "station_trust_status": "trusted",
            "regime_trust_status": "trusted",
            "selected_model_variant": "baseline_gbr",
            "selection_reason": "baseline_default",
        },
    )
    snapshot = OrderBookSnapshot(
        market_group_id=market.market_group_id,
        timestamp=datetime(2026, 3, 31, 0, 0),
        diagnostics={
            "10C": {
                "fetch_status": "no_book",
                "displayed_best_ask": 0.20,
                "displayed_best_bid": 0.10,
            }
        },
    )

    service = MarketDataAuditService()
    rows = service.build_outcome_rows(
        market=market,
        signal=signal,
        orderbook_snapshot=snapshot,
        trusted_only=True,
        stale_after_seconds=300.0,
    )
    report, outcome_frame, by_market_frame, by_regime_frame = service.build_report(
        rows=rows,
        trusted_only=True,
        stale_after_seconds=300.0,
    )

    assert len(rows) == 1
    assert rows[0]["bottleneck_category"] == "no_executable_market"
    assert report["overall"]["usable_executable_ask_count"] == 0
    assert report["bottleneck_counts"] == {"no_executable_market": 1}
    assert len(outcome_frame) == 1
    assert len(by_market_frame) == 1
    assert len(by_regime_frame) == 1
