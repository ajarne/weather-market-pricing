from datetime import UTC, datetime

from weather_polymarket_bot.domain.enums import ExecutionMode, SignalAction, TemperatureUnit
from weather_polymarket_bot.domain.models import (
    ContinuousDistribution,
    FeatureSnapshot,
    HistoricalObservation,
    MarketRules,
    MarketSignal,
    OutcomeSignal,
    RoundingSpec,
    Station,
    TemperatureBucket,
    WeatherMarket,
)
from weather_polymarket_bot.services.primary_lane_paper_trading_service import (
    PrimaryLanePaperTradingService,
)
from weather_polymarket_bot.services.signal_simulation_service import (
    SignalSimulationService,
)


def _trusted_signal(
    *,
    market_group_id: str,
    station_code: str,
    city: str,
    target_date: str,
    created_at: datetime,
    lead_time_hours: float,
    outcome_label: str,
    selected_direction: str,
    market_price: float,
    net_ev: float,
    trade_allowed_edge: bool = True,
) -> MarketSignal:
    fair_yes = 0.62 if selected_direction == "buy_yes" else 0.35
    fair_no = 1.0 - fair_yes
    buy_yes_edge = fair_yes - market_price
    buy_no_edge = fair_no - market_price
    return MarketSignal(
        market_group_id=market_group_id,
        question="Highest temperature market",
        created_at=created_at,
        mode=ExecutionMode.PAPER,
        distribution=ContinuousDistribution(mean=18.0, std=1.0),
        fair_probabilities={outcome_label: fair_yes},
        market_probabilities={outcome_label: market_price},
        feature_snapshot=FeatureSnapshot(
            market_group_id=market_group_id,
            station_code=station_code,
            target_date=datetime.fromisoformat(target_date).date(),
            init_time=created_at,
            features={"lead_time_hours": lead_time_hours, "forecast_max_temp_c": 18.0},
            metadata={"city": city, "station_timezone": "UTC"},
        ),
        outcomes=[
            OutcomeSignal(
                outcome_label=outcome_label,
                market_id=f"{market_group_id}-market",
                token_id=f"{market_group_id}-token",
                fair_probability=fair_yes,
                market_bid_probability=max(market_price - 0.02, 0.0),
                market_ask_probability=market_price,
                edge_buy=buy_yes_edge if selected_direction == "buy_yes" else buy_no_edge,
                yes_token_id=f"{market_group_id}-yes",
                no_token_id=f"{market_group_id}-no",
                yes_market_bid_probability=max(market_price - 0.02, 0.0),
                yes_market_ask_probability=market_price,
                no_market_bid_probability=max(1.0 - market_price - 0.02, 0.0),
                no_market_ask_probability=1.0 - market_price,
                fair_no_probability=fair_no,
                buy_yes_edge=buy_yes_edge,
                buy_no_edge=buy_no_edge,
                buy_yes_relative_edge=buy_yes_edge / market_price if market_price else None,
                buy_no_relative_edge=buy_no_edge / market_price if market_price else None,
                buy_yes_net_ev=net_ev if selected_direction == "buy_yes" else -0.02,
                buy_no_net_ev=net_ev if selected_direction == "buy_no" else -0.02,
                buy_yes_edge_attractive=selected_direction == "buy_yes" and trade_allowed_edge,
                buy_no_edge_attractive=selected_direction == "buy_no" and trade_allowed_edge,
                buy_yes_executable=True,
                buy_no_executable=True,
                buy_yes_edge_policy_passed=selected_direction == "buy_yes" and trade_allowed_edge,
                buy_no_edge_policy_passed=selected_direction == "buy_no" and trade_allowed_edge,
                edge_policy_name="hybrid",
                uncertainty_std_c=1.1,
                uncertainty_tier="low",
                uncertainty_fallback_level="station_lead_time",
                selected_direction=selected_direction,
                selected_token_id=(
                    f"{market_group_id}-yes"
                    if selected_direction == "buy_yes"
                    else f"{market_group_id}-no"
                ),
                selected_market_bid_probability=max(market_price - 0.02, 0.0),
                selected_market_ask_probability=market_price,
                selected_edge=buy_yes_edge if selected_direction == "buy_yes" else buy_no_edge,
                selected_relative_edge=(
                    buy_yes_edge / market_price
                    if selected_direction == "buy_yes" and market_price
                    else buy_no_edge / market_price
                    if market_price
                    else None
                ),
                selected_net_ev=net_ev,
                selected_net_relative_edge=net_ev / market_price if market_price else None,
                selected_uncertainty_hurdle=0.01,
                selected_relative_hurdle=0.08,
                selected_effective_ask_probability=market_price + 0.003,
                selected_side_executable=True,
                attractive_direction=selected_direction if trade_allowed_edge else "none",
                attractive_side_executable=trade_allowed_edge,
                action=SignalAction.BUY if trade_allowed_edge and net_ev > 0 else SignalAction.SKIP,
                kelly_fraction=0.02,
                size_usd=50.0 if trade_allowed_edge and net_ev > 0 else 0.0,
                reasons=[] if trade_allowed_edge and net_ev > 0 else ["net_ev_non_positive"],
            )
        ],
        metadata={
            "probability_mode": "calibrated_deterministic_guarded_hybrid",
            "selected_model_variant": "baseline_gbr",
            "selection_reason": "guard_station_protected",
            "station_trust_status": "trusted",
            "regime_trust_status": "trusted",
            "hybrid_eligible": False,
            "fallback_to_baseline": True,
            "calibration_quality_flag": "trusted",
            "model_confidence_flag": "high",
            "trust_limitation_class": "trusted",
            "station_row_count": 40,
            "station_unique_dates": 21,
            "regime_row_count": 18,
            "regime_unique_dates": 10,
        },
    )


def _market(market_group_id: str, station_code: str, city: str, target_date: str) -> WeatherMarket:
    return WeatherMarket(
        market_group_id=market_group_id,
        question="Highest temperature market",
        contracts=[],
        parsed_rules=MarketRules(
            city=city,
            target_date=datetime.fromisoformat(target_date).date(),
            station=Station(
                station_code=station_code,
                name=f"{city} Airport",
                timezone="UTC",
                unit=TemperatureUnit.CELSIUS,
            ),
            buckets=[
                TemperatureBucket(
                    outcome_name="low",
                    display_label="17C or below",
                    upper_bound=17.0,
                    unit=TemperatureUnit.CELSIUS,
                ),
                TemperatureBucket(
                    outcome_name="high",
                    display_label="18C+",
                    lower_bound=18.0,
                    unit=TemperatureUnit.CELSIUS,
                ),
            ],
            rounding=RoundingSpec(mode="integer_bucket", step=1.0),
        ),
    )


def test_primary_lane_paper_workflow_replays_positions_and_resolves_history() -> None:
    service = PrimaryLanePaperTradingService(
        target_regimes=["RJTT|24_48h", "EDDM|12_24h"],
        monitor_regimes=["LTAC|12_24h"],
    )
    simulation_service = SignalSimulationService()

    rjtt_market = _market("rjtt-2026-04-01", "RJTT", "Tokyo", "2026-04-01")
    eddm_market = _market("eddm-2026-04-03", "EDDM", "Munich", "2026-04-03")

    signals = [
        _trusted_signal(
            market_group_id="rjtt-2026-04-01",
            station_code="RJTT",
            city="Tokyo",
            target_date="2026-04-01",
            created_at=datetime(2026, 3, 31, 0, 0, tzinfo=UTC),
            lead_time_hours=30.0,
            outcome_label="18C+",
            selected_direction="buy_yes",
            market_price=0.40,
            net_ev=0.14,
        ),
        _trusted_signal(
            market_group_id="rjtt-2026-04-01",
            station_code="RJTT",
            city="Tokyo",
            target_date="2026-04-01",
            created_at=datetime(2026, 3, 31, 2, 0, tzinfo=UTC),
            lead_time_hours=30.0,
            outcome_label="18C+",
            selected_direction="buy_yes",
            market_price=0.38,
            net_ev=0.16,
        ),
        _trusted_signal(
            market_group_id="eddm-2026-04-03",
            station_code="EDDM",
            city="Munich",
            target_date="2026-04-03",
            created_at=datetime(2026, 4, 2, 0, 0, tzinfo=UTC),
            lead_time_hours=18.0,
            outcome_label="18C+",
            selected_direction="buy_no",
            market_price=0.30,
            net_ev=0.12,
        ),
        _trusted_signal(
            market_group_id="eddm-2026-04-03",
            station_code="EDDM",
            city="Munich",
            target_date="2026-04-03",
            created_at=datetime(2026, 4, 2, 1, 0, tzinfo=UTC),
            lead_time_hours=18.0,
            outcome_label="18C+",
            selected_direction="buy_no",
            market_price=0.45,
            net_ev=-0.01,
            trade_allowed_edge=False,
        ),
    ]
    observation_lookup = {
        ("RJTT", datetime(2026, 4, 1).date()): HistoricalObservation(
            station_code="RJTT",
            observed_date=datetime(2026, 4, 1).date(),
            max_temperature=18.4,
            unit=TemperatureUnit.CELSIUS,
            source_name="test",
            retrieval_time=datetime(2026, 4, 1, 23, 0, tzinfo=UTC),
        )
    }
    workflow = service.build_workflow(
        signals=signals,
        market_lookup={
            rjtt_market.market_group_id: rjtt_market,
            eddm_market.market_group_id: eddm_market,
        },
        observation_lookup=observation_lookup,
        simulation_service=simulation_service,
        lane_summary={"status": "ok"},
    )

    decisions = workflow["decisions_frame"]
    entries = workflow["entries_frame"]
    open_positions = workflow["open_positions_frame"]
    closed_positions = workflow["closed_positions_frame"]
    comparison = workflow["lane_comparison_report"]

    assert len(entries) == 2
    assert len(closed_positions) == 1
    assert closed_positions.iloc[0]["lane_regime"] == "RJTT|24_48h"
    assert bool(closed_positions.iloc[0]["won_trade"]) is True
    assert len(open_positions) == 1
    assert open_positions.iloc[0]["lane_regime"] == "EDDM|12_24h"
    assert comparison["stronger_lane"] == "RJTT|24_48h"
    assert bool(entries.loc[entries["lane_regime"] == "RJTT|24_48h"].iloc[0]["signal_recurred_across_snapshots"]) is True
    assert bool(
        decisions.loc[decisions["lane_regime"] == "RJTT|24_48h", "trade_signal_recurred_across_snapshots"]
        .fillna(False)
        .any()
    ) is True
    assert workflow["blocked_reason_report"]["by_lane"]["EDDM|12_24h"]["net_ev_non_positive"] == 1
