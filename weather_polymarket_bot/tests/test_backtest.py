# ruff: noqa: S106

from datetime import datetime

from weather_polymarket_bot.backtesting.simulator import BacktestScenario, BacktestSimulator
from weather_polymarket_bot.domain.enums import MarketStatus
from weather_polymarket_bot.domain.models import (
    BucketContract,
    FeatureSnapshot,
    MarketRules,
    OrderBookSnapshot,
    OrderLevel,
    OutcomeOrderBook,
    Station,
    TemperatureBucket,
    WeatherMarket,
)
from weather_polymarket_bot.models.risk.limits import RiskLimits
from weather_polymarket_bot.services.pricing_service import PricingService
from weather_polymarket_bot.services.signal_simulation_service import (
    SignalSimulationService,
)


def test_backtest_produces_positive_pnl_when_winning_bucket_is_underpriced() -> None:
    market = WeatherMarket(
        market_group_id="market",
        question="Highest temperature in Madrid on July 14, 2026?",
        status=MarketStatus.PARSED,
        contracts=[
            BucketContract(
                market_id="low",
                slug="low",
                title="29°C or below",
                question="Q",
                bucket_label="29°C or below",
                token_ids={"Yes": "tok1"},
            ),
            BucketContract(
                market_id="high",
                slug="high",
                title="30°C+",
                question="Q",
                bucket_label="30°C+",
                token_ids={"Yes": "tok2"},
            ),
        ],
        parsed_rules=MarketRules(
            station=Station(station_code="LEMD", name="Madrid"),
            buckets=[
                TemperatureBucket(
                    outcome_name="29°C or below",
                    display_label="29°C or below",
                    upper_bound=29.0,
                ),
                TemperatureBucket(outcome_name="30°C+", display_label="30°C+", lower_bound=30.0),
            ],
        ),
    )
    feature_snapshot = FeatureSnapshot(
        market_group_id="market",
        station_code="LEMD",
        target_date=datetime(2026, 7, 14).date(),
        init_time=datetime(2026, 7, 13, 0, 0),
        features={"forecast_max_temp_c": 31.0, "lead_time_hours": 24.0, "month": 7.0},
    )
    orderbook_snapshot = OrderBookSnapshot(
        market_group_id="market",
        timestamp=datetime(2026, 7, 13, 0, 0),
        books={
            "29°C or below": OutcomeOrderBook(
                market_id="low",
                token_id="tok1",
                outcome_label="29°C or below",
                bids=[OrderLevel(price=0.10, size=500)],
                asks=[OrderLevel(price=0.12, size=500)],
            ),
            "30°C+": OutcomeOrderBook(
                market_id="high",
                token_id="tok2",
                outcome_label="30°C+",
                bids=[OrderLevel(price=0.35, size=500)],
                asks=[OrderLevel(price=0.40, size=500)],
            ),
        },
    )
    simulator = BacktestSimulator(PricingService())
    result = simulator.run(
        scenarios=[
            BacktestScenario(
                market=market,
                feature_snapshot=feature_snapshot,
                orderbook_snapshot=orderbook_snapshot,
                realized_temperature_c=31.2,
            )
        ],
        probability_model=None,
        risk_limits=RiskLimits(
            bankroll_usd=10_000,
            max_position_fraction=0.05,
            max_city_day_fraction=0.10,
            max_total_exposure_fraction=0.20,
            min_edge_threshold=0.01,
            min_orderbook_depth=50,
            max_model_std_c=4.0,
            min_minutes_to_resolution=0,
        ),
        consensus_shrink=0.0,
        fee_bps=0.0,
        slippage_bps=0.0,
        simulation_service=SignalSimulationService(
            hybrid_regimes=[],
            require_trusted_station=False,
            require_trusted_regime=False,
            require_calibrated_mode=False,
            allow_fallback_mode=True,
        ),
    )
    assert result.total_pnl > 0
    assert result.turnover > 0
    simulation_summary = result.metadata["simulation_summary"]
    assert simulation_summary["allowed_trade_count"] == 2
    assert simulation_summary["blocked_trade_count"] == 0

