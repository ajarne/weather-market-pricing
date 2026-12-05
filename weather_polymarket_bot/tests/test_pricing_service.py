# ruff: noqa: S106

from datetime import datetime

import pandas as pd

from weather_polymarket_bot.domain.enums import ExecutionMode, MarketStatus
from weather_polymarket_bot.domain.models import (
    BucketContract,
    FeatureSnapshot,
    MarketRules,
    OrderBookSnapshot,
    OrderLevel,
    OutcomeOrderBook,
    RoundingSpec,
    Station,
    TemperatureBucket,
    WeatherMarket,
)
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)
from weather_polymarket_bot.models.calibration.guarded_hybrid_selector import (
    GuardedHybridSelector,
)
from weather_polymarket_bot.models.risk.limits import RiskLimits
from weather_polymarket_bot.services.pricing_service import PricingService


def test_pricing_service_generates_buy_signal_for_positive_edge() -> None:
    market = WeatherMarket(
        market_group_id="madrid-2026-07-14",
        question="Highest temperature in Madrid on July 14, 2026?",
        status=MarketStatus.PARSED,
        contracts=[
            BucketContract(
                market_id="1",
                slug="low",
                title="29C or below",
                question="Q",
                bucket_label="29C or below",
                token_ids={"Yes": "tok1"},
            ),
            BucketContract(
                market_id="2",
                slug="high",
                title="30C+",
                question="Q",
                bucket_label="30C+",
                token_ids={"Yes": "tok2"},
            ),
        ],
        parsed_rules=MarketRules(
            city="Madrid",
            station=Station(
                station_code="LEMD",
                name="Adolfo Suarez Madrid-Barajas Airport Station",
            ),
            buckets=[
                TemperatureBucket(
                    outcome_name="29C or below",
                    display_label="29C or below",
                    upper_bound=29.0,
                ),
                TemperatureBucket(outcome_name="30C+", display_label="30C+", lower_bound=30.0),
            ],
        ),
    )
    snapshot = FeatureSnapshot(
        market_group_id=market.market_group_id,
        station_code="LEMD",
        target_date=datetime(2026, 7, 14).date(),
        init_time=datetime(2026, 7, 13, 0, 0),
        features={"forecast_max_temp_c": 31.0, "lead_time_hours": 24.0, "month": 7.0},
    )
    orderbooks = OrderBookSnapshot(
        market_group_id=market.market_group_id,
        timestamp=datetime(2026, 7, 13, 0, 0),
        books={
            "29C or below": OutcomeOrderBook(
                market_id="1",
                token_id="tok1",
                outcome_label="29C or below",
                bids=[OrderLevel(price=0.15, size=500)],
                asks=[OrderLevel(price=0.18, size=500)],
            ),
            "30C+": OutcomeOrderBook(
                market_id="2",
                token_id="tok2",
                outcome_label="30C+",
                bids=[OrderLevel(price=0.40, size=500)],
                asks=[OrderLevel(price=0.45, size=500)],
            ),
        },
    )
    signal = PricingService().price_with_snapshot(
        market=market,
        feature_snapshot=snapshot,
        orderbook_snapshot=orderbooks,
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
        execution_mode=ExecutionMode.PAPER,
    )
    high_bucket = next(item for item in signal.outcomes if item.outcome_label == "30C+")
    assert high_bucket.action.value == "buy"
    assert high_bucket.size_usd > 0
    assert signal.metadata["probability_mode"] == "fallback_distribution"


def test_pricing_service_preserves_zero_market_probability() -> None:
    market = WeatherMarket(
        market_group_id="miami-2026-03-29",
        question="Highest temperature in Miami on March 29?",
        status=MarketStatus.PARSED,
        contracts=[
            BucketContract(
                market_id="1",
                slug="low",
                title="71F or below",
                question="Q",
                bucket_label="71F or below",
                token_ids={"Yes": "tok1"},
            ),
        ],
        parsed_rules=MarketRules(
            city="Miami",
            station=Station(station_code="KMIA", name="Miami Intl Airport Station"),
            buckets=[
                TemperatureBucket(
                    outcome_name="71F or below",
                    display_label="71F or below",
                    upper_bound=71.0,
                ),
            ],
        ),
    )
    snapshot = FeatureSnapshot(
        market_group_id=market.market_group_id,
        station_code="KMIA",
        target_date=datetime(2026, 3, 29).date(),
        init_time=datetime(2026, 3, 29, 0, 0),
        features={"forecast_max_temp_c": 20.0, "lead_time_hours": 6.0, "month": 3.0},
    )
    orderbooks = OrderBookSnapshot(
        market_group_id=market.market_group_id,
        timestamp=datetime(2026, 3, 29, 0, 0),
        books={
            "71F or below": OutcomeOrderBook(
                market_id="1",
                token_id="tok1",
                outcome_label="71F or below",
                bids=[OrderLevel(price=0.0, size=500)],
                asks=[OrderLevel(price=0.0, size=500)],
            ),
        },
    )
    signal = PricingService().price_with_snapshot(
        market=market,
        feature_snapshot=snapshot,
        orderbook_snapshot=orderbooks,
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
        execution_mode=ExecutionMode.PAPER,
    )
    assert signal.market_probabilities["71F or below"] == 0.0


def test_pricing_service_keeps_missing_market_probability_as_none() -> None:
    market = WeatherMarket(
        market_group_id="tokyo-2026-03-29",
        question="Highest temperature in Tokyo on March 29?",
        status=MarketStatus.PARSED,
        contracts=[
            BucketContract(
                market_id="1",
                slug="twenty-one",
                title="21C",
                question="Q",
                bucket_label="21C",
                token_ids={"Yes": "tok1"},
            ),
        ],
        parsed_rules=MarketRules(
            city="Tokyo",
            station=Station(station_code="RJTT", name="Tokyo Haneda Airport"),
            buckets=[
                TemperatureBucket(
                    outcome_name="21C",
                    display_label="21C",
                    lower_bound=21.0,
                    upper_bound=21.0,
                ),
            ],
        ),
    )
    snapshot = FeatureSnapshot(
        market_group_id=market.market_group_id,
        station_code="RJTT",
        target_date=datetime(2026, 3, 29).date(),
        init_time=datetime(2026, 3, 29, 0, 0),
        features={"forecast_max_temp_c": 21.0, "lead_time_hours": 6.0, "month": 3.0},
    )
    orderbooks = OrderBookSnapshot(
        market_group_id=market.market_group_id,
        timestamp=datetime(2026, 3, 29, 0, 0),
        books={},
    )
    signal = PricingService().price_with_snapshot(
        market=market,
        feature_snapshot=snapshot,
        orderbook_snapshot=orderbooks,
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
        execution_mode=ExecutionMode.PAPER,
    )
    outcome = signal.outcomes[0]
    assert signal.market_probabilities["21C"] is None
    assert outcome.market_bid_probability is None
    assert outcome.market_ask_probability is None
    assert "missing_orderbook" in outcome.reasons


def test_pricing_service_eliminates_impossible_buckets_from_intraday_observation() -> None:
    market = WeatherMarket(
        market_group_id="chengdu-2026-03-30",
        question="Highest temperature in Chengdu on March 30? ",
        status=MarketStatus.PARSED,
        contracts=[
            BucketContract(
                market_id="1",
                slug="10-below",
                title="10C or below",
                question="Q",
                bucket_label="10C or below",
                token_ids={"Yes": "tok1"},
            ),
            BucketContract(
                market_id="2",
                slug="11c",
                title="11C",
                question="Q",
                bucket_label="11C",
                token_ids={"Yes": "tok2"},
            ),
            BucketContract(
                market_id="3",
                slug="12-plus",
                title="12C+",
                question="Q",
                bucket_label="12C+",
                token_ids={"Yes": "tok3"},
            ),
        ],
        parsed_rules=MarketRules(
            city="Chengdu",
            station=Station(
                station_code="ZUUU",
                name="Chengdu Shuangliu International Airport",
            ),
            buckets=[
                TemperatureBucket(
                    outcome_name="10C or below",
                    display_label="10C or below",
                    upper_bound=10.0,
                ),
                TemperatureBucket(
                    outcome_name="11C",
                    display_label="11C",
                    lower_bound=11.0,
                    upper_bound=11.0,
                    is_exact_value=True,
                ),
                TemperatureBucket(outcome_name="12C+", display_label="12C+", lower_bound=12.0),
            ],
            rounding=RoundingSpec(mode="whole_degree", step=1.0),
        ),
    )
    snapshot = FeatureSnapshot(
        market_group_id=market.market_group_id,
        station_code="ZUUU",
        target_date=datetime(2026, 3, 30).date(),
        init_time=datetime(2026, 3, 30, 0, 0),
        features={
            "forecast_max_temp_c": 12.0,
            "lead_time_hours": 6.0,
            "month": 3.0,
            "observed_max_so_far_c": 11.6,
        },
    )
    orderbooks = OrderBookSnapshot(
        market_group_id=market.market_group_id,
        timestamp=datetime(2026, 3, 30, 12, 0),
        books={},
    )
    signal = PricingService().price_with_snapshot(
        market=market,
        feature_snapshot=snapshot,
        orderbook_snapshot=orderbooks,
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
        execution_mode=ExecutionMode.PAPER,
    )
    low_bucket = next(item for item in signal.outcomes if item.outcome_label == "10C or below")
    exact_bucket = next(item for item in signal.outcomes if item.outcome_label == "11C")
    high_bucket = next(item for item in signal.outcomes if item.outcome_label == "12C+")

    assert low_bucket.fair_probability == 0.0
    assert exact_bucket.fair_probability == 0.0
    assert high_bucket.fair_probability == 1.0
    assert low_bucket.reasons == ["eliminated_by_observation"]
    assert exact_bucket.reasons == ["eliminated_by_observation"]
    assert high_bucket.reasons == ["missing_orderbook"]
    assert signal.metadata["observed_max_so_far_c"] == 11.6
    assert signal.metadata["eliminated_outcomes"] == ["10C or below", "11C"]


def test_pricing_service_splits_missing_best_ask_from_no_orderbook() -> None:
    market = WeatherMarket(
        market_group_id="toronto-2026-03-31",
        question="Highest temperature in Toronto on March 31?",
        status=MarketStatus.PARSED,
        contracts=[
            BucketContract(
                market_id="1",
                slug="10c",
                title="10C",
                question="Q",
                bucket_label="10C",
                token_ids={"Yes": "tok1"},
            ),
            BucketContract(
                market_id="2",
                slug="11c",
                title="11C",
                question="Q",
                bucket_label="11C",
                token_ids={"Yes": "tok2"},
            ),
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
                ),
                TemperatureBucket(
                    outcome_name="11C",
                    display_label="11C",
                    lower_bound=11.0,
                    upper_bound=11.0,
                ),
            ],
        ),
    )
    snapshot = FeatureSnapshot(
        market_group_id=market.market_group_id,
        station_code="CYYZ",
        target_date=datetime(2026, 3, 31).date(),
        init_time=datetime(2026, 3, 31, 0, 0),
        features={"forecast_max_temp_c": 11.0, "lead_time_hours": 6.0, "month": 3.0},
    )
    orderbooks = OrderBookSnapshot(
        market_group_id=market.market_group_id,
        timestamp=datetime(2026, 3, 31, 0, 0),
        books={
            "10C": OutcomeOrderBook(
                market_id="1",
                token_id="tok1",
                outcome_label="10C",
                bids=[OrderLevel(price=0.25, size=25.0)],
                asks=[],
            ),
        },
        diagnostics={
            "10C": {
                "fetch_status": "ok",
                "book_state": "missing_best_ask",
            },
            "11C": {
                "fetch_status": "no_book",
            },
        },
    )
    signal = PricingService().price_with_snapshot(
        market=market,
        feature_snapshot=snapshot,
        orderbook_snapshot=orderbooks,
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
        execution_mode=ExecutionMode.PAPER,
    )

    ten = next(item for item in signal.outcomes if item.outcome_label == "10C")
    eleven = next(item for item in signal.outcomes if item.outcome_label == "11C")

    assert ten.reasons == ["missing_best_ask"]
    assert eleven.reasons == ["no_orderbook"]
    assert signal.metadata["market_data_summary"]["fetch_status_counts"] == {
        "no_book": 1,
        "ok": 1,
    }


def test_pricing_service_uses_calibrated_mode_when_model_is_available() -> None:
    market = WeatherMarket(
        market_group_id="madrid-2026-07-14",
        question="Highest temperature in Madrid on July 14, 2026?",
        status=MarketStatus.PARSED,
        contracts=[
            BucketContract(
                market_id="1",
                slug="low",
                title="29C or below",
                question="Q",
                bucket_label="29C or below",
                token_ids={"Yes": "tok1"},
            ),
            BucketContract(
                market_id="2",
                slug="high",
                title="30C+",
                question="Q",
                bucket_label="30C+",
                token_ids={"Yes": "tok2"},
            ),
        ],
        parsed_rules=MarketRules(
            city="Madrid",
            station=Station(station_code="LEMD", name="Madrid Airport"),
            buckets=[
                TemperatureBucket(
                    outcome_name="29C or below",
                    display_label="29C or below",
                    upper_bound=29.0,
                ),
                TemperatureBucket(
                    outcome_name="30C+",
                    display_label="30C+",
                    lower_bound=30.0,
                ),
            ],
        ),
    )
    snapshot = FeatureSnapshot(
        market_group_id=market.market_group_id,
        station_code="LEMD",
        target_date=datetime(2026, 7, 14).date(),
        init_time=datetime(2026, 7, 13, 0, 0),
        features={
            "forecast_max_temp_c": 30.8,
            "forecast_mean_temp_c": 27.0,
            "lead_time_hours": 24.0,
            "month": 7.0,
        },
    )
    orderbooks = OrderBookSnapshot(
        market_group_id=market.market_group_id,
        timestamp=datetime(2026, 7, 13, 0, 0),
        books={
            "29C or below": OutcomeOrderBook(
                market_id="1",
                token_id="tok1",
                outcome_label="29C or below",
                bids=[OrderLevel(price=0.15, size=500)],
                asks=[OrderLevel(price=0.18, size=500)],
            ),
            "30C+": OutcomeOrderBook(
                market_id="2",
                token_id="tok2",
                outcome_label="30C+",
                bids=[OrderLevel(price=0.40, size=500)],
                asks=[OrderLevel(price=0.45, size=500)],
            ),
        },
    )
    training_frame = pd.DataFrame(
        [
            {
                "forecast_max_temp_c": 27.0,
                "forecast_mean_temp_c": 24.0,
                "lead_time_hours": 24.0,
                "month": 7.0,
                "station_code": "LEMD",
                "lead_time_bucket": "24_48h",
                "observed_max_temperature_c": 27.4,
            },
            {
                "forecast_max_temp_c": 29.0,
                "forecast_mean_temp_c": 26.0,
                "lead_time_hours": 24.0,
                "month": 7.0,
                "station_code": "LEMD",
                "lead_time_bucket": "24_48h",
                "observed_max_temperature_c": 29.3,
            },
            {
                "forecast_max_temp_c": 31.0,
                "forecast_mean_temp_c": 27.5,
                "lead_time_hours": 24.0,
                "month": 7.0,
                "station_code": "LEMD",
                "lead_time_bucket": "24_48h",
                "observed_max_temperature_c": 31.2,
            },
            {
                "forecast_max_temp_c": 33.0,
                "forecast_mean_temp_c": 29.0,
                "lead_time_hours": 24.0,
                "month": 7.0,
                "station_code": "LEMD",
                "lead_time_bucket": "24_48h",
                "observed_max_temperature_c": 33.1,
            },
        ]
    )
    probability_model = BucketProbabilityModel().fit(
        training_frame,
        feature_columns=[
            "forecast_max_temp_c",
            "forecast_mean_temp_c",
            "lead_time_hours",
            "month",
        ],
        target_column="observed_max_temperature_c",
        categorical_feature_columns=["station_code", "lead_time_bucket"],
    )

    signal = PricingService().price_with_snapshot(
        market=market,
        feature_snapshot=snapshot,
        orderbook_snapshot=orderbooks,
        probability_model=probability_model,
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
        execution_mode=ExecutionMode.PAPER,
    )

    assert signal.metadata["probability_mode"] == "calibrated_deterministic"
    assert abs(sum(signal.fair_probabilities.values()) - 1.0) < 1e-9


def test_pricing_service_selects_buy_no_when_opposite_side_has_edge() -> None:
    market = WeatherMarket(
        market_group_id="toronto-2026-04-01",
        question="Highest temperature in Toronto on April 1, 2026?",
        status=MarketStatus.PARSED,
        contracts=[
            BucketContract(
                market_id="1",
                slug="10c",
                title="10C",
                question="Q",
                bucket_label="10C",
                token_ids={"Yes": "yes-1", "No": "no-1"},
            ),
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
                ),
                TemperatureBucket(
                    outcome_name="11C+",
                    display_label="11C+",
                    lower_bound=11.0,
                ),
            ],
        ),
    )
    snapshot = FeatureSnapshot(
        market_group_id=market.market_group_id,
        station_code="CYYZ",
        target_date=datetime(2026, 4, 1).date(),
        init_time=datetime(2026, 4, 1, 0, 0),
        features={"forecast_max_temp_c": 13.0, "lead_time_hours": 6.0, "month": 4.0},
    )
    orderbooks = OrderBookSnapshot(
        market_group_id=market.market_group_id,
        timestamp=datetime(2026, 4, 1, 0, 0),
        books={
            "10C": OutcomeOrderBook(
                market_id="1",
                token_id="yes-1",
                outcome_label="10C",
                bids=[OrderLevel(price=0.70, size=500)],
                asks=[OrderLevel(price=0.75, size=500)],
            ),
        },
        no_books={
            "10C": OutcomeOrderBook(
                market_id="1",
                token_id="no-1",
                outcome_label="10C [NO]",
                bids=[OrderLevel(price=0.10, size=500)],
                asks=[OrderLevel(price=0.12, size=500)],
            ),
        },
        diagnostics={
            "10C": {
                "fetch_status": "ok",
                "book_state": "two_sided",
                "token_id": "yes-1",
            }
        },
        no_diagnostics={
            "10C": {
                "fetch_status": "ok",
                "book_state": "two_sided",
                "token_id": "no-1",
            }
        },
    )
    signal = PricingService().price_with_snapshot(
        market=market,
        feature_snapshot=snapshot,
        orderbook_snapshot=orderbooks,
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
        execution_mode=ExecutionMode.PAPER,
    )

    outcome = signal.outcomes[0]

    assert outcome.selected_direction == "buy_no"
    assert outcome.action.value == "buy"
    assert outcome.selected_token_id == "no-1"
    assert outcome.buy_yes_edge is not None and outcome.buy_yes_edge < 0
    assert outcome.buy_no_edge is not None and outcome.buy_no_edge > 0


def test_pricing_service_exposes_hybrid_selection_metadata() -> None:
    market = WeatherMarket(
        market_group_id="atlanta-2026-07-14",
        question="Highest temperature in Atlanta on July 14, 2026?",
        status=MarketStatus.PARSED,
        contracts=[
            BucketContract(
                market_id="1",
                slug="32-below",
                title="32C or below",
                question="Q",
                bucket_label="32C or below",
                token_ids={"Yes": "tok1"},
            ),
            BucketContract(
                market_id="2",
                slug="33-plus",
                title="33C+",
                question="Q",
                bucket_label="33C+",
                token_ids={"Yes": "tok2"},
            ),
        ],
        parsed_rules=MarketRules(
            city="Atlanta",
            station=Station(station_code="KATL", name="Atlanta Airport"),
            buckets=[
                TemperatureBucket(
                    outcome_name="32C or below",
                    display_label="32C or below",
                    upper_bound=32.0,
                ),
                TemperatureBucket(
                    outcome_name="33C+",
                    display_label="33C+",
                    lower_bound=33.0,
                ),
            ],
        ),
    )
    snapshot = FeatureSnapshot(
        market_group_id=market.market_group_id,
        station_code="KATL",
        target_date=datetime(2026, 7, 14).date(),
        init_time=datetime(2026, 7, 13, 0, 0),
        features={
            "forecast_max_temp_c": 32.0,
            "forecast_mean_temp_c": 27.0,
            "forecast_first_temp_c": 24.0,
            "forecast_last_temp_c": 26.0,
            "diurnal_spread_c": 8.0,
            "local_gradient_c": 1.2,
            "peak_hour_local": 16.0,
            "recent_obs_last_c": 28.0,
            "recent_obs_3day_mean_c": 27.5,
            "lead_time_hours": 30.0,
            "month": 7.0,
        },
    )
    orderbooks = OrderBookSnapshot(
        market_group_id=market.market_group_id,
        timestamp=datetime(2026, 7, 13, 0, 0),
        books={
            "32C or below": OutcomeOrderBook(
                market_id="1",
                token_id="tok1",
                outcome_label="32C or below",
                bids=[OrderLevel(price=0.20, size=500)],
                asks=[OrderLevel(price=0.22, size=500)],
            ),
            "33C+": OutcomeOrderBook(
                market_id="2",
                token_id="tok2",
                outcome_label="33C+",
                bids=[OrderLevel(price=0.35, size=500)],
                asks=[OrderLevel(price=0.40, size=500)],
            ),
        },
    )
    training_frame = pd.DataFrame(
        [
            {
                "forecast_max_temp_c": 29.0,
                "forecast_mean_temp_c": 25.0,
                "forecast_first_temp_c": 22.0,
                "forecast_last_temp_c": 24.0,
                "diurnal_spread_c": 7.0,
                "local_gradient_c": 1.1,
                "peak_hour_local": 15.0,
                "recent_obs_last_c": 26.0,
                "recent_obs_3day_mean_c": 25.5,
                "lead_time_hours": 30.0,
                "month": 7.0,
                "station_code": "KATL",
                "lead_time_bucket": "24_48h",
                "observed_max_temperature_c": 32.0,
            },
            {
                "forecast_max_temp_c": 30.0,
                "forecast_mean_temp_c": 25.5,
                "forecast_first_temp_c": 22.5,
                "forecast_last_temp_c": 24.5,
                "diurnal_spread_c": 7.2,
                "local_gradient_c": 1.2,
                "peak_hour_local": 15.0,
                "recent_obs_last_c": 26.5,
                "recent_obs_3day_mean_c": 26.0,
                "lead_time_hours": 30.0,
                "month": 7.0,
                "station_code": "KATL",
                "lead_time_bucket": "24_48h",
                "observed_max_temperature_c": 33.0,
            },
            {
                "forecast_max_temp_c": 31.0,
                "forecast_mean_temp_c": 26.0,
                "forecast_first_temp_c": 23.0,
                "forecast_last_temp_c": 25.0,
                "diurnal_spread_c": 7.4,
                "local_gradient_c": 1.3,
                "peak_hour_local": 16.0,
                "recent_obs_last_c": 27.0,
                "recent_obs_3day_mean_c": 26.5,
                "lead_time_hours": 30.0,
                "month": 7.0,
                "station_code": "KATL",
                "lead_time_bucket": "24_48h",
                "observed_max_temperature_c": 34.0,
            },
            {
                "forecast_max_temp_c": 32.0,
                "forecast_mean_temp_c": 26.5,
                "forecast_first_temp_c": 23.5,
                "forecast_last_temp_c": 25.5,
                "diurnal_spread_c": 7.6,
                "local_gradient_c": 1.4,
                "peak_hour_local": 16.0,
                "recent_obs_last_c": 27.5,
                "recent_obs_3day_mean_c": 27.0,
                "lead_time_hours": 30.0,
                "month": 7.0,
                "station_code": "KATL",
                "lead_time_bucket": "24_48h",
                "observed_max_temperature_c": 35.0,
            },
        ]
    )
    feature_columns = [
        "forecast_max_temp_c",
        "forecast_mean_temp_c",
        "forecast_first_temp_c",
        "forecast_last_temp_c",
        "diurnal_spread_c",
        "local_gradient_c",
        "peak_hour_local",
        "recent_obs_last_c",
        "recent_obs_3day_mean_c",
        "lead_time_hours",
        "month",
    ]
    baseline_model = BucketProbabilityModel().fit(
        training_frame,
        feature_columns=feature_columns,
        target_column="observed_max_temperature_c",
        categorical_feature_columns=["station_code", "lead_time_bucket"],
    )
    warm_model = BucketProbabilityModel(
        model_variant=BucketProbabilityModel.WARM_UPLIFT_VARIANT
    ).fit(
        training_frame,
        feature_columns=feature_columns,
        target_column="observed_max_temperature_c",
        categorical_feature_columns=["station_code", "lead_time_bucket"],
    )
    hybrid_model = GuardedHybridSelector(
        baseline_model=baseline_model,
        warm_uplift_model=warm_model,
        regime_rules={
            "KATL|24_48h": {
                "selected_model_variant": BucketProbabilityModel.WARM_UPLIFT_VARIANT,
                "selection_reason": "warm_uplift_clear_regime_gain",
                "hybrid_eligible": True,
            }
        },
        guard_stations=["CYYZ", "EDDM"],
    )

    signal = PricingService().price_with_snapshot(
        market=market,
        feature_snapshot=snapshot,
        orderbook_snapshot=orderbooks,
        probability_model=hybrid_model,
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
        execution_mode=ExecutionMode.PAPER,
    )

    assert signal.metadata["probability_mode"] == "calibrated_deterministic_guarded_hybrid"
    assert signal.metadata["selected_model_variant"] == "warm_uplift_gbr"
    assert signal.metadata["selection_reason"] == "warm_uplift_clear_regime_gain"
    assert signal.metadata["hybrid_eligible"] is True
    assert signal.metadata["fallback_to_baseline"] is False


def test_pricing_service_marks_orderbook_disabled_contract() -> None:
    market = WeatherMarket(
        market_group_id="ankara-2026-04-01",
        question="Highest temperature in Ankara on April 1?",
        status=MarketStatus.PARSED,
        contracts=[
            BucketContract(
                market_id="1",
                slug="15c",
                title="15C",
                question="Q",
                bucket_label="15C",
                token_ids={"Yes": "yes-token", "No": "no-token"},
                enable_order_book=False,
            )
        ],
        parsed_rules=MarketRules(
            city="Ankara",
            station=Station(station_code="LTAC", name="Ankara"),
            buckets=[
                TemperatureBucket(
                    outcome_name="15C",
                    display_label="15C",
                    lower_bound=15.0,
                    upper_bound=15.0,
                    is_exact_value=True,
                )
            ],
        ),
    )
    snapshot = FeatureSnapshot(
        market_group_id=market.market_group_id,
        station_code="LTAC",
        target_date=datetime(2026, 4, 1).date(),
        init_time=datetime(2026, 3, 31, 12, 0),
        features={"forecast_max_temp_c": 15.0, "lead_time_hours": 12.0, "month": 4.0},
    )
    orderbooks = OrderBookSnapshot(
        market_group_id=market.market_group_id,
        timestamp=datetime(2026, 3, 31, 12, 0),
        yes_diagnostics={"15C": {"fetch_status": "orderbook_disabled", "token_id": "yes-token"}},
        no_diagnostics={"15C": {"fetch_status": "orderbook_disabled", "token_id": "no-token"}},
    )

    signal = PricingService().price_with_snapshot(
        market=market,
        feature_snapshot=snapshot,
        orderbook_snapshot=orderbooks,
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
        execution_mode=ExecutionMode.PAPER,
    )

    assert signal.outcomes[0].reasons == ["orderbook_disabled"]
