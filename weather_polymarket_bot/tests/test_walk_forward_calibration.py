from __future__ import annotations

from datetime import datetime

import pandas as pd

from weather_polymarket_bot.config import AppSettings, CalibrationRuntimeConfig, RuntimeConfig
from weather_polymarket_bot.domain.enums import ExecutionMode, MarketStatus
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
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)
from weather_polymarket_bot.models.risk.limits import RiskLimits
from weather_polymarket_bot.pipelines import fit_calibration
from weather_polymarket_bot.services.calibration_evaluation_service import (
    CalibrationEvaluationService,
)
from weather_polymarket_bot.services.pricing_service import PricingService


def _bucket_metadata() -> list[dict[str, object]]:
    return [
        {
            "outcome_name": "19C or below",
            "display_label": "19C or below",
            "lower_bound": None,
            "upper_bound": 19.0,
            "lower_inclusive": True,
            "upper_inclusive": True,
            "unit": "C",
            "is_exact_value": False,
        },
        {
            "outcome_name": "20C+",
            "display_label": "20C+",
            "lower_bound": 20.0,
            "upper_bound": None,
            "lower_inclusive": True,
            "upper_inclusive": True,
            "unit": "C",
            "is_exact_value": False,
        },
    ]


def _walk_forward_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    bucket_metadata = _bucket_metadata()
    dates = ["2026-03-20", "2026-03-21", "2026-03-22", "2026-03-23"]
    for index, target_date in enumerate(dates):
        rows.append(
            {
                "market_group_id": f"madrid-{index}",
                "station_code": "LEMD",
                "city": "Madrid",
                "target_date": target_date,
                "station_timezone": "Europe/Madrid",
                "forecast_init_time": f"2026-03-{19 + index:02d}T00:00:00Z",
                "forecast_source": "open_meteo_gfs_graphcast025",
                "forecast_source_version": "v1",
                "lead_time_bucket": "24_48h",
                "lead_time_hours": 24.0,
                "month": 3.0,
                "forecast_max_temp_c": 18.5 + index,
                "forecast_mean_temp_c": 15.0 + index,
                "recent_obs_last_c": 17.0 + index,
                "realized_max_temperature_c": 18.7 + index,
                "bucket_metadata": bucket_metadata,
                "rounding_metadata": {"mode": "whole_degree", "step": 1.0},
            }
        )
        rows.append(
            {
                "market_group_id": f"miami-{index}",
                "station_code": "KMIA",
                "city": "Miami",
                "target_date": target_date,
                "station_timezone": "America/New_York",
                "forecast_init_time": f"2026-03-{19 + index:02d}T06:00:00Z",
                "forecast_source": "open_meteo_gfs_graphcast025",
                "forecast_source_version": "v1",
                "lead_time_bucket": "12_24h",
                "lead_time_hours": 12.0,
                "month": 3.0,
                "forecast_max_temp_c": 27.0 + index,
                "forecast_mean_temp_c": 24.0 + index,
                "recent_obs_last_c": 26.0 + index,
                "realized_max_temperature_c": 27.3 + index,
                "bucket_metadata": bucket_metadata,
                "rounding_metadata": {"mode": "whole_degree", "step": 1.0},
            }
        )
    return pd.DataFrame(rows)


def _runtime_config() -> RuntimeConfig:
    return RuntimeConfig(
        calibration=CalibrationRuntimeConfig(
            min_station_history=2,
            min_station_lead_history=2,
            min_station_month_lead_history=1,
            min_lead_time_history=2,
            min_month_history=2,
            min_walk_forward_train_dates=2,
            walk_forward_test_dates=1,
            walk_forward_step_dates=1,
            high_confidence_std_c=2.0,
            medium_confidence_std_c=3.0,
            trusted_station_min_unique_dates=2,
            trusted_regime_min_unique_dates=1,
            trusted_station_max_rmse_c=5.0,
            trusted_regime_max_rmse_c=5.0,
            trusted_station_max_residual_std_c=3.0,
            trusted_regime_max_residual_std_c=3.0,
            trusted_station_max_bucket_log_loss=2.0,
            trusted_regime_max_bucket_log_loss=2.0,
            trusted_station_max_bucket_brier_score=1.0,
            trusted_regime_max_bucket_brier_score=1.0,
        )
    )


def _risk_limits() -> RiskLimits:
    return RiskLimits(
        bankroll_usd=10_000.0,
        max_position_fraction=0.05,
        max_city_day_fraction=0.10,
        max_total_exposure_fraction=0.20,
        min_edge_threshold=0.01,
        min_orderbook_depth=50.0,
        max_model_std_c=4.0,
        min_minutes_to_resolution=0,
    )


def test_walk_forward_evaluation_uses_time_splits() -> None:
    frame = _walk_forward_frame()
    runtime_config = _runtime_config()

    report, predictions, _ = CalibrationEvaluationService(
        runtime_config.calibration
    ).walk_forward_evaluate(
        frame,
        feature_columns=fit_calibration.select_feature_columns(frame),
        categorical_feature_columns=["station_code", "lead_time_bucket"],
    )

    assert report["mode"] == "walk_forward"
    assert report["fold_count"] == 2
    assert set(predictions["target_date"]) == {"2026-03-22", "2026-03-23"}
    assert all(
        fold["train_end_date"] < fold["test_start_date"]
        for fold in report["folds"]
    )
    assert report["overall"]["rows"] == 4


def test_walk_forward_evaluation_reports_insufficient_history() -> None:
    frame = _walk_forward_frame().iloc[:2].copy()
    runtime_config = _runtime_config()

    report, predictions, grouped = CalibrationEvaluationService(
        runtime_config.calibration
    ).walk_forward_evaluate(
        frame,
        feature_columns=fit_calibration.select_feature_columns(frame),
        categorical_feature_columns=["station_code", "lead_time_bucket"],
    )

    assert report["status"] == "insufficient_unique_dates"
    assert report["available_training_rows"] == 2
    assert report["available_target_dates"] == 1
    assert predictions.empty
    assert grouped == {}


def test_fit_calibration_saves_walk_forward_artifacts(tmp_path, monkeypatch) -> None:
    frame = _walk_forward_frame()
    runtime_config = _runtime_config()
    monkeypatch.setattr(
        fit_calibration,
        "build_training_data",
        lambda settings, runtime_config: frame.copy(),
    )
    settings = AppSettings(model_artifact_dir=str(tmp_path), debug=False)

    model, diagnostics = fit_calibration.run(settings, runtime_config)

    assert model is not None
    assert model.out_of_sample_summary["overall"]["rows"] == 4
    assert diagnostics["walk_forward_overall"]["rows"] == 4
    assert (tmp_path / "bucket_probability_model.pkl").exists()
    assert (tmp_path / "calibration_walk_forward_report.json").exists()
    assert (tmp_path / "calibration_walk_forward_predictions.csv").exists()

    loaded = BucketProbabilityModel.load(tmp_path / "bucket_probability_model.pkl")
    assert loaded.out_of_sample_summary["overall"]["rows"] == 4


def test_pricing_service_exposes_trust_metadata_for_supported_station() -> None:
    frame = _walk_forward_frame()
    runtime_config = _runtime_config()
    model = BucketProbabilityModel(trust_config=fit_calibration._trust_config(runtime_config))
    model.fit(
        frame,
        feature_columns=fit_calibration.select_feature_columns(frame),
        target_column="realized_max_temperature_c",
        categorical_feature_columns=["station_code", "lead_time_bucket"],
        trust_config=fit_calibration._trust_config(runtime_config),
    )
    report, _, _ = CalibrationEvaluationService(runtime_config.calibration).walk_forward_evaluate(
        frame,
        feature_columns=fit_calibration.select_feature_columns(frame),
        categorical_feature_columns=["station_code", "lead_time_bucket"],
    )
    model.out_of_sample_summary = report

    market = WeatherMarket(
        market_group_id="madrid-2026-03-24",
        question="Highest temperature in Madrid on March 24, 2026?",
        status=MarketStatus.PARSED,
        contracts=[
            BucketContract(
                market_id="1",
                slug="low",
                title="19C or below",
                question="Q",
                bucket_label="19C or below",
                token_ids={"Yes": "tok1"},
            ),
            BucketContract(
                market_id="2",
                slug="high",
                title="20C+",
                question="Q",
                bucket_label="20C+",
                token_ids={"Yes": "tok2"},
            ),
        ],
        parsed_rules=MarketRules(
            city="Madrid",
            station=Station(station_code="LEMD", name="Madrid Airport"),
            buckets=[
                TemperatureBucket(
                    outcome_name="19C or below",
                    display_label="19C or below",
                    upper_bound=19.0,
                ),
                TemperatureBucket(
                    outcome_name="20C+",
                    display_label="20C+",
                    lower_bound=20.0,
                ),
            ],
        ),
    )
    snapshot = FeatureSnapshot(
        market_group_id=market.market_group_id,
        station_code="LEMD",
        target_date=datetime(2026, 3, 24).date(),
        init_time=datetime(2026, 3, 23, 0, 0),
        features={
            "forecast_max_temp_c": 22.0,
            "forecast_mean_temp_c": 19.0,
            "lead_time_hours": 24.0,
            "month": 3.0,
            "recent_obs_last_c": 18.0,
        },
        metadata={"city": "Madrid"},
    )
    orderbooks = OrderBookSnapshot(
        market_group_id=market.market_group_id,
        timestamp=datetime(2026, 3, 23, 0, 0),
        books={
            "19C or below": OutcomeOrderBook(
                market_id="1",
                token_id="tok1",  # noqa: S106
                outcome_label="19C or below",
                bids=[OrderLevel(price=0.20, size=500.0)],
                asks=[OrderLevel(price=0.25, size=500.0)],
            ),
            "20C+": OutcomeOrderBook(
                market_id="2",
                token_id="tok2",  # noqa: S106
                outcome_label="20C+",
                bids=[OrderLevel(price=0.60, size=500.0)],
                asks=[OrderLevel(price=0.65, size=500.0)],
            ),
        },
    )

    signal = PricingService().price_with_snapshot(
        market=market,
        feature_snapshot=snapshot,
        orderbook_snapshot=orderbooks,
        probability_model=model,
        risk_limits=_risk_limits(),
        consensus_shrink=0.0,
        fee_bps=0.0,
        slippage_bps=0.0,
        execution_mode=ExecutionMode.PAPER,
    )

    assert signal.metadata["probability_mode"] == "calibrated_deterministic"
    assert signal.metadata["coverage_count"] >= 2
    assert signal.metadata["calibration_quality_flag"] == "trusted"
    assert signal.metadata["model_confidence_flag"] in {"high", "medium"}
    assert signal.metadata["below_minimum_history_threshold"] is False
    assert signal.metadata["station_trust_status"] == "trusted"
    assert signal.metadata["regime_trust_status"] == "trusted"
    assert signal.metadata["trust_limitation_class"] == "trusted"
    assert signal.metadata["regime_rows_needed_for_trust"] == 0
    assert signal.metadata["regime_unique_dates_needed_for_trust"] == 0
    assert signal.metadata["trust_failure_reason"] is None


def test_pricing_service_flags_unseen_station_as_low_confidence() -> None:
    frame = _walk_forward_frame()
    runtime_config = _runtime_config()
    model = BucketProbabilityModel(trust_config=fit_calibration._trust_config(runtime_config))
    model.fit(
        frame,
        feature_columns=fit_calibration.select_feature_columns(frame),
        target_column="realized_max_temperature_c",
        categorical_feature_columns=["station_code", "lead_time_bucket"],
        trust_config=fit_calibration._trust_config(runtime_config),
    )
    report, _, _ = CalibrationEvaluationService(runtime_config.calibration).walk_forward_evaluate(
        frame,
        feature_columns=fit_calibration.select_feature_columns(frame),
        categorical_feature_columns=["station_code", "lead_time_bucket"],
    )
    model.out_of_sample_summary = report

    market = WeatherMarket(
        market_group_id="unknown-2026-03-24",
        question="Highest temperature in Testville on March 24, 2026?",
        status=MarketStatus.PARSED,
        contracts=[
            BucketContract(
                market_id="1",
                slug="high",
                title="20C+",
                question="Q",
                bucket_label="20C+",
                token_ids={"Yes": "tok2"},
            ),
        ],
        parsed_rules=MarketRules(
            city="Testville",
            station=Station(station_code="TEST", name="Test Station"),
            buckets=[
                TemperatureBucket(
                    outcome_name="20C+",
                    display_label="20C+",
                    lower_bound=20.0,
                ),
            ],
        ),
    )
    snapshot = FeatureSnapshot(
        market_group_id=market.market_group_id,
        station_code="TEST",
        target_date=datetime(2026, 3, 24).date(),
        init_time=datetime(2026, 3, 23, 0, 0),
        features={
            "forecast_max_temp_c": 22.0,
            "forecast_mean_temp_c": 19.0,
            "lead_time_hours": 24.0,
            "month": 3.0,
            "recent_obs_last_c": 18.0,
        },
        metadata={"city": "Testville"},
    )
    orderbooks = OrderBookSnapshot(
        market_group_id=market.market_group_id,
        timestamp=datetime(2026, 3, 23, 0, 0),
        books={
            "20C+": OutcomeOrderBook(
                market_id="1",
                token_id="tok2",  # noqa: S106
                outcome_label="20C+",
                bids=[OrderLevel(price=0.60, size=500.0)],
                asks=[OrderLevel(price=0.65, size=500.0)],
            ),
        },
    )

    signal = PricingService().price_with_snapshot(
        market=market,
        feature_snapshot=snapshot,
        orderbook_snapshot=orderbooks,
        probability_model=model,
        risk_limits=_risk_limits(),
        consensus_shrink=0.0,
        fee_bps=0.0,
        slippage_bps=0.0,
        execution_mode=ExecutionMode.PAPER,
    )

    assert signal.metadata["calibration_quality_flag"] == "unseen_station"
    assert signal.metadata["model_confidence_flag"] == "low"
    assert signal.metadata["below_minimum_history_threshold"] is True
    assert signal.metadata["station_trust_status"] == "unknown"
    assert signal.metadata["regime_trust_status"] == "unknown"
    assert signal.metadata["trust_limitation_class"] == "low_coverage_limited"
    assert signal.metadata["station_rows_needed_for_trust"] == 0
    assert signal.metadata["regime_rows_needed_for_trust"] == 0
