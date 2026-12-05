# ruff: noqa: S106

from datetime import datetime

from weather_polymarket_bot.domain.enums import ExecutionMode, SignalAction
from weather_polymarket_bot.domain.models import (
    ContinuousDistribution,
    FeatureSnapshot,
    MarketSignal,
    OutcomeSignal,
)
from weather_polymarket_bot.services.signal_simulation_service import (
    SignalSimulationService,
)


def _base_signal(*, station_code: str, lead_time_hours: float) -> MarketSignal:
    return MarketSignal(
        market_group_id=f"{station_code.lower()}-market",
        question="Highest temperature market",
        created_at=datetime(2026, 3, 31, 0, 0),
        mode=ExecutionMode.PAPER,
        distribution=ContinuousDistribution(mean=30.0, std=1.5),
        fair_probabilities={"33C+": 0.60},
        market_probabilities={"33C+": 0.40},
        feature_snapshot=FeatureSnapshot(
            market_group_id=f"{station_code.lower()}-market",
            station_code=station_code,
            target_date=datetime(2026, 7, 14).date(),
            init_time=datetime(2026, 7, 13, 0, 0),
            features={"forecast_max_temp_c": 32.0, "lead_time_hours": lead_time_hours},
            metadata={"city": "Test City"},
        ),
        outcomes=[
            OutcomeSignal(
                outcome_label="33C+",
                market_id="market-1",
                token_id="token-1",
                fair_probability=0.60,
                market_bid_probability=0.35,
                market_ask_probability=0.40,
                edge_buy=0.20,
                yes_token_id="yes-token-1",
                no_token_id="no-token-1",
                yes_market_bid_probability=0.35,
                yes_market_ask_probability=0.40,
                no_market_bid_probability=0.55,
                no_market_ask_probability=0.60,
                fair_no_probability=0.40,
                buy_yes_edge=0.20,
                buy_no_edge=-0.20,
                buy_yes_relative_edge=0.50,
                buy_no_relative_edge=-0.33,
                buy_yes_net_ev=0.14,
                buy_no_net_ev=-0.21,
                buy_yes_edge_attractive=True,
                buy_no_edge_attractive=False,
                buy_yes_executable=True,
                buy_no_executable=True,
                buy_yes_edge_policy_passed=True,
                buy_no_edge_policy_passed=False,
                edge_policy_name="hybrid",
                uncertainty_std_c=1.4,
                uncertainty_tier="low",
                uncertainty_fallback_level="station_lead_time",
                selected_direction="buy_yes",
                selected_token_id="yes-token-1",
                selected_market_bid_probability=0.35,
                selected_market_ask_probability=0.40,
                selected_edge=0.20,
                selected_relative_edge=0.50,
                selected_net_ev=0.14,
                selected_net_relative_edge=0.35,
                selected_uncertainty_hurdle=0.01,
                selected_relative_hurdle=0.08,
                selected_effective_ask_probability=0.403,
                selected_side_executable=True,
                attractive_direction="buy_yes",
                attractive_side_executable=True,
                action=SignalAction.BUY,
                kelly_fraction=0.02,
                size_usd=200.0,
                reasons=[],
            )
        ],
        metadata={},
    )


def test_simulation_service_allows_trusted_regime_trade() -> None:
    signal = _base_signal(station_code="CYYZ", lead_time_hours=30.0)
    signal.metadata.update(
        {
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
            "station_row_count": 24,
            "station_unique_dates": 12,
            "regime_row_count": 10,
            "regime_unique_dates": 8,
        }
    )

    decision = SignalSimulationService().evaluate_signal(signal)[0]

    assert decision["trade_allowed"] is True
    assert decision["trade_allowed_reason"] == "trusted_regime_approved"
    assert decision["simulated_position_size_usd"] == 200.0
    assert decision["simulation_bucket"] == "trusted_trade"


def test_simulation_service_blocks_hybrid_regime_in_monitor_mode() -> None:
    signal = _base_signal(station_code="KATL", lead_time_hours=30.0)
    signal.metadata.update(
        {
            "probability_mode": "calibrated_deterministic_guarded_hybrid",
            "selected_model_variant": "warm_uplift_gbr",
            "selection_reason": "warm_uplift_clear_regime_gain",
            "station_trust_status": "weak",
            "regime_trust_status": "weak",
            "hybrid_eligible": True,
            "fallback_to_baseline": False,
            "calibration_quality_flag": "thin_station_lead_history",
            "model_confidence_flag": "medium",
            "trust_limitation_class": "low_coverage_limited",
            "station_row_count": 8,
            "station_unique_dates": 4,
            "regime_row_count": 2,
            "regime_unique_dates": 2,
        }
    )

    decision = SignalSimulationService(
        hybrid_regimes=["KATL|24_48h"],
        hybrid_regime_mode="monitor_only",
    ).evaluate_signal(signal)[0]

    assert decision["trade_allowed"] is False
    assert decision["blocked_reason"] == "hybrid_monitor_only"
    assert decision["simulation_bucket"] == "hybrid_monitor_only"


def test_simulation_service_scales_hybrid_regime_in_small_size_mode() -> None:
    signal = _base_signal(station_code="KDAL", lead_time_hours=30.0)
    signal.metadata.update(
        {
            "probability_mode": "calibrated_deterministic_guarded_hybrid",
            "selected_model_variant": "warm_uplift_gbr",
            "selection_reason": "warm_uplift_clear_regime_gain",
            "station_trust_status": "weak",
            "regime_trust_status": "weak",
            "hybrid_eligible": True,
            "fallback_to_baseline": False,
            "calibration_quality_flag": "thin_station_lead_history",
            "model_confidence_flag": "medium",
            "trust_limitation_class": "low_coverage_limited",
            "station_row_count": 8,
            "station_unique_dates": 4,
            "regime_row_count": 2,
            "regime_unique_dates": 2,
        }
    )

    service = SignalSimulationService(
        hybrid_regimes=["KDAL|24_48h"],
        hybrid_regime_mode="small_size",
        hybrid_small_size_scale=0.10,
    )
    decision = service.evaluate_signal(signal)[0]
    execution_signal = service.build_execution_signal(signal, [decision])

    assert decision["trade_allowed"] is True
    assert decision["trade_allowed_reason"] == "hybrid_small_size_approved"
    assert decision["simulated_position_size_usd"] == 20.0
    assert execution_signal.outcomes[0].size_usd == 20.0
    assert execution_signal.outcomes[0].kelly_fraction == 0.002


def test_simulation_service_blocks_fallback_mode_when_calibration_required() -> None:
    signal = _base_signal(station_code="CYYZ", lead_time_hours=30.0)
    signal.metadata.update(
        {
            "probability_mode": "fallback_distribution",
            "selected_model_variant": "fallback_distribution",
            "selection_reason": "fallback_distribution",
            "station_trust_status": "trusted",
            "regime_trust_status": "trusted",
            "hybrid_eligible": False,
            "fallback_to_baseline": True,
            "calibration_quality_flag": "trusted",
            "model_confidence_flag": "high",
            "trust_limitation_class": "trusted",
            "station_row_count": 24,
            "station_unique_dates": 12,
            "regime_row_count": 10,
            "regime_unique_dates": 8,
        }
    )

    decision = SignalSimulationService().evaluate_signal(signal)[0]

    assert decision["trade_allowed"] is False
    assert decision["blocked_reason"] == "fallback_probability_mode"


def test_simulation_service_exposes_buy_no_direction() -> None:
    signal = _base_signal(station_code="CYYZ", lead_time_hours=30.0)
    signal.outcomes[0] = signal.outcomes[0].model_copy(
        update={
            "token_id": "no-token",
            "selected_token_id": "no-token",
            "selected_direction": "buy_no",
            "selected_market_ask_probability": 0.20,
            "selected_edge": 0.15,
            "selected_side_executable": True,
            "attractive_direction": "buy_no",
            "attractive_side_executable": True,
            "yes_market_ask_probability": 0.70,
            "no_market_ask_probability": 0.20,
            "buy_yes_edge": -0.10,
            "buy_no_edge": 0.15,
            "buy_yes_edge_attractive": False,
            "buy_no_edge_attractive": True,
            "fair_no_probability": 0.40,
        }
    )
    signal.metadata.update(
        {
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
            "station_row_count": 24,
            "station_unique_dates": 12,
            "regime_row_count": 10,
            "regime_unique_dates": 8,
        }
    )

    decision = SignalSimulationService().evaluate_signal(signal)[0]

    assert decision["trade_allowed"] is True
    assert decision["selected_direction"] == "buy_no"
    assert decision["no_attractive_yes_but_attractive_no"] is True


def test_simulation_service_blocks_eliminated_bucket() -> None:
    signal = _base_signal(station_code="CYYZ", lead_time_hours=30.0)
    signal.outcomes[0] = signal.outcomes[0].model_copy(
        update={
            "action": SignalAction.SKIP,
            "reasons": ["eliminated_by_observation"],
            "selected_direction": "none",
            "selected_side_executable": False,
            "attractive_direction": "none",
            "attractive_side_executable": False,
        }
    )
    signal.metadata.update(
        {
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
            "station_row_count": 24,
            "station_unique_dates": 12,
            "regime_row_count": 10,
            "regime_unique_dates": 8,
        }
    )

    decision = SignalSimulationService().evaluate_signal(signal)[0]

    assert decision["trade_allowed"] is False
    assert decision["blocked_reason"] == "eliminated_by_observation"


def test_simulation_service_blocks_general_probationary_in_monitor_mode() -> None:
    signal = _base_signal(station_code="ZBAA", lead_time_hours=30.0)
    signal.metadata.update(
        {
            "probability_mode": "calibrated_deterministic_guarded_hybrid",
            "selected_model_variant": "baseline_gbr",
            "selection_reason": "single_model_default",
            "station_trust_status": "weak",
            "regime_trust_status": "unknown",
            "hybrid_eligible": False,
            "fallback_to_baseline": False,
            "calibration_quality_flag": "thin_station_lead_history",
            "model_confidence_flag": "medium",
            "trust_limitation_class": "low_coverage_limited",
            "station_row_count": 8,
            "station_unique_dates": 4,
            "regime_row_count": 2,
            "regime_unique_dates": 2,
        }
    )

    decision = SignalSimulationService(probationary_mode="monitor_only").evaluate_signal(signal)[0]

    assert decision["trade_allowed"] is False
    assert decision["blocked_reason"] == "probationary_monitor_only"
    assert decision["probationary_eligible"] is True
    assert decision["eligibility_tier"] == "probationary"


def test_simulation_service_allows_general_probationary_small_size_trade() -> None:
    signal = _base_signal(station_code="ZBAA", lead_time_hours=30.0)
    signal.metadata.update(
        {
            "probability_mode": "calibrated_deterministic_guarded_hybrid",
            "selected_model_variant": "baseline_gbr",
            "selection_reason": "single_model_default",
            "station_trust_status": "weak",
            "regime_trust_status": "unknown",
            "hybrid_eligible": False,
            "fallback_to_baseline": False,
            "calibration_quality_flag": "thin_station_lead_history",
            "model_confidence_flag": "medium",
            "trust_limitation_class": "low_coverage_limited",
            "station_row_count": 8,
            "station_unique_dates": 4,
            "regime_row_count": 2,
            "regime_unique_dates": 2,
        }
    )

    service = SignalSimulationService(
        probationary_mode="small_size",
        probationary_small_size_scale=0.05,
    )
    decision = service.evaluate_signal(signal)[0]

    assert decision["trade_allowed"] is True
    assert decision["trade_allowed_reason"] == "probationary_small_size_approved"
    assert decision["probationary_eligible"] is True
    assert decision["probationary_subtype"] == "general"
    assert decision["simulated_position_size_usd"] == 10.0


def test_simulation_service_allows_covered_low_confidence_small_size_trade() -> None:
    signal = _base_signal(station_code="LTAC", lead_time_hours=18.0)
    signal.metadata.update(
        {
            "probability_mode": "calibrated_deterministic_guarded_hybrid",
            "selected_model_variant": "baseline_gbr",
            "selection_reason": "single_model_default",
            "station_trust_status": "weak",
            "regime_trust_status": "weak",
            "hybrid_eligible": False,
            "fallback_to_baseline": False,
            "calibration_quality_flag": "thin_station_lead_history",
            "model_confidence_flag": "low",
            "trust_limitation_class": "mixed",
            "station_row_count": 71,
            "station_unique_dates": 5,
            "regime_row_count": 12,
            "regime_unique_dates": 5,
        }
    )

    service = SignalSimulationService(
        probationary_mode="monitor_only",
        covered_low_confidence_regimes=["LTAC|12_24h"],
        covered_low_confidence_mode="small_size",
        covered_low_confidence_small_size_scale=0.01,
        covered_low_confidence_min_station_rows=24,
        covered_low_confidence_min_station_unique_dates=4,
        covered_low_confidence_min_regime_rows=8,
        covered_low_confidence_min_regime_unique_dates=3,
    )
    decision = service.evaluate_signal(signal)[0]

    assert decision["trade_allowed"] is True
    assert decision["trade_allowed_reason"] == "covered_low_confidence_small_size_approved"
    assert decision["eligibility_tier"] == "covered_low_confidence_probationary"
    assert decision["covered_low_confidence_eligible"] is True
    assert decision["simulated_position_size_usd"] == 2.0


def test_simulation_service_keeps_unseen_allowlisted_regime_monitor_only() -> None:
    signal = _base_signal(station_code="LTAC", lead_time_hours=18.0)
    signal.metadata.update(
        {
            "probability_mode": "calibrated_deterministic_guarded_hybrid",
            "selected_model_variant": "baseline_gbr",
            "selection_reason": "single_model_default",
            "station_trust_status": "unknown",
            "regime_trust_status": "unknown",
            "hybrid_eligible": False,
            "fallback_to_baseline": False,
            "calibration_quality_flag": "unseen_station",
            "model_confidence_flag": "low",
            "trust_limitation_class": "low_coverage_limited",
            "station_row_count": 0,
            "station_unique_dates": 0,
            "regime_row_count": 0,
            "regime_unique_dates": 0,
        }
    )

    service = SignalSimulationService(
        probationary_mode="monitor_only",
        covered_low_confidence_regimes=["LTAC|12_24h"],
        covered_low_confidence_mode="small_size",
    )
    decision = service.evaluate_signal(signal)[0]

    assert decision["trade_allowed"] is False
    assert decision["eligibility_tier"] == "unseen_monitor_only"
    assert decision["blocked_reason"] == "covered_low_confidence_zero_history"
    assert decision["covered_low_confidence_eligible"] is False
