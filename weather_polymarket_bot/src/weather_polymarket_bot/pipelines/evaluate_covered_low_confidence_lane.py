"""Evaluate a narrow covered-low-confidence probationary simulation lane."""

from __future__ import annotations

from datetime import UTC, datetime

from weather_polymarket_bot.backtesting.simulator import BacktestScenario, BacktestSimulator
from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    MarketRepository,
    ObservationRepository,
    SignalRepository,
)
from weather_polymarket_bot.domain.models import OrderBookSnapshot, OrderLevel, OutcomeOrderBook
from weather_polymarket_bot.integrations.polymarket.clob_client import ClobClient
from weather_polymarket_bot.models.risk.limits import RiskLimits
from weather_polymarket_bot.pipelines import discover_markets, parse_rules, price_markets
from weather_polymarket_bot.services.backtest_service import BacktestService
from weather_polymarket_bot.services.covered_low_confidence_analysis_service import (
    CoveredLowConfidenceAnalysisService,
)
from weather_polymarket_bot.services.pricing_service import PricingService
from weather_polymarket_bot.services.signal_simulation_service import (
    SignalSimulationService,
)
from weather_polymarket_bot.utils.temperature import observation_temperature_c


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    report_path: str,
    comparison_csv_path: str,
    focused_candidates_csv_path: str,
    timing_csv_path: str,
    timing_history_path: str,
    refresh_markets: bool = True,
    focus_regimes: list[str] | None = None,
) -> dict[str, object]:
    init_db(settings)
    if refresh_markets:
        discover_markets.run(settings, runtime_config)
        parse_rules.run(settings, runtime_config)
    signals = price_markets.run(settings, runtime_config)
    run_timestamp = datetime.now(UTC)
    active_focus_regimes = list(
        focus_regimes or runtime_config.simulation.covered_low_confidence_regimes
    )

    with session_scope(settings) as session:
        market_repo = MarketRepository(session)
        market_lookup = {
            market.market_group_id: market
            for market in market_repo.list_markets_with_rules(active_only=False)
        }

    trusted_service = _build_simulation_service(
        runtime_config,
        hybrid_regime_mode="monitor_only",
        probationary_mode="monitor_only",
        covered_low_confidence_mode="monitor_only",
    )
    current_tiered_service = _build_simulation_service(
        runtime_config,
        hybrid_regime_mode=runtime_config.simulation.hybrid_regime_mode,
        probationary_mode=runtime_config.simulation.probationary_mode,
        covered_low_confidence_mode="monitor_only",
    )
    narrow_lane_service = _build_simulation_service(
        runtime_config,
        hybrid_regime_mode="monitor_only",
        probationary_mode="monitor_only",
        covered_low_confidence_mode="small_size",
    )

    trusted_decisions: list[dict[str, object]] = []
    current_tiered_decisions: list[dict[str, object]] = []
    narrow_lane_decisions: list[dict[str, object]] = []
    for signal in signals:
        trusted_decisions.extend(trusted_service.evaluate_signal(signal))
        current_tiered_decisions.extend(current_tiered_service.evaluate_signal(signal))
        narrow_lane_decisions.extend(narrow_lane_service.evaluate_signal(signal))

    trusted_live_summary = trusted_service.summarize_decisions(trusted_decisions)
    current_tiered_live_summary = current_tiered_service.summarize_decisions(
        current_tiered_decisions
    )
    narrow_lane_live_summary = narrow_lane_service.summarize_decisions(
        narrow_lane_decisions
    )

    scenarios = _load_backtest_scenarios(settings)
    probability_model, _ = price_markets._load_model(settings)
    backtest_service = BacktestService(
        BacktestSimulator(PricingService(clob_client=ClobClient(settings)))
    )
    trusted_backtest = backtest_service.run(
        scenarios=scenarios,
        probability_model=probability_model,
        risk_limits=_build_risk_limits(runtime_config),
        consensus_shrink=runtime_config.risk.consensus_shrink,
        fee_bps=runtime_config.risk.fees_bps,
        slippage_bps=runtime_config.risk.slippage_bps,
        simulation_service=trusted_service,
    ).model_dump(mode="json")
    current_tiered_backtest = backtest_service.run(
        scenarios=scenarios,
        probability_model=probability_model,
        risk_limits=_build_risk_limits(runtime_config),
        consensus_shrink=runtime_config.risk.consensus_shrink,
        fee_bps=runtime_config.risk.fees_bps,
        slippage_bps=runtime_config.risk.slippage_bps,
        simulation_service=current_tiered_service,
    ).model_dump(mode="json")
    narrow_lane_backtest = backtest_service.run(
        scenarios=scenarios,
        probability_model=probability_model,
        risk_limits=_build_risk_limits(runtime_config),
        consensus_shrink=runtime_config.risk.consensus_shrink,
        fee_bps=runtime_config.risk.fees_bps,
        slippage_bps=runtime_config.risk.slippage_bps,
        simulation_service=narrow_lane_service,
    ).model_dump(mode="json")

    analysis_service = CoveredLowConfidenceAnalysisService()
    report, comparison_frame, focused_candidates, timing_frame = (
        analysis_service.build_report(
            run_timestamp=run_timestamp,
            signals=signals,
            market_lookup=market_lookup,
            trusted_decisions=trusted_decisions,
            current_tiered_decisions=current_tiered_decisions,
            narrow_lane_decisions=narrow_lane_decisions,
            trusted_live_summary=trusted_live_summary,
            current_tiered_live_summary=current_tiered_live_summary,
            narrow_lane_live_summary=narrow_lane_live_summary,
            trusted_backtest_summary=trusted_backtest,
            current_tiered_backtest_summary=current_tiered_backtest,
            narrow_lane_backtest_summary=narrow_lane_backtest,
            focus_regimes=active_focus_regimes,
            timing_history_path=timing_history_path,
        )
    )
    report["policy_settings"] = {
        "trusted_only": {
            "hybrid_regime_mode": "monitor_only",
            "probationary_mode": "monitor_only",
            "covered_low_confidence_mode": "monitor_only",
        },
        "current_tiered": {
            "hybrid_regime_mode": runtime_config.simulation.hybrid_regime_mode,
            "probationary_mode": runtime_config.simulation.probationary_mode,
            "covered_low_confidence_mode": "monitor_only",
        },
        "narrow_covered_low_confidence": {
            "hybrid_regime_mode": "monitor_only",
            "probationary_mode": "monitor_only",
            "covered_low_confidence_mode": "small_size",
            "covered_low_confidence_small_size_scale": (
                runtime_config.simulation.covered_low_confidence_small_size_scale
            ),
            "covered_low_confidence_regimes": active_focus_regimes,
        },
    }
    analysis_service.write_artifacts(
        report=report,
        comparison_frame=comparison_frame,
        focused_candidates=focused_candidates,
        timing_frame=timing_frame,
        report_path=report_path,
        comparison_csv_path=comparison_csv_path,
        focused_candidates_csv_path=focused_candidates_csv_path,
        timing_csv_path=timing_csv_path,
        timing_history_path=timing_history_path,
    )
    return report


def _build_risk_limits(runtime_config: RuntimeConfig) -> RiskLimits:
    return RiskLimits(
        bankroll_usd=runtime_config.risk.bankroll_usd,
        kelly_fraction=runtime_config.risk.kelly_fraction,
        max_kelly_fraction=runtime_config.risk.max_kelly_fraction,
        max_position_fraction=runtime_config.risk.max_position_fraction,
        max_city_day_fraction=runtime_config.risk.max_city_day_fraction,
        max_total_exposure_fraction=runtime_config.risk.max_total_exposure_fraction,
        edge_policy=runtime_config.risk.edge_policy,
        min_edge_threshold=runtime_config.risk.min_edge_threshold,
        min_net_ev_threshold=runtime_config.risk.min_net_ev_threshold,
        standard_absolute_edge_floor=runtime_config.risk.standard_absolute_edge_floor,
        cheap_tail_absolute_edge_floor=runtime_config.risk.cheap_tail_absolute_edge_floor,
        min_relative_edge_threshold=runtime_config.risk.min_relative_edge_threshold,
        cheap_tail_min_relative_edge_threshold=(
            runtime_config.risk.cheap_tail_min_relative_edge_threshold
        ),
        cheap_tail_price_cutoff=runtime_config.risk.cheap_tail_price_cutoff,
        low_uncertainty_std_c=runtime_config.risk.low_uncertainty_std_c,
        medium_uncertainty_std_c=runtime_config.risk.medium_uncertainty_std_c,
        medium_uncertainty_multiplier=runtime_config.risk.medium_uncertainty_multiplier,
        high_uncertainty_multiplier=runtime_config.risk.high_uncertainty_multiplier,
        coarse_uncertainty_multiplier=runtime_config.risk.coarse_uncertainty_multiplier,
        min_orderbook_depth=runtime_config.risk.min_orderbook_depth,
        max_spread=runtime_config.risk.max_spread,
        max_model_std_c=runtime_config.risk.max_model_std_c,
        min_minutes_to_resolution=runtime_config.risk.min_minutes_to_resolution,
    )


def _build_simulation_service(
    runtime_config: RuntimeConfig,
    *,
    hybrid_regime_mode: str,
    probationary_mode: str,
    covered_low_confidence_mode: str,
) -> SignalSimulationService:
    return SignalSimulationService(
        hybrid_regimes=runtime_config.simulation.hybrid_regimes,
        hybrid_regime_mode=hybrid_regime_mode,
        hybrid_small_size_scale=runtime_config.simulation.hybrid_small_size_scale,
        probationary_mode=probationary_mode,
        probationary_small_size_scale=runtime_config.simulation.probationary_small_size_scale,
        probationary_min_station_rows=runtime_config.simulation.probationary_min_station_rows,
        probationary_min_station_unique_dates=(
            runtime_config.simulation.probationary_min_station_unique_dates
        ),
        probationary_min_regime_rows=runtime_config.simulation.probationary_min_regime_rows,
        probationary_min_regime_unique_dates=(
            runtime_config.simulation.probationary_min_regime_unique_dates
        ),
        covered_low_confidence_regimes=(
            runtime_config.simulation.covered_low_confidence_regimes
        ),
        covered_low_confidence_mode=covered_low_confidence_mode,
        covered_low_confidence_small_size_scale=(
            runtime_config.simulation.covered_low_confidence_small_size_scale
        ),
        covered_low_confidence_min_station_rows=(
            runtime_config.simulation.covered_low_confidence_min_station_rows
        ),
        covered_low_confidence_min_station_unique_dates=(
            runtime_config.simulation.covered_low_confidence_min_station_unique_dates
        ),
        covered_low_confidence_min_regime_rows=(
            runtime_config.simulation.covered_low_confidence_min_regime_rows
        ),
        covered_low_confidence_min_regime_unique_dates=(
            runtime_config.simulation.covered_low_confidence_min_regime_unique_dates
        ),
        require_calibrated_mode=runtime_config.simulation.require_calibrated_mode,
        allow_fallback_mode=runtime_config.simulation.allow_fallback_mode,
        require_trusted_station=runtime_config.simulation.require_trusted_station,
        require_trusted_regime=runtime_config.simulation.require_trusted_regime,
    )


def _load_backtest_scenarios(settings: AppSettings) -> list[BacktestScenario]:
    scenarios: list[BacktestScenario] = []
    with session_scope(settings) as session:
        market_repo = MarketRepository(session)
        forecast_repo = ForecastRepository(session)
        observation_repo = ObservationRepository(session)
        signal_repo = SignalRepository(session)
        for market in market_repo.list_markets_with_rules():
            if (
                market.parsed_rules is None
                or market.parsed_rules.station is None
                or market.target_date is None
            ):
                continue
            feature_snapshot = forecast_repo.latest_feature_snapshot(market.market_group_id)
            signal = signal_repo.latest_signal(market.market_group_id)
            observation = next(
                (
                    item
                    for item in observation_repo.list_observations(
                        market.parsed_rules.station.station_code
                    )
                    if item.observed_date == market.target_date
                ),
                None,
            )
            if feature_snapshot is None or signal is None or observation is None:
                continue
            books = {}
            for outcome in signal.outcomes:
                ask = outcome.market_ask_probability
                bid = outcome.market_bid_probability
                if ask is None and bid is None:
                    continue
                books[outcome.outcome_label] = OutcomeOrderBook(
                    market_id=outcome.market_id,
                    token_id=outcome.token_id,
                    outcome_label=outcome.outcome_label,
                    asks=[] if ask is None else [OrderLevel(price=ask, size=1_000.0)],
                    bids=[] if bid is None else [OrderLevel(price=bid, size=1_000.0)],
                    timestamp=signal.created_at,
                )
            scenarios.append(
                BacktestScenario(
                    market=market,
                    feature_snapshot=feature_snapshot,
                    orderbook_snapshot=OrderBookSnapshot(
                        market_group_id=market.market_group_id,
                        timestamp=signal.created_at,
                        books=books,
                    ),
                    realized_temperature_c=observation_temperature_c(observation),
                )
            )
    return scenarios
