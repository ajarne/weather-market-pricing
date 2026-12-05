"""Focused RJTT timing/stability evaluation after trusted-lane promotion."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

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
from weather_polymarket_bot.pipelines import (
    discover_markets,
    parse_rules,
    price_markets,
    research_monitor,
)
from weather_polymarket_bot.services.backtest_service import BacktestService
from weather_polymarket_bot.services.pricing_service import PricingService
from weather_polymarket_bot.services.regime_context_loader import (
    load_historical_focus_context,
    load_regime_context,
)
from weather_polymarket_bot.services.regime_focus_analysis_service import (
    RegimeFocusAnalysisService,
)
from weather_polymarket_bot.services.signal_simulation_service import (
    SignalSimulationService,
)
from weather_polymarket_bot.utils.temperature import observation_temperature_c


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    report_path: str,
    decisions_csv_path: str,
    timing_csv_path: str,
    timing_history_path: str,
    opportunity_history_path: str,
    monitor_report_path: str,
    monitor_latest_outcomes_path: str,
    monitor_history_path: str,
    monitor_history_summary_path: str,
    focus_regime: str,
    monitor_regimes: list[str] | None = None,
    regime_report_path: str = "artifacts/ltac_rjtt_regime_report.json",
    historical_focus_report_path: str = "artifacts/ltac_rjtt_focus_report.json",
    refresh_markets: bool = True,
) -> dict[str, Any]:
    init_db(settings)
    if refresh_markets:
        discover_markets.run(settings, runtime_config)
        parse_rules.run(settings, runtime_config)
    signals = price_markets.run(settings, runtime_config)
    run_timestamp = datetime.now(UTC)
    active_monitor_regimes = list(monitor_regimes or [])
    simulation_service = _build_simulation_service(runtime_config)
    decisions: list[dict[str, Any]] = []
    for signal in signals:
        decisions.extend(simulation_service.evaluate_signal(signal))
    live_summary = simulation_service.summarize_decisions(decisions)
    backtest_summary = _run_backtest(settings, runtime_config).model_dump(mode="json")
    monitor_report = research_monitor.run(
        settings,
        runtime_config,
        report_path=monitor_report_path,
        latest_outcomes_path=monitor_latest_outcomes_path,
        history_path=monitor_history_path,
        history_summary_path=monitor_history_summary_path,
        refresh_markets=False,
    )
    with session_scope(settings) as session:
        market_repo = MarketRepository(session)
        market_lookup = {
            market.market_group_id: market
            for market in market_repo.list_markets_with_rules(active_only=False)
        }
    service = RegimeFocusAnalysisService()
    report, decisions_frame, timing_frame, opportunity_frame = service.build_report(
        run_timestamp=run_timestamp,
        focus_regime=focus_regime,
        monitor_regimes=active_monitor_regimes,
        signals=signals,
        decisions=decisions,
        live_summary=live_summary,
        backtest_summary=backtest_summary,
        monitor_report=monitor_report,
        market_lookup=market_lookup,
        regime_context=load_regime_context(regime_report_path, focus_regime),
        historical_focus_context=load_historical_focus_context(
            historical_focus_report_path,
            [focus_regime, *active_monitor_regimes],
        ),
        timing_history_path=timing_history_path,
        opportunity_history_path=opportunity_history_path,
    )
    service.write_artifacts(
        report=report,
        decisions_frame=decisions_frame,
        timing_frame=timing_frame,
        opportunity_frame=opportunity_frame,
        report_path=report_path,
        decisions_csv_path=decisions_csv_path,
        timing_csv_path=timing_csv_path,
        timing_history_path=timing_history_path,
        opportunity_history_path=opportunity_history_path,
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


def _build_simulation_service(runtime_config: RuntimeConfig) -> SignalSimulationService:
    return SignalSimulationService(
        hybrid_regimes=runtime_config.simulation.hybrid_regimes,
        hybrid_regime_mode=runtime_config.simulation.hybrid_regime_mode,
        hybrid_small_size_scale=runtime_config.simulation.hybrid_small_size_scale,
        probationary_mode=runtime_config.simulation.probationary_mode,
        probationary_small_size_scale=runtime_config.simulation.probationary_small_size_scale,
        probationary_min_station_rows=runtime_config.simulation.probationary_min_station_rows,
        probationary_min_station_unique_dates=(
            runtime_config.simulation.probationary_min_station_unique_dates
        ),
        probationary_min_regime_rows=runtime_config.simulation.probationary_min_regime_rows,
        probationary_min_regime_unique_dates=(
            runtime_config.simulation.probationary_min_regime_unique_dates
        ),
        covered_low_confidence_regimes=runtime_config.simulation.covered_low_confidence_regimes,
        covered_low_confidence_mode=runtime_config.simulation.covered_low_confidence_mode,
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


def _run_backtest(settings: AppSettings, runtime_config: RuntimeConfig):
    scenarios = _load_backtest_scenarios(settings)
    probability_model, _ = price_markets._load_model(settings)
    return BacktestService(
        BacktestSimulator(PricingService(clob_client=ClobClient(settings)))
    ).run(
        scenarios=scenarios,
        probability_model=probability_model,
        risk_limits=_build_risk_limits(runtime_config),
        consensus_shrink=runtime_config.risk.consensus_shrink,
        fee_bps=runtime_config.risk.fees_bps,
        slippage_bps=runtime_config.risk.slippage_bps,
        simulation_service=_build_simulation_service(runtime_config),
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
