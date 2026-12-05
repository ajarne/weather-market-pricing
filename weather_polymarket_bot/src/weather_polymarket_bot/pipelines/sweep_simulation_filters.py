"""Trusted-regime-only simulation filter sensitivity sweep."""

from __future__ import annotations

from weather_polymarket_bot.backtesting.simulator import BacktestSimulator
from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.models.risk.limits import RiskLimits
from weather_polymarket_bot.pipelines.price_markets import _load_model
from weather_polymarket_bot.services.backtest_service import BacktestService
from weather_polymarket_bot.services.signal_simulation_service import (
    SignalSimulationService,
)
from weather_polymarket_bot.services.simulation_filter_sweep_service import (
    SimulationFilterSweepService,
)


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    scenarios,
    pricing_service,
    report_path: str,
    summary_csv_path: str,
    decisions_csv_path: str,
):
    probability_model, _ = _load_model(settings)
    risk_limits = RiskLimits(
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
    simulation_service = SignalSimulationService(
        hybrid_regimes=runtime_config.simulation.hybrid_regimes,
        hybrid_regime_mode="monitor_only",
        hybrid_small_size_scale=runtime_config.simulation.hybrid_small_size_scale,
        require_calibrated_mode=runtime_config.simulation.require_calibrated_mode,
        allow_fallback_mode=runtime_config.simulation.allow_fallback_mode,
        require_trusted_station=runtime_config.simulation.require_trusted_station,
        require_trusted_regime=runtime_config.simulation.require_trusted_regime,
    )
    sweep_service = SimulationFilterSweepService(
        BacktestService(BacktestSimulator(pricing_service))
    )
    report, decisions_frame = sweep_service.run(
        scenarios=scenarios,
        probability_model=probability_model,
        base_risk_limits=risk_limits,
        consensus_shrink=runtime_config.risk.consensus_shrink,
        fee_bps=runtime_config.risk.fees_bps,
        slippage_bps=runtime_config.risk.slippage_bps,
        trusted_simulation_service=simulation_service,
    )
    sweep_service.write_artifacts(
        report=report,
        decisions_frame=decisions_frame,
        report_path=report_path,
        summary_csv_path=summary_csv_path,
        decisions_csv_path=decisions_csv_path,
    )
    return report
