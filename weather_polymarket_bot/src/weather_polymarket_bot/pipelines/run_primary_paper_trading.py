"""Run the repeated two-lane paper-trading workflow for RJTT and EDDM."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    MarketRepository,
    ObservationRepository,
    SignalRepository,
)
from weather_polymarket_bot.pipelines import price_markets, run_primary_lanes_daily
from weather_polymarket_bot.services.primary_lane_paper_trading_service import (
    PrimaryLanePaperTradingService,
)
from weather_polymarket_bot.services.signal_simulation_service import (
    SignalSimulationService,
)


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    output_dir: str = "artifacts/primary_paper_trading",
    primary_focus_regime: str = "RJTT|24_48h",
    secondary_focus_regime: str = "EDDM|12_24h",
    monitor_regimes: list[str] | None = None,
    refresh_markets: bool = True,
    signal_history_limit: int = 5000,
    iterations: int = 1,
    sleep_seconds: float = 0.0,
) -> dict[str, Any]:
    init_db(settings)
    monitor_regime_list = list(monitor_regimes or ["LTAC|12_24h"])
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    lane_summary = run_primary_lanes_daily.run(
        settings,
        runtime_config,
        primary_focus_regime=primary_focus_regime,
        candidate_focus_regime=secondary_focus_regime,
        monitor_regimes=monitor_regime_list,
        refresh_markets=refresh_markets,
        signal_history_limit=signal_history_limit,
    )

    for iteration in range(1, iterations):
        price_markets.run(settings, runtime_config)
        if iteration < iterations - 1 and sleep_seconds > 0:
            time.sleep(sleep_seconds)

    with session_scope(settings) as session:
        signal_repo = SignalRepository(session)
        market_repo = MarketRepository(session)
        observation_repo = ObservationRepository(session)
        signals = signal_repo.list_signals(limit=signal_history_limit)
        market_lookup = {
            market.market_group_id: market
            for market in market_repo.list_markets_with_rules(active_only=False)
        }
        observation_lookup = {
            (observation.station_code, observation.observed_date): observation
            for observation in observation_repo.list_observations()
        }

    workflow_service = PrimaryLanePaperTradingService(
        target_regimes=[primary_focus_regime, secondary_focus_regime],
        monitor_regimes=monitor_regime_list,
    )
    workflow = workflow_service.build_workflow(
        signals=signals,
        market_lookup=market_lookup,
        observation_lookup=observation_lookup,
        simulation_service=_build_simulation_service(runtime_config),
        lane_summary=lane_summary,
    )
    artifact_paths = workflow_service.write_artifacts(
        output_dir=output_dir,
        workflow=workflow,
    )

    summary = {
        "status": "ok",
        "target_regimes": [primary_focus_regime, secondary_focus_regime],
        "monitor_regimes": monitor_regime_list,
        "iterations": iterations,
        "artifact_paths": artifact_paths,
        "lane_status_refresh": lane_summary,
        "workflow_summary": workflow["workflow_summary"],
    }
    summary_path = output_path / "daily_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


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
        covered_low_confidence_regimes=(
            runtime_config.simulation.covered_low_confidence_regimes
        ),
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
