"""Pipeline entry point for paper and dry-run execution."""

from __future__ import annotations

import time

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import TradeRepository
from weather_polymarket_bot.domain.models import TradeAudit
from weather_polymarket_bot.integrations.polymarket.clob_client import ClobClient
from weather_polymarket_bot.pipelines.price_markets import run as price_markets_run
from weather_polymarket_bot.services.execution_service import ExecutionService
from weather_polymarket_bot.services.signal_simulation_service import (
    SignalSimulationService,
)


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    iterations: int = 1,
    sleep_seconds: float = 0.0,
    report_path: str | None = None,
    decisions_path: str | None = None,
) -> list[TradeAudit]:
    init_db(settings)
    audits: list[TradeAudit] = []
    decisions: list[dict[str, object]] = []
    simulation_service = SignalSimulationService(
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
    for iteration in range(iterations):
        signals = price_markets_run(settings, runtime_config)
        with session_scope(settings) as session:
            service = ExecutionService(
                settings=settings,
                trade_repository=TradeRepository(session),
                clob_client=ClobClient(settings),
            )
            for signal in signals:
                signal_decisions = simulation_service.evaluate_signal(signal)
                decisions.extend(signal_decisions)
                execution_signal = simulation_service.build_execution_signal(
                    signal,
                    signal_decisions,
                )
                audits.extend(service.execute_signal(execution_signal))
        if iteration < iterations - 1 and sleep_seconds > 0:
            time.sleep(sleep_seconds)
    simulation_report = simulation_service.summarize_decisions(decisions)
    simulation_report.update(
        {
            "iterations": iterations,
            "trades_executed": len(audits),
            "simulation_mode": {
                "hybrid_regime_mode": runtime_config.simulation.hybrid_regime_mode,
                "probationary_mode": runtime_config.simulation.probationary_mode,
                "covered_low_confidence_mode": (
                    runtime_config.simulation.covered_low_confidence_mode
                ),
            },
        }
    )
    simulation_service.write_artifacts(
        decisions=decisions,
        report=simulation_report,
        report_path=report_path,
        decisions_path=decisions_path,
    )
    return audits
