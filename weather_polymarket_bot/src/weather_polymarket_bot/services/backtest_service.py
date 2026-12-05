"""Service wrapper around the event-driven backtester."""

from __future__ import annotations

from weather_polymarket_bot.backtesting.simulator import (
    BacktestScenario,
    BacktestSimulator,
)
from weather_polymarket_bot.domain.models import BacktestResult
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)
from weather_polymarket_bot.models.calibration.guarded_hybrid_selector import (
    GuardedHybridSelector,
)
from weather_polymarket_bot.models.risk.limits import RiskLimits
from weather_polymarket_bot.services.signal_simulation_service import (
    SignalSimulationService,
)


class BacktestService:
    """High-level backtest orchestration."""

    def __init__(self, simulator: BacktestSimulator) -> None:
        self.simulator = simulator

    def run(
        self,
        *,
        scenarios: list[BacktestScenario],
        probability_model: BucketProbabilityModel | GuardedHybridSelector | None,
        risk_limits: RiskLimits,
        consensus_shrink: float,
        fee_bps: float,
        slippage_bps: float,
        simulation_service: SignalSimulationService | None = None,
    ) -> BacktestResult:
        return self.simulator.run(
            scenarios=scenarios,
            probability_model=probability_model,
            risk_limits=risk_limits,
            consensus_shrink=consensus_shrink,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            simulation_service=simulation_service,
        )
