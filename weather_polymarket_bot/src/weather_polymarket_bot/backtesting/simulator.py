"""Event-driven backtester for bucketed weather markets."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel

from weather_polymarket_bot.domain.enums import ExecutionMode, SignalAction
from weather_polymarket_bot.domain.models import (
    BacktestResult,
    FeatureSnapshot,
    OrderBookSnapshot,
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
from weather_polymarket_bot.services.signal_simulation_service import (
    SignalSimulationService,
)

from .metrics import max_drawdown, sharpe_like


class BacktestScenario(BaseModel):
    """One replayable market snapshot with realized settlement temperature."""

    market: WeatherMarket
    feature_snapshot: FeatureSnapshot
    orderbook_snapshot: OrderBookSnapshot
    realized_temperature_c: float
    timestamp: datetime | None = None


class BacktestSimulator:
    """Replay price snapshots and settle trades against realized temperatures."""

    def __init__(self, pricing_service: PricingService) -> None:
        self.pricing_service = pricing_service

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
        bankroll = risk_limits.bankroll_usd
        pnl_series: list[float] = []
        turnover = 0.0
        probability_rows: list[dict[str, float]] = []
        realized_labels: list[str] = []
        decision_rows: list[dict[str, object]] = []
        for scenario in scenarios:
            signal = self.pricing_service.price_with_snapshot(
                market=scenario.market,
                feature_snapshot=scenario.feature_snapshot,
                orderbook_snapshot=scenario.orderbook_snapshot,
                probability_model=probability_model,
                risk_limits=risk_limits,
                consensus_shrink=consensus_shrink,
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                execution_mode=ExecutionMode.PAPER,
            )
            if scenario.market.parsed_rules is None:
                continue
            realized_label = self._resolve_realized_label(
                scenario.market.parsed_rules.buckets,
                scenario.realized_temperature_c,
                scenario.market.parsed_rules.rounding,
            )
            probability_rows.append(signal.fair_probabilities)
            realized_labels.append(realized_label)
            decisions = (
                simulation_service.evaluate_signal(signal)
                if simulation_service is not None
                else self._default_decisions(signal)
            )
            for decision in decisions:
                decision["realized_label"] = realized_label
                allowed = bool(decision["trade_allowed"])
                price = decision.get("market_price_used")
                if not allowed or price in (None, 0):
                    decision["won_trade"] = False
                    decision["pnl"] = 0.0
                    decision_rows.append(decision)
                    continue
                size_usd = float(decision["simulated_position_size_usd"])
                turnover += size_usd
                shares = size_usd / float(price)
                if decision.get("selected_direction") == "buy_no":
                    payout = shares if decision["outcome_label"] != realized_label else 0.0
                else:
                    payout = shares if decision["outcome_label"] == realized_label else 0.0
                pnl = payout - size_usd
                bankroll += pnl
                pnl_series.append(pnl)
                decision["won_trade"] = bool(payout > 0)
                decision["pnl"] = pnl
                decision_rows.append(decision)
        metrics = (
            probability_model.evaluate_bucket_predictions(probability_rows, realized_labels)
            if probability_model is not None and probability_rows
            else {"brier_score": None, "log_loss": None}
        )
        total_pnl = bankroll - risk_limits.bankroll_usd
        total_return = (
            0.0
            if risk_limits.bankroll_usd == 0
            else total_pnl / risk_limits.bankroll_usd
        )
        simulation_summary = (
            simulation_service.summarize_decisions(decision_rows)
            if simulation_service is not None
            else {}
        )
        return BacktestResult(
            total_pnl=total_pnl,
            total_return=total_return,
            max_drawdown=max_drawdown(pnl_series, risk_limits.bankroll_usd),
            sharpe_like=sharpe_like(pnl_series),
            turnover=turnover,
            brier_score=metrics.get("brier_score"),
            log_loss=metrics.get("log_loss"),
            metadata={
                "trades": len(pnl_series),
                "ending_bankroll": bankroll,
                "simulation_summary": simulation_summary,
                "simulation_decisions": decision_rows,
            },
        )

    @staticmethod
    def _default_decisions(signal) -> list[dict[str, object]]:
        decisions: list[dict[str, object]] = []
        lead_time_bucket = BucketProbabilityModel.lead_time_bucket_label(
            signal.feature_snapshot.features.get("lead_time_hours", 0.0)
        )
        regime_key = f"{signal.feature_snapshot.station_code}|{lead_time_bucket}"
        for outcome in signal.outcomes:
            market_price_used = (
                outcome.selected_market_ask_probability
                if outcome.selected_market_ask_probability is not None
                else outcome.market_ask_probability
            )
            selected_edge = (
                outcome.selected_edge if outcome.selected_edge is not None else outcome.edge_buy
            )
            allowed = (
                outcome.action == SignalAction.BUY
                and market_price_used not in (None, 0)
                and outcome.size_usd > 0
            )
            decisions.append(
                {
                    "market_group_id": signal.market_group_id,
                    "question": signal.question,
                    "station_code": signal.feature_snapshot.station_code,
                    "city": signal.feature_snapshot.metadata.get("city"),
                    "target_date": signal.feature_snapshot.target_date.isoformat(),
                    "lead_time_bucket": lead_time_bucket,
                    "regime_key": regime_key,
                    "regime_bucket": "ungated",
                    "simulation_bucket": "ungated_trade" if allowed else "ungated_blocked",
                    "probability_mode": signal.metadata.get(
                        "probability_mode",
                        "fallback_distribution",
                    ),
                    "selected_model_variant": signal.metadata.get(
                        "selected_model_variant",
                        "fallback_distribution",
                    ),
                    "selection_reason": signal.metadata.get("selection_reason", "ungated"),
                    "hybrid_eligible": signal.metadata.get("hybrid_eligible", False),
                    "fallback_to_baseline": signal.metadata.get(
                        "fallback_to_baseline",
                        False,
                    ),
                    "station_trust_status": signal.metadata.get(
                        "station_trust_status",
                        "unknown",
                    ),
                    "regime_trust_status": signal.metadata.get(
                        "regime_trust_status",
                        "unknown",
                    ),
                    "trust_failure_reason": signal.metadata.get("trust_failure_reason"),
                    "outcome_label": outcome.outcome_label,
                    "fair_probability": outcome.fair_probability,
                    "fair_no_probability": outcome.fair_no_probability,
                    "market_price_used": market_price_used,
                    "market_bid_probability": outcome.market_bid_probability,
                    "market_ask_probability": outcome.market_ask_probability,
                    "yes_market_bid_probability": outcome.yes_market_bid_probability,
                    "yes_market_ask_probability": outcome.yes_market_ask_probability,
                    "no_market_bid_probability": outcome.no_market_bid_probability,
                    "no_market_ask_probability": outcome.no_market_ask_probability,
                    "buy_yes_edge": outcome.buy_yes_edge,
                    "buy_no_edge": outcome.buy_no_edge,
                    "edge": selected_edge,
                    "selected_direction": outcome.selected_direction,
                    "selected_token_id": outcome.selected_token_id or outcome.token_id,
                    "selected_side_executable": outcome.selected_side_executable,
                    "attractive_direction": outcome.attractive_direction,
                    "attractive_side_executable": outcome.attractive_side_executable,
                    "kelly_fraction": outcome.kelly_fraction,
                    "simulated_kelly_fraction": outcome.kelly_fraction,
                    "pricing_action": outcome.action.value,
                    "pricing_reasons": list(outcome.reasons),
                    "trade_allowed": allowed,
                    "trade_allowed_reason": "ungated_allowed" if allowed else None,
                    "blocked_reason": (
                        None
                        if allowed
                        else (
                            outcome.reasons[0]
                            if outcome.reasons
                            else "not_buy_signal"
                        )
                    ),
                    "blocked_reasons": [] if allowed else list(outcome.reasons),
                    "simulated_position_size_usd": outcome.size_usd if allowed else 0.0,
                }
            )
        return decisions

    @staticmethod
    def _resolve_realized_label(
        buckets: list[TemperatureBucket],
        realized_temperature_c: float,
        rounding,
    ) -> str:
        for bucket in buckets:
            if bucket.contains(realized_temperature_c, rounding):
                return bucket.display_label
        return buckets[-1].display_label if buckets else "unknown"
