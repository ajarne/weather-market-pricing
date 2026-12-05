"""Compare trusted-regime simulation results across edge-filter policies."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd

from weather_polymarket_bot.backtesting.simulator import BacktestScenario
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)
from weather_polymarket_bot.models.calibration.guarded_hybrid_selector import (
    GuardedHybridSelector,
)
from weather_polymarket_bot.models.risk.limits import RiskLimits
from weather_polymarket_bot.services.backtest_service import BacktestService
from weather_polymarket_bot.services.signal_simulation_service import (
    SignalSimulationService,
)


@dataclass(frozen=True)
class EdgePolicyConfiguration:
    """One candidate edge policy to compare on trusted regimes."""

    name: str
    edge_policy: str


class EdgePolicyComparisonService:
    """Run trusted-only backtest comparisons across edge-filter policies."""

    def __init__(self, backtest_service: BacktestService) -> None:
        self.backtest_service = backtest_service

    @staticmethod
    def default_configurations() -> list[EdgePolicyConfiguration]:
        return [
            EdgePolicyConfiguration(name="flat_absolute", edge_policy="flat_absolute"),
            EdgePolicyConfiguration(name="relative_only", edge_policy="relative_only"),
            EdgePolicyConfiguration(name="uncertainty_only", edge_policy="uncertainty_only"),
            EdgePolicyConfiguration(name="hybrid", edge_policy="hybrid"),
        ]

    def run(
        self,
        *,
        scenarios: list[BacktestScenario],
        probability_model: BucketProbabilityModel | GuardedHybridSelector | None,
        base_risk_limits: RiskLimits,
        consensus_shrink: float,
        fee_bps: float,
        slippage_bps: float,
        trusted_simulation_service: SignalSimulationService,
        configurations: list[EdgePolicyConfiguration] | None = None,
    ) -> tuple[dict[str, Any], pd.DataFrame]:
        policy_configs = configurations or self.default_configurations()
        if not scenarios:
            return {"status": "no_scenarios", "policies": []}, pd.DataFrame()

        policy_reports: list[dict[str, Any]] = []
        combined_rows: list[dict[str, Any]] = []

        for config in policy_configs:
            risk_limits = replace(base_risk_limits, edge_policy=config.edge_policy)
            result = self.backtest_service.run(
                scenarios=scenarios,
                probability_model=probability_model,
                risk_limits=risk_limits,
                consensus_shrink=consensus_shrink,
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                simulation_service=trusted_simulation_service,
            )
            decisions = [
                dict(row)
                for row in result.metadata.get("simulation_decisions", [])
                if row.get("regime_bucket") == "trusted"
            ]
            for row in decisions:
                row["edge_policy_config"] = config.name
                combined_rows.append(row)
            trusted_summary = trusted_simulation_service.summarize_decisions(decisions)
            policy_reports.append(
                {
                    "name": config.name,
                    "edge_policy": config.edge_policy,
                    "trusted_summary": trusted_summary,
                    "overall_backtest": {
                        "total_pnl": result.total_pnl,
                        "total_return": result.total_return,
                        "turnover": result.turnover,
                        "brier_score": result.brier_score,
                        "log_loss": result.log_loss,
                    },
                }
            )

        frame = pd.DataFrame(combined_rows)
        report = {
            "status": "ok",
            "focus": "trusted_regimes_only",
            "policies": policy_reports,
            "comparison": self._comparison(frame, base_risk_limits),
            "recommendation": self._recommend(policy_reports),
        }
        return report, frame

    def write_artifacts(
        self,
        *,
        report: dict[str, Any],
        decisions_frame: pd.DataFrame,
        report_path: str | None = None,
        summary_csv_path: str | None = None,
        decisions_csv_path: str | None = None,
    ) -> None:
        if report_path is not None:
            path = Path(report_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if summary_csv_path is not None:
            path = Path(summary_csv_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            summary_rows = []
            for item in report.get("policies", []):
                trusted_summary = item.get("trusted_summary", {})
                summary_rows.append(
                    {
                        "name": item.get("name"),
                        "edge_policy": item.get("edge_policy"),
                        "allowed_trade_count": trusted_summary.get("allowed_trade_count"),
                        "blocked_trade_count": trusted_summary.get("blocked_trade_count"),
                        "average_edge": trusted_summary.get("average_edge"),
                        "average_allowed_edge": trusted_summary.get("average_allowed_edge"),
                        "average_simulated_size_usd": trusted_summary.get(
                            "average_simulated_size_usd"
                        ),
                        "turnover": trusted_summary.get("turnover"),
                        "total_pnl": trusted_summary.get("total_pnl"),
                        "no_attractive_yes_but_attractive_no": trusted_summary.get(
                            "directional_summary", {}
                        ).get("no_attractive_yes_but_attractive_no"),
                    }
                )
            pd.DataFrame(summary_rows).to_csv(path, index=False)
        if decisions_csv_path is not None:
            path = Path(decisions_csv_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            frame = decisions_frame.copy()
            for column in [
                "pricing_reasons",
                "buy_yes_reasons",
                "buy_no_reasons",
                "blocked_reasons",
            ]:
                if column in frame.columns:
                    frame[column] = frame[column].apply(json.dumps)
            frame.to_csv(path, index=False)

    def _comparison(
        self,
        frame: pd.DataFrame,
        base_risk_limits: RiskLimits,
    ) -> dict[str, Any]:
        if frame.empty:
            return {}
        join_keys = ["market_group_id", "regime_key", "outcome_label"]
        base = frame[frame["edge_policy_config"] == "flat_absolute"].copy()
        hybrid = frame[frame["edge_policy_config"] == "hybrid"].copy()
        if base.empty or hybrid.empty:
            return {}
        merged = base.merge(
            hybrid,
            on=join_keys,
            how="inner",
            suffixes=("_flat", "_hybrid"),
        )
        if merged.empty:
            return {}
        cheap_tail_mask = (
            pd.to_numeric(
                merged["selected_effective_ask_probability_hybrid"],
                errors="coerce",
            ).fillna(0.0)
            <= base_risk_limits.cheap_tail_price_cutoff
        )
        flat_blocked_hybrid_pass = (
            ~merged["any_edge_policy_passed_flat"].fillna(False)
            & merged["any_edge_policy_passed_hybrid"].fillna(False)
        )
        flat_blocked_hybrid_trade = (
            (~merged["trade_allowed_flat"].fillna(False))
            & merged["trade_allowed_hybrid"].fillna(False)
        )
        return {
            "flat_blocked_hybrid_edge_pass_count": int(flat_blocked_hybrid_pass.sum()),
            "flat_blocked_hybrid_edge_pass_cheap_tail_count": int(
                (flat_blocked_hybrid_pass & cheap_tail_mask).sum()
            ),
            "flat_blocked_hybrid_edge_pass_noncheap_count": int(
                (flat_blocked_hybrid_pass & ~cheap_tail_mask).sum()
            ),
            "flat_blocked_hybrid_trade_count": int(flat_blocked_hybrid_trade.sum()),
            "flat_blocked_hybrid_trade_cheap_tail_count": int(
                (flat_blocked_hybrid_trade & cheap_tail_mask).sum()
            ),
            "flat_blocked_hybrid_examples": merged.loc[
                flat_blocked_hybrid_pass,
                [
                    "market_group_id",
                    "regime_key",
                    "outcome_label",
                    "selected_direction_hybrid",
                    "selected_effective_ask_probability_hybrid",
                    "edge_flat",
                    "edge_hybrid",
                    "selected_relative_edge_hybrid",
                    "selected_net_ev_hybrid",
                    "selected_uncertainty_hurdle_hybrid",
                    "selected_relative_hurdle_hybrid",
                    "blocked_reason_flat",
                    "blocked_reason_hybrid",
                ],
            ]
            .head(10)
            .to_dict(orient="records"),
        }

    def _recommend(self, policy_reports: list[dict[str, Any]]) -> dict[str, Any]:
        indexed = {item["name"]: item for item in policy_reports}
        hybrid = indexed.get("hybrid")
        baseline = indexed.get("flat_absolute")
        if hybrid is None:
            return {"recommended_edge_policy": None, "reason": "hybrid_not_present"}
        hybrid_allowed = int(hybrid["trusted_summary"].get("allowed_trade_count") or 0)
        baseline_allowed = 0 if baseline is None else int(
            baseline["trusted_summary"].get("allowed_trade_count") or 0
        )
        if hybrid_allowed > baseline_allowed:
            return {
                "recommended_edge_policy": "hybrid",
                "reason": "more_trusted_trades_than_flat_absolute",
                "baseline_allowed_trade_count": baseline_allowed,
                "hybrid_allowed_trade_count": hybrid_allowed,
            }
        return {
            "recommended_edge_policy": "hybrid",
            "reason": "safer_default_even_without_more_trades",
            "baseline_allowed_trade_count": baseline_allowed,
            "hybrid_allowed_trade_count": hybrid_allowed,
        }
