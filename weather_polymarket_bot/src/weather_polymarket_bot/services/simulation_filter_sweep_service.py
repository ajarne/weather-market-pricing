"""Sensitivity analysis for conservative paper-trading filters."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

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
class SweepConfiguration:
    """One ranked threshold configuration for trusted-regime sensitivity analysis."""

    name: str
    min_edge_threshold: float
    max_spread: float
    min_orderbook_depth: float
    kelly_fraction: float
    max_kelly_fraction: float
    max_position_fraction: float


class SimulationFilterSweepService:
    """Run ranked filter sweeps while keeping trust gating and fallback blocking intact."""

    TUNABLE_BLOCKERS: ClassVar[set[str]] = {
        "edge_below_threshold",
        "relative_edge_below_threshold",
        "uncertainty_adjusted_edge_below_threshold",
        "net_ev_non_positive",
        "thin_ask_depth",
        "spread_too_wide",
        "model_uncertainty_too_high",
        "too_close_to_resolution",
    }
    STRUCTURAL_BLOCKERS: ClassVar[set[str]] = {
        "missing_orderbook",
        "no_orderbook",
        "missing_best_ask",
        "empty_orderbook",
        "unsupported_outcome_mapping",
        "contract_inactive",
        "orderbook_fetch_error",
        "eliminated_by_observation",
        "fallback_probability_mode",
    }
    TRUST_BLOCKERS: ClassVar[set[str]] = {
        "station_not_trusted",
        "regime_not_trusted",
    }

    def __init__(self, backtest_service: BacktestService) -> None:
        self.backtest_service = backtest_service

    @staticmethod
    def default_configurations(base_risk_limits: RiskLimits) -> list[SweepConfiguration]:
        """Return a conservative ordered sweep from strictest to loosest."""

        return [
            SweepConfiguration(
                name="strict_baseline",
                min_edge_threshold=base_risk_limits.min_edge_threshold,
                max_spread=base_risk_limits.max_spread,
                min_orderbook_depth=base_risk_limits.min_orderbook_depth,
                kelly_fraction=base_risk_limits.kelly_fraction,
                max_kelly_fraction=base_risk_limits.max_kelly_fraction,
                max_position_fraction=base_risk_limits.max_position_fraction,
            ),
            SweepConfiguration(
                name="edge_2c",
                min_edge_threshold=0.02,
                max_spread=base_risk_limits.max_spread,
                min_orderbook_depth=base_risk_limits.min_orderbook_depth,
                kelly_fraction=base_risk_limits.kelly_fraction,
                max_kelly_fraction=base_risk_limits.max_kelly_fraction,
                max_position_fraction=base_risk_limits.max_position_fraction,
            ),
            SweepConfiguration(
                name="edge_1c",
                min_edge_threshold=0.01,
                max_spread=base_risk_limits.max_spread,
                min_orderbook_depth=base_risk_limits.min_orderbook_depth,
                kelly_fraction=base_risk_limits.kelly_fraction,
                max_kelly_fraction=base_risk_limits.max_kelly_fraction,
                max_position_fraction=base_risk_limits.max_position_fraction,
            ),
            SweepConfiguration(
                name="edge_half_cent",
                min_edge_threshold=0.005,
                max_spread=base_risk_limits.max_spread,
                min_orderbook_depth=base_risk_limits.min_orderbook_depth,
                kelly_fraction=base_risk_limits.kelly_fraction,
                max_kelly_fraction=base_risk_limits.max_kelly_fraction,
                max_position_fraction=base_risk_limits.max_position_fraction,
            ),
            SweepConfiguration(
                name="edge_zero",
                min_edge_threshold=0.0,
                max_spread=base_risk_limits.max_spread,
                min_orderbook_depth=base_risk_limits.min_orderbook_depth,
                kelly_fraction=base_risk_limits.kelly_fraction,
                max_kelly_fraction=base_risk_limits.max_kelly_fraction,
                max_position_fraction=base_risk_limits.max_position_fraction,
            ),
            SweepConfiguration(
                name="edge_zero_depth25",
                min_edge_threshold=0.0,
                max_spread=base_risk_limits.max_spread,
                min_orderbook_depth=25.0,
                kelly_fraction=base_risk_limits.kelly_fraction,
                max_kelly_fraction=base_risk_limits.max_kelly_fraction,
                max_position_fraction=base_risk_limits.max_position_fraction,
            ),
            SweepConfiguration(
                name="edge_zero_depth25_spread10",
                min_edge_threshold=0.0,
                max_spread=0.10,
                min_orderbook_depth=25.0,
                kelly_fraction=base_risk_limits.kelly_fraction,
                max_kelly_fraction=base_risk_limits.max_kelly_fraction,
                max_position_fraction=base_risk_limits.max_position_fraction,
            ),
            SweepConfiguration(
                name="edge_zero_depth10_spread10_small_kelly",
                min_edge_threshold=0.0,
                max_spread=0.10,
                min_orderbook_depth=10.0,
                kelly_fraction=0.05,
                max_kelly_fraction=min(0.10, base_risk_limits.max_kelly_fraction),
                max_position_fraction=min(0.01, base_risk_limits.max_position_fraction),
            ),
            SweepConfiguration(
                name="edge_zero_depth10_spread15_small_kelly",
                min_edge_threshold=0.0,
                max_spread=0.15,
                min_orderbook_depth=10.0,
                kelly_fraction=0.05,
                max_kelly_fraction=min(0.10, base_risk_limits.max_kelly_fraction),
                max_position_fraction=min(0.01, base_risk_limits.max_position_fraction),
            ),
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
        sweep_configurations: list[SweepConfiguration] | None = None,
    ) -> tuple[dict[str, Any], pd.DataFrame]:
        """Run a ranked trusted-regime sweep and return report plus flattened decisions."""

        configurations = sweep_configurations or self.default_configurations(base_risk_limits)
        if not scenarios:
            return {"status": "no_scenarios", "configurations": []}, pd.DataFrame()

        combined_rows: list[dict[str, Any]] = []
        configuration_reports: list[dict[str, Any]] = []

        for rank, configuration in enumerate(configurations, start=1):
            risk_limits = replace(
                base_risk_limits,
                min_edge_threshold=configuration.min_edge_threshold,
                max_spread=configuration.max_spread,
                min_orderbook_depth=configuration.min_orderbook_depth,
                kelly_fraction=configuration.kelly_fraction,
                max_kelly_fraction=configuration.max_kelly_fraction,
                max_position_fraction=configuration.max_position_fraction,
            )
            result = self.backtest_service.run(
                scenarios=scenarios,
                probability_model=probability_model,
                risk_limits=risk_limits,
                consensus_shrink=consensus_shrink,
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                simulation_service=trusted_simulation_service,
            )
            decisions = list(result.metadata.get("simulation_decisions", []))
            trusted_rows = [
                dict(row)
                for row in decisions
                if row.get("regime_bucket") == "trusted"
            ]
            hybrid_rows = [
                dict(row)
                for row in decisions
                if row.get("regime_bucket") == "hybrid_candidate"
            ]
            for row in trusted_rows:
                row["config_name"] = configuration.name
                row["strictness_rank"] = rank
                combined_rows.append(row)

            trusted_summary = trusted_simulation_service.summarize_decisions(trusted_rows)
            hybrid_summary = trusted_simulation_service.summarize_decisions(hybrid_rows)
            promising_counter = self._promising_blockers(trusted_rows)
            blocker_groups = self._blocker_group_counts(trusted_summary["blocked_reason_counts"])

            configuration_reports.append(
                {
                    "name": configuration.name,
                    "strictness_rank": rank,
                    "thresholds": {
                        "min_edge_threshold": configuration.min_edge_threshold,
                        "max_spread": configuration.max_spread,
                        "min_orderbook_depth": configuration.min_orderbook_depth,
                        "kelly_fraction": configuration.kelly_fraction,
                        "max_kelly_fraction": configuration.max_kelly_fraction,
                        "max_position_fraction": configuration.max_position_fraction,
                    },
                    "trusted_summary": trusted_summary,
                    "trusted_promising_blockers": dict(promising_counter),
                    "trusted_blocker_groups": blocker_groups,
                    "hybrid_monitor_summary": hybrid_summary,
                    "overall_backtest": {
                        "total_pnl": result.total_pnl,
                        "total_return": result.total_return,
                        "turnover": result.turnover,
                        "brier_score": result.brier_score,
                        "log_loss": result.log_loss,
                    },
                }
            )

        report = {
            "status": "ok",
            "focus": "trusted_regimes_only",
            "configurations": configuration_reports,
            "recommendation": self._recommend(configuration_reports),
            "blocker_analysis": self._overall_blocker_analysis(configuration_reports),
        }
        return report, pd.DataFrame(combined_rows)

    def write_artifacts(
        self,
        *,
        report: dict[str, Any],
        decisions_frame: pd.DataFrame,
        report_path: str | None = None,
        summary_csv_path: str | None = None,
        decisions_csv_path: str | None = None,
    ) -> None:
        """Persist JSON/CSV artifacts for the sweep."""

        if report_path is not None:
            path = Path(report_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        if summary_csv_path is not None:
            path = Path(summary_csv_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            summary_rows = []
            for item in report.get("configurations", []):
                trusted_summary = item.get("trusted_summary", {})
                thresholds = item.get("thresholds", {})
                summary_rows.append(
                    {
                        "name": item.get("name"),
                        "strictness_rank": item.get("strictness_rank"),
                        **thresholds,
                        "allowed_trade_count": trusted_summary.get("allowed_trade_count"),
                        "blocked_trade_count": trusted_summary.get("blocked_trade_count"),
                        "turnover": trusted_summary.get("turnover"),
                        "total_pnl": trusted_summary.get("total_pnl"),
                        "average_edge": trusted_summary.get("average_edge"),
                        "average_allowed_edge": trusted_summary.get("average_allowed_edge"),
                        "average_simulated_size_usd": trusted_summary.get(
                            "average_simulated_size_usd"
                        ),
                        "positive_edge_with_orderbook_count": item.get(
                            "trusted_promising_blockers",
                            {},
                        ).get("__positive_edge_with_orderbook_count"),
                    }
                )
            pd.DataFrame(summary_rows).to_csv(path, index=False)

        if decisions_csv_path is not None:
            path = Path(decisions_csv_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            frame = decisions_frame.copy()
            if "pricing_reasons" in frame.columns:
                frame["pricing_reasons"] = frame["pricing_reasons"].apply(json.dumps)
            if "blocked_reasons" in frame.columns:
                frame["blocked_reasons"] = frame["blocked_reasons"].apply(json.dumps)
            frame.to_csv(path, index=False)

    def _recommend(self, configuration_reports: list[dict[str, Any]]) -> dict[str, Any]:
        for item in configuration_reports:
            trusted_summary = item["trusted_summary"]
            if int(trusted_summary.get("allowed_trade_count") or 0) > 0:
                return {
                    "recommended_configuration": item["name"],
                    "reason": "first_conservative_nonzero_trusted_trade_profile",
                    "allowed_trade_count": trusted_summary.get("allowed_trade_count"),
                    "turnover": trusted_summary.get("turnover"),
                    "total_pnl": trusted_summary.get("total_pnl"),
                }
        return {
            "recommended_configuration": None,
            "reason": "no_nonzero_trusted_trade_profile_found",
            "allowed_trade_count": 0,
        }

    def _overall_blocker_analysis(
        self,
        configuration_reports: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not configuration_reports:
            return {}
        baseline = configuration_reports[0]
        loosest = configuration_reports[-1]
        return {
            "baseline_blocked_reason_counts": baseline["trusted_summary"]["blocked_reason_counts"],
            "baseline_blocker_groups": baseline["trusted_blocker_groups"],
            "baseline_promising_blockers": baseline["trusted_promising_blockers"],
            "loosest_blocked_reason_counts": loosest["trusted_summary"]["blocked_reason_counts"],
            "loosest_blocker_groups": loosest["trusted_blocker_groups"],
            "loosest_promising_blockers": loosest["trusted_promising_blockers"],
        }

    def _blocker_group_counts(
        self,
        blocked_reason_counts: dict[str, int],
    ) -> dict[str, int]:
        counter = Counter(blocked_reason_counts)
        return {
            "tunable": int(sum(counter.get(reason, 0) for reason in self.TUNABLE_BLOCKERS)),
            "structural": int(
                sum(counter.get(reason, 0) for reason in self.STRUCTURAL_BLOCKERS)
            ),
            "trust_related": int(
                sum(counter.get(reason, 0) for reason in self.TRUST_BLOCKERS)
            ),
        }

    def _promising_blockers(self, trusted_rows: list[dict[str, Any]]) -> Counter[str]:
        counter: Counter[str] = Counter()
        positive_edge_with_orderbook = 0
        for row in trusted_rows:
            ask = row.get("market_ask_probability")
            if ask in (None, "", "None"):
                continue
            edge = float(row.get("edge") or 0.0)
            if edge <= 0:
                continue
            positive_edge_with_orderbook += 1
            blocked_reason = row.get("blocked_reason")
            if blocked_reason is not None:
                counter[str(blocked_reason)] += 1
        counter["__positive_edge_with_orderbook_count"] = positive_edge_with_orderbook
        return counter
