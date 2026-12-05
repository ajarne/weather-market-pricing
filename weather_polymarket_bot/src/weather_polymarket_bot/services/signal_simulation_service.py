"""Simulation policy for conservative paper trading and backtests."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from weather_polymarket_bot.domain.enums import SignalAction
from weather_polymarket_bot.domain.models import MarketSignal, OutcomeSignal
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)


class SignalSimulationService:
    """Apply trust-aware simulation policy on top of pricing signals."""

    def __init__(
        self,
        *,
        hybrid_regimes: list[str] | None = None,
        hybrid_regime_mode: str = "monitor_only",
        hybrid_small_size_scale: float = 0.10,
        probationary_mode: str = "monitor_only",
        probationary_small_size_scale: float = 0.02,
        probationary_min_station_rows: int = 4,
        probationary_min_station_unique_dates: int = 3,
        probationary_min_regime_rows: int = 1,
        probationary_min_regime_unique_dates: int = 1,
        covered_low_confidence_regimes: list[str] | None = None,
        covered_low_confidence_mode: str = "monitor_only",
        covered_low_confidence_small_size_scale: float = 0.01,
        covered_low_confidence_min_station_rows: int = 24,
        covered_low_confidence_min_station_unique_dates: int = 4,
        covered_low_confidence_min_regime_rows: int = 8,
        covered_low_confidence_min_regime_unique_dates: int = 3,
        require_calibrated_mode: bool = True,
        allow_fallback_mode: bool = False,
        require_trusted_station: bool = True,
        require_trusted_regime: bool = True,
    ) -> None:
        self.hybrid_regimes = set(hybrid_regimes or [])
        self.hybrid_regime_mode = hybrid_regime_mode
        self.hybrid_small_size_scale = max(0.0, hybrid_small_size_scale)
        self.probationary_mode = probationary_mode
        self.probationary_small_size_scale = max(0.0, probationary_small_size_scale)
        self.probationary_min_station_rows = max(0, probationary_min_station_rows)
        self.probationary_min_station_unique_dates = max(
            0, probationary_min_station_unique_dates
        )
        self.probationary_min_regime_rows = max(0, probationary_min_regime_rows)
        self.probationary_min_regime_unique_dates = max(
            0, probationary_min_regime_unique_dates
        )
        self.covered_low_confidence_regimes = set(covered_low_confidence_regimes or [])
        self.covered_low_confidence_mode = covered_low_confidence_mode
        self.covered_low_confidence_small_size_scale = max(
            0.0, covered_low_confidence_small_size_scale
        )
        self.covered_low_confidence_min_station_rows = max(
            0, covered_low_confidence_min_station_rows
        )
        self.covered_low_confidence_min_station_unique_dates = max(
            0, covered_low_confidence_min_station_unique_dates
        )
        self.covered_low_confidence_min_regime_rows = max(
            0, covered_low_confidence_min_regime_rows
        )
        self.covered_low_confidence_min_regime_unique_dates = max(
            0, covered_low_confidence_min_regime_unique_dates
        )
        self.require_calibrated_mode = require_calibrated_mode
        self.allow_fallback_mode = allow_fallback_mode
        self.require_trusted_station = require_trusted_station
        self.require_trusted_regime = require_trusted_regime

    def evaluate_signal(self, signal: MarketSignal) -> list[dict[str, Any]]:
        """Return one simulated decision row per priced outcome."""

        regime_key = self._regime_key(signal)
        probability_mode = str(signal.metadata.get("probability_mode", "fallback_distribution"))
        selected_model_variant = str(
            signal.metadata.get("selected_model_variant", "fallback_distribution")
        )
        selection_reason = str(signal.metadata.get("selection_reason", "unknown"))
        hybrid_eligible = bool(signal.metadata.get("hybrid_eligible", False))
        fallback_to_baseline = bool(signal.metadata.get("fallback_to_baseline", False))
        station_trust_status = str(signal.metadata.get("station_trust_status", "unknown"))
        regime_trust_status = str(signal.metadata.get("regime_trust_status", "unknown"))
        trust_failure_reason = signal.metadata.get("trust_failure_reason")
        calibration_quality_flag = str(
            signal.metadata.get("calibration_quality_flag", "fallback_distribution")
        )
        model_confidence_flag = str(signal.metadata.get("model_confidence_flag", "low"))
        trust_limitation_class = str(signal.metadata.get("trust_limitation_class", "unknown"))
        station_row_count = int(signal.metadata.get("station_row_count", 0) or 0)
        station_unique_dates = int(signal.metadata.get("station_unique_dates", 0) or 0)
        regime_row_count = int(signal.metadata.get("regime_row_count", 0) or 0)
        regime_unique_dates = int(signal.metadata.get("regime_unique_dates", 0) or 0)
        city = signal.feature_snapshot.metadata.get("city")
        target_date = signal.feature_snapshot.target_date.isoformat()
        station_code = signal.feature_snapshot.station_code

        decisions: list[dict[str, Any]] = []
        for outcome in signal.outcomes:
            policy_reasons: list[str] = []
            if self.require_calibrated_mode and probability_mode == "fallback_distribution":
                policy_reasons.append("fallback_probability_mode")
            elif not self.allow_fallback_mode and probability_mode == "fallback_distribution":
                policy_reasons.append("fallback_probability_mode")

            market_price_used = (
                outcome.selected_market_ask_probability
                if outcome.selected_market_ask_probability is not None
                else outcome.market_ask_probability
            )
            selected_edge = (
                outcome.selected_edge if outcome.selected_edge is not None else outcome.edge_buy
            )
            selected_direction = (
                outcome.selected_direction
                if outcome.selected_direction != "none"
                else "buy_yes"
                if outcome.market_ask_probability is not None
                else "none"
            )
            selected_token_id = outcome.selected_token_id or outcome.token_id
            trade_allowed = False
            trade_allowed_reason: str | None = None
            simulated_size_usd = 0.0
            simulated_kelly_fraction = 0.0
            probationary_assessment = self._assess_probationary_opportunity(
                regime_key=regime_key,
                selected_direction=selected_direction,
                selected_model_variant=selected_model_variant,
                hybrid_eligible=hybrid_eligible,
                probability_mode=probability_mode,
                selected_side_executable=bool(outcome.selected_side_executable),
                selected_net_ev=outcome.selected_net_ev,
                selected_edge_policy_passed=bool(
                    outcome.buy_yes_edge_policy_passed
                    if selected_direction == "buy_yes"
                    else outcome.buy_no_edge_policy_passed
                    if selected_direction == "buy_no"
                    else False
                ),
                uncertainty_tier=str(outcome.uncertainty_tier or "unknown"),
                uncertainty_fallback_level=str(
                    outcome.uncertainty_fallback_level or "fallback_distribution"
                ),
                calibration_quality_flag=calibration_quality_flag,
                model_confidence_flag=model_confidence_flag,
                trust_limitation_class=trust_limitation_class,
                station_row_count=station_row_count,
                station_unique_dates=station_unique_dates,
                regime_row_count=regime_row_count,
                regime_unique_dates=regime_unique_dates,
                station_trust_status=station_trust_status,
                regime_trust_status=regime_trust_status,
            )
            covered_low_confidence_assessment = (
                self._assess_covered_low_confidence_opportunity(
                    regime_key=regime_key,
                    selected_direction=selected_direction,
                    probability_mode=probability_mode,
                    selected_side_executable=bool(outcome.selected_side_executable),
                    selected_net_ev=outcome.selected_net_ev,
                    selected_edge_policy_passed=bool(
                        outcome.buy_yes_edge_policy_passed
                        if selected_direction == "buy_yes"
                        else outcome.buy_no_edge_policy_passed
                        if selected_direction == "buy_no"
                        else False
                    ),
                    uncertainty_tier=str(outcome.uncertainty_tier or "unknown"),
                    uncertainty_fallback_level=str(
                        outcome.uncertainty_fallback_level or "fallback_distribution"
                    ),
                    calibration_quality_flag=calibration_quality_flag,
                    model_confidence_flag=model_confidence_flag,
                    trust_limitation_class=trust_limitation_class,
                    station_row_count=station_row_count,
                    station_unique_dates=station_unique_dates,
                    regime_row_count=regime_row_count,
                    regime_unique_dates=regime_unique_dates,
                    station_trust_status=station_trust_status,
                    regime_trust_status=regime_trust_status,
                )
            )
            eligibility_tier = (
                "trusted"
                if self._trusted_for_trading(station_trust_status, regime_trust_status)
                else "covered_low_confidence_probationary"
                if covered_low_confidence_assessment["eligible"]
                else "probationary"
                if probationary_assessment["eligible"]
                else "unseen_monitor_only"
                if station_row_count <= 0
                or calibration_quality_flag == "unseen_station"
                else "monitor_only"
            )
            row_regime_bucket = (
                "trusted"
                if eligibility_tier == "trusted"
                else "covered_low_confidence_candidate"
                if eligibility_tier == "covered_low_confidence_probationary"
                else "hybrid_candidate"
                if probationary_assessment["eligible"]
                and probationary_assessment["subtype"] == "hybrid_warm"
                else "probationary_candidate"
                if probationary_assessment["eligible"]
                else "unseen_monitor_only"
                if eligibility_tier == "unseen_monitor_only"
                else "untrusted"
            )

            if (
                outcome.action != SignalAction.BUY
                or selected_direction == "none"
                or market_price_used is None
            ):
                blocked_reasons = self._merge_reasons(policy_reasons, outcome.reasons)
            elif outcome.size_usd <= 0:
                blocked_reasons = self._merge_reasons(policy_reasons, ["zero_size"])
            elif policy_reasons:
                blocked_reasons = self._merge_reasons(policy_reasons, outcome.reasons)
            else:
                blocked_reasons = []
                if self._trusted_for_trading(station_trust_status, regime_trust_status):
                    trade_allowed = True
                    trade_allowed_reason = "trusted_regime_approved"
                    simulated_size_usd = outcome.size_usd
                elif covered_low_confidence_assessment["eligible"]:
                    if self.covered_low_confidence_mode == "monitor_only":
                        blocked_reasons = ["covered_low_confidence_monitor_only"]
                    elif self.covered_low_confidence_mode == "small_size":
                        trade_allowed = True
                        trade_allowed_reason = "covered_low_confidence_small_size_approved"
                        simulated_size_usd = (
                            outcome.size_usd
                            * self.covered_low_confidence_small_size_scale
                        )
                    else:
                        blocked_reasons = ["covered_low_confidence_policy_blocked"]
                elif probationary_assessment["eligible"] and (
                    probationary_assessment["subtype"] == "hybrid_warm"
                ):
                    if self.hybrid_regime_mode == "monitor_only":
                        blocked_reasons = ["hybrid_monitor_only"]
                    elif self.hybrid_regime_mode == "small_size":
                        trade_allowed = True
                        trade_allowed_reason = "hybrid_small_size_approved"
                        simulated_size_usd = outcome.size_usd * self.hybrid_small_size_scale
                    else:
                        blocked_reasons = ["hybrid_regime_policy_blocked"]
                elif probationary_assessment["eligible"]:
                    if self.probationary_mode == "monitor_only":
                        blocked_reasons = ["probationary_monitor_only"]
                    elif self.probationary_mode == "small_size":
                        trade_allowed = True
                        trade_allowed_reason = "probationary_small_size_approved"
                        simulated_size_usd = (
                            outcome.size_usd * self.probationary_small_size_scale
                        )
                    else:
                        blocked_reasons = ["probationary_policy_blocked"]
                else:
                    covered_low_confidence_block_reason = covered_low_confidence_assessment[
                        "block_reason"
                    ]
                    probationary_block_reason = probationary_assessment["block_reason"]
                    if (
                        regime_key in self.covered_low_confidence_regimes
                        and covered_low_confidence_block_reason is not None
                    ):
                        blocked_reasons.append(covered_low_confidence_block_reason)
                    elif probationary_block_reason is not None:
                        blocked_reasons.append(probationary_block_reason)
                    else:
                        if self.require_trusted_station and station_trust_status != "trusted":
                            blocked_reasons.append("station_not_trusted")
                        if self.require_trusted_regime and regime_trust_status != "trusted":
                            blocked_reasons.append("regime_not_trusted")
                    if not blocked_reasons:
                        blocked_reasons.append("simulation_policy_blocked")

            if simulated_size_usd > 0 and outcome.size_usd > 0:
                simulated_kelly_fraction = outcome.kelly_fraction * (
                    simulated_size_usd / outcome.size_usd
                )

            simulation_bucket = self._simulation_bucket(
                regime_bucket=row_regime_bucket,
                trade_allowed=trade_allowed,
                blocked_reasons=blocked_reasons,
            )
            decisions.append(
                {
                    "market_group_id": signal.market_group_id,
                    "question": signal.question,
                    "station_code": station_code,
                    "city": city,
                    "target_date": target_date,
                    "lead_time_bucket": self._lead_time_bucket(signal),
                    "regime_key": regime_key,
                    "regime_bucket": row_regime_bucket,
                    "simulation_bucket": simulation_bucket,
                    "probability_mode": probability_mode,
                    "selected_model_variant": selected_model_variant,
                    "selection_reason": selection_reason,
                    "hybrid_eligible": hybrid_eligible,
                    "fallback_to_baseline": fallback_to_baseline,
                    "calibration_quality_flag": calibration_quality_flag,
                    "model_confidence_flag": model_confidence_flag,
                    "trust_limitation_class": trust_limitation_class,
                    "station_trust_status": station_trust_status,
                    "regime_trust_status": regime_trust_status,
                    "trust_failure_reason": trust_failure_reason,
                    "station_row_count": station_row_count,
                    "station_unique_dates": station_unique_dates,
                    "regime_row_count": regime_row_count,
                    "regime_unique_dates": regime_unique_dates,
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
                    "buy_yes_relative_edge": outcome.buy_yes_relative_edge,
                    "buy_no_relative_edge": outcome.buy_no_relative_edge,
                    "buy_yes_net_ev": outcome.buy_yes_net_ev,
                    "buy_no_net_ev": outcome.buy_no_net_ev,
                    "buy_yes_net_relative_edge": outcome.buy_yes_net_relative_edge,
                    "buy_no_net_relative_edge": outcome.buy_no_net_relative_edge,
                    "buy_yes_uncertainty_hurdle": outcome.buy_yes_uncertainty_hurdle,
                    "buy_no_uncertainty_hurdle": outcome.buy_no_uncertainty_hurdle,
                    "buy_yes_relative_hurdle": outcome.buy_yes_relative_hurdle,
                    "buy_no_relative_hurdle": outcome.buy_no_relative_hurdle,
                    "buy_yes_edge_policy_passed": outcome.buy_yes_edge_policy_passed,
                    "buy_no_edge_policy_passed": outcome.buy_no_edge_policy_passed,
                    "edge_policy_name": outcome.edge_policy_name,
                    "uncertainty_std_c": outcome.uncertainty_std_c,
                    "uncertainty_tier": outcome.uncertainty_tier,
                    "uncertainty_fallback_level": outcome.uncertainty_fallback_level,
                    "edge": selected_edge,
                    "selected_direction": selected_direction,
                    "selected_token_id": selected_token_id,
                    "selected_relative_edge": outcome.selected_relative_edge,
                    "selected_net_ev": outcome.selected_net_ev,
                    "selected_net_relative_edge": outcome.selected_net_relative_edge,
                    "selected_uncertainty_hurdle": outcome.selected_uncertainty_hurdle,
                    "selected_relative_hurdle": outcome.selected_relative_hurdle,
                    "selected_effective_ask_probability": (
                        outcome.selected_effective_ask_probability
                    ),
                    "selected_edge_policy_passed": (
                        outcome.buy_yes_edge_policy_passed
                        if selected_direction == "buy_yes"
                        else outcome.buy_no_edge_policy_passed
                        if selected_direction == "buy_no"
                        else False
                    ),
                    "any_edge_policy_passed": (
                        outcome.buy_yes_edge_policy_passed
                        or outcome.buy_no_edge_policy_passed
                    ),
                    "selected_side_executable": outcome.selected_side_executable,
                    "attractive_direction": outcome.attractive_direction,
                    "attractive_side_executable": outcome.attractive_side_executable,
                    "no_attractive_yes_but_attractive_no": (
                        not outcome.buy_yes_edge_attractive and outcome.buy_no_edge_attractive
                    ),
                    "no_real_edge_in_any_direction": (
                        not outcome.buy_yes_edge_attractive and not outcome.buy_no_edge_attractive
                    ),
                    "directional_edge_but_not_executable": (
                        outcome.attractive_direction != "none"
                        and not outcome.attractive_side_executable
                    ),
                    "kelly_fraction": outcome.kelly_fraction,
                    "simulated_kelly_fraction": simulated_kelly_fraction,
                    "pricing_action": outcome.action.value,
                    "pricing_reasons": list(outcome.reasons),
                    "buy_yes_reasons": list(outcome.buy_yes_reasons),
                    "buy_no_reasons": list(outcome.buy_no_reasons),
                    "eligibility_tier": eligibility_tier,
                    "probationary_eligible": probationary_assessment["eligible"],
                    "probationary_subtype": probationary_assessment["subtype"],
                    "probationary_reason": probationary_assessment["reason"],
                    "probationary_block_reason": probationary_assessment["block_reason"],
                    "covered_low_confidence_eligible": (
                        covered_low_confidence_assessment["eligible"]
                    ),
                    "covered_low_confidence_reason": (
                        covered_low_confidence_assessment["reason"]
                    ),
                    "covered_low_confidence_block_reason": (
                        covered_low_confidence_assessment["block_reason"]
                    ),
                    "trade_allowed": trade_allowed,
                    "trade_allowed_reason": trade_allowed_reason,
                    "blocked_reason": blocked_reasons[0] if blocked_reasons else None,
                    "blocked_reasons": blocked_reasons,
                    "simulated_position_size_usd": simulated_size_usd,
                }
            )
        return decisions

    def build_execution_signal(
        self,
        signal: MarketSignal,
        decisions: list[dict[str, Any]],
    ) -> MarketSignal:
        """Return a copy of the signal containing only allowed simulated trades."""

        allowed_by_label = {
            str(decision["outcome_label"]): decision
            for decision in decisions
            if bool(decision["trade_allowed"])
        }
        filtered_outcomes: list[OutcomeSignal] = []
        for outcome in signal.outcomes:
            decision = allowed_by_label.get(outcome.outcome_label)
            if decision is None:
                continue
            filtered_outcomes.append(
                outcome.model_copy(
                    update={
                        "size_usd": float(decision["simulated_position_size_usd"]),
                        "kelly_fraction": float(decision["simulated_kelly_fraction"]),
                        "reasons": [
                            *list(outcome.reasons),
                            str(decision["trade_allowed_reason"]),
                        ],
                    }
                )
            )
        return signal.model_copy(
            update={
                "outcomes": filtered_outcomes,
                "metadata": {
                    **signal.metadata,
                    "simulation_allowed_trade_count": len(filtered_outcomes),
                    "simulation_policy": {
                        "hybrid_regime_mode": self.hybrid_regime_mode,
                        "hybrid_small_size_scale": self.hybrid_small_size_scale,
                        "probationary_mode": self.probationary_mode,
                        "probationary_small_size_scale": self.probationary_small_size_scale,
                        "covered_low_confidence_mode": self.covered_low_confidence_mode,
                        "covered_low_confidence_small_size_scale": (
                            self.covered_low_confidence_small_size_scale
                        ),
                        "require_calibrated_mode": self.require_calibrated_mode,
                        "allow_fallback_mode": self.allow_fallback_mode,
                        "require_trusted_station": self.require_trusted_station,
                        "require_trusted_regime": self.require_trusted_regime,
                    },
                },
            }
        )

    def summarize_decisions(self, decisions: list[dict[str, Any]]) -> dict[str, Any]:
        """Summarize simulated decisions for artifact reporting."""

        if not decisions:
            return {
                "decision_count": 0,
                "market_count": 0,
                "allowed_trade_count": 0,
                "blocked_trade_count": 0,
                "blocked_reason_counts": {},
                "allowed_reason_counts": {},
                "average_edge": None,
                "average_allowed_edge": None,
                "average_simulated_size_usd": None,
                "selected_direction_counts": {},
                "attractive_direction_counts": {},
                "directional_summary": {},
                "turnover": 0.0,
                "total_pnl": 0.0,
                "average_pnl": None,
                "win_rate": None,
                "performance_by_regime": [],
                "performance_by_regime_bucket": [],
            }

        frame = pd.DataFrame(decisions)
        blocked_reason_counts = Counter(
            reason for reason in frame["blocked_reason"].dropna().astype(str).tolist()
        )
        allowed_reason_counts = Counter(
            reason
            for reason in frame["trade_allowed_reason"].dropna().astype(str).tolist()
        )
        performance_by_regime = self._group_summary(frame, ["regime_key"])
        performance_by_bucket = self._group_summary(frame, ["simulation_bucket"])
        summary = {
            "decision_count": len(frame),
            "market_count": int(frame["market_group_id"].nunique()),
            "allowed_trade_count": int(frame["trade_allowed"].sum()),
            "blocked_trade_count": int((~frame["trade_allowed"]).sum()),
            "blocked_reason_counts": dict(blocked_reason_counts),
            "allowed_reason_counts": dict(allowed_reason_counts),
            "average_edge": self._float_or_none(frame["edge"].mean()),
            "average_allowed_edge": self._float_or_none(
                frame.loc[frame["trade_allowed"], "edge"].mean()
            ),
            "average_simulated_size_usd": self._float_or_none(
                frame.loc[frame["trade_allowed"], "simulated_position_size_usd"].mean()
            ),
            "selected_direction_counts": self._counter(frame, "selected_direction"),
            "attractive_direction_counts": self._counter(frame, "attractive_direction"),
            "eligibility_tier_counts": self._counter(frame, "eligibility_tier"),
            "probationary_subtype_counts": self._counter(frame, "probationary_subtype"),
            "directional_summary": self._directional_summary(frame),
            "performance_by_regime": performance_by_regime,
            "performance_by_regime_bucket": performance_by_bucket,
            "performance_by_eligibility_tier": self._group_summary(
                frame,
                ["eligibility_tier"],
            ),
        }
        if "pnl" in frame.columns:
            allowed = frame.loc[frame["trade_allowed"]]
            summary.update(
                {
                    "turnover": self._float_or_none(
                        allowed["simulated_position_size_usd"].sum()
                    )
                    or 0.0,
                    "total_pnl": self._float_or_none(allowed["pnl"].sum()) or 0.0,
                    "average_pnl": self._float_or_none(allowed["pnl"].mean()),
                    "win_rate": self._float_or_none(allowed["won_trade"].mean()),
                }
            )
        else:
            summary.update(
                {
                    "turnover": 0.0,
                    "total_pnl": 0.0,
                    "average_pnl": None,
                    "win_rate": None,
                }
            )
        return summary

    def write_artifacts(
        self,
        *,
        decisions: list[dict[str, Any]],
        report: dict[str, Any],
        report_path: str | None = None,
        decisions_path: str | None = None,
    ) -> None:
        """Persist simulation report JSON and decision CSV when requested."""

        if report_path is not None:
            path = Path(report_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if decisions_path is not None:
            path = Path(decisions_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            frame = pd.DataFrame(decisions)
            if "pricing_reasons" in frame.columns:
                frame["pricing_reasons"] = frame["pricing_reasons"].apply(json.dumps)
            if "buy_yes_reasons" in frame.columns:
                frame["buy_yes_reasons"] = frame["buy_yes_reasons"].apply(json.dumps)
            if "buy_no_reasons" in frame.columns:
                frame["buy_no_reasons"] = frame["buy_no_reasons"].apply(json.dumps)
            if "blocked_reasons" in frame.columns:
                frame["blocked_reasons"] = frame["blocked_reasons"].apply(json.dumps)
            frame.to_csv(path, index=False)

    def _trusted_for_trading(
        self,
        station_trust_status: str,
        regime_trust_status: str,
    ) -> bool:
        if self.require_trusted_station and station_trust_status != "trusted":
            return False
        if self.require_trusted_regime and regime_trust_status != "trusted":
            return False
        return True

    def _regime_key(self, signal: MarketSignal) -> str:
        return f"{signal.feature_snapshot.station_code}|{self._lead_time_bucket(signal)}"

    def _lead_time_bucket(self, signal: MarketSignal) -> str:
        lead_time_hours = signal.feature_snapshot.features.get("lead_time_hours", 0.0)
        return BucketProbabilityModel.lead_time_bucket_label(lead_time_hours)

    def _regime_bucket(self, signal: MarketSignal, regime_key: str) -> str:
        regime_status = str(signal.metadata.get("regime_trust_status", "unknown"))
        if regime_status == "trusted":
            return "trusted"
        if regime_key in self.hybrid_regimes:
            return "hybrid_candidate"
        return "untrusted"

    @staticmethod
    def _merge_reasons(*groups: list[str]) -> list[str]:
        seen: set[str] = set()
        merged: list[str] = []
        for group in groups:
            for reason in group:
                if reason not in seen:
                    seen.add(reason)
                    merged.append(reason)
        return merged

    @staticmethod
    def _counter(frame: pd.DataFrame, column: str) -> dict[str, int]:
        if column not in frame.columns:
            return {}
        counts = frame[column].dropna().astype(str).value_counts().sort_index()
        return {str(key): int(value) for key, value in counts.items()}

    def _directional_summary(self, frame: pd.DataFrame) -> dict[str, int]:
        if frame.empty:
            return {}
        return {
            "no_attractive_yes_but_attractive_no": int(
                frame["no_attractive_yes_but_attractive_no"].fillna(False).sum()
            ),
            "no_real_edge_in_any_direction": int(
                frame["no_real_edge_in_any_direction"].fillna(False).sum()
            ),
            "directional_edge_but_not_executable": int(
                frame["directional_edge_but_not_executable"].fillna(False).sum()
            ),
        }

    @staticmethod
    def _simulation_bucket(
        *,
        regime_bucket: str,
        trade_allowed: bool,
        blocked_reasons: list[str],
    ) -> str:
        if trade_allowed and regime_bucket == "trusted":
            return "trusted_trade"
        if trade_allowed and regime_bucket == "covered_low_confidence_candidate":
            return "covered_low_confidence_small_size_trade"
        if trade_allowed and regime_bucket == "hybrid_candidate":
            return "hybrid_small_size_trade"
        if trade_allowed and regime_bucket == "probationary_candidate":
            return "probationary_small_size_trade"
        if "covered_low_confidence_monitor_only" in blocked_reasons:
            return "covered_low_confidence_monitor_only"
        if "hybrid_monitor_only" in blocked_reasons:
            return "hybrid_monitor_only"
        if "probationary_monitor_only" in blocked_reasons:
            return "probationary_monitor_only"
        if regime_bucket == "trusted":
            return "trusted_blocked"
        if regime_bucket == "covered_low_confidence_candidate":
            return "covered_low_confidence_blocked"
        if regime_bucket == "hybrid_candidate":
            return "hybrid_blocked"
        if regime_bucket == "probationary_candidate":
            return "probationary_blocked"
        if regime_bucket == "unseen_monitor_only":
            return "unseen_monitor_only"
        return "untrusted_blocked"

    def _assess_probationary_opportunity(
        self,
        *,
        regime_key: str,
        selected_direction: str,
        selected_model_variant: str,
        hybrid_eligible: bool,
        probability_mode: str,
        selected_side_executable: bool,
        selected_net_ev: float | None,
        selected_edge_policy_passed: bool,
        uncertainty_tier: str,
        uncertainty_fallback_level: str,
        calibration_quality_flag: str,
        model_confidence_flag: str,
        trust_limitation_class: str,
        station_row_count: int,
        station_unique_dates: int,
        regime_row_count: int,
        regime_unique_dates: int,
        station_trust_status: str,
        regime_trust_status: str,
    ) -> dict[str, Any]:
        if station_trust_status == "trusted" and regime_trust_status == "trusted":
            return {
                "eligible": False,
                "subtype": None,
                "reason": "trusted_regime",
                "block_reason": "trusted_regime",
            }
        subtype = (
            "hybrid_warm"
            if regime_key in self.hybrid_regimes
            and hybrid_eligible
            and selected_model_variant == "warm_uplift_gbr"
            else "general"
        )
        if probability_mode == "fallback_distribution":
            return self._probationary_block("fallback_probability_mode", subtype=subtype)
        if selected_direction == "none":
            return self._probationary_block("no_directional_opportunity", subtype=subtype)
        if not selected_side_executable:
            return self._probationary_block("probationary_not_executable", subtype=subtype)
        if selected_net_ev is None or float(selected_net_ev) <= 0.0:
            return self._probationary_block("net_ev_non_positive", subtype=subtype)
        if not selected_edge_policy_passed:
            return self._probationary_block("edge_policy_failed", subtype=subtype)
        if uncertainty_tier not in {"low", "medium"}:
            return self._probationary_block("probationary_uncertainty_too_high", subtype=subtype)
        if uncertainty_fallback_level in {"fallback_distribution", "global"}:
            return self._probationary_block(
                "probationary_uncertainty_too_coarse",
                subtype=subtype,
            )
        if calibration_quality_flag in {"fallback_distribution", "unseen_station"}:
            return self._probationary_block(
                "probationary_calibration_too_weak",
                subtype=subtype,
            )
        if model_confidence_flag == "low":
            return self._probationary_block(
                "probationary_model_confidence_low",
                subtype=subtype,
            )
        if trust_limitation_class == "quality_limited":
            return self._probationary_block(
                "probationary_quality_limited",
                subtype=subtype,
            )
        if station_row_count < self.probationary_min_station_rows:
            return self._probationary_block(
                "probationary_station_history_too_thin",
                subtype=subtype,
            )
        if station_unique_dates < self.probationary_min_station_unique_dates:
            return self._probationary_block(
                "probationary_station_dates_too_thin",
                subtype=subtype,
            )
        if regime_row_count < self.probationary_min_regime_rows:
            return self._probationary_block(
                "probationary_regime_history_too_thin",
                subtype=subtype,
            )
        if regime_unique_dates < self.probationary_min_regime_unique_dates:
            return self._probationary_block(
                "probationary_regime_dates_too_thin",
                subtype=subtype,
            )
        reason = (
            "hybrid_warm_probationary"
            if subtype == "hybrid_warm"
            else "positive_ev_non_trusted_probationary"
        )
        return {
            "eligible": True,
            "subtype": subtype,
            "reason": reason,
            "block_reason": None,
        }

    def _assess_covered_low_confidence_opportunity(
        self,
        *,
        regime_key: str,
        selected_direction: str,
        probability_mode: str,
        selected_side_executable: bool,
        selected_net_ev: float | None,
        selected_edge_policy_passed: bool,
        uncertainty_tier: str,
        uncertainty_fallback_level: str,
        calibration_quality_flag: str,
        model_confidence_flag: str,
        trust_limitation_class: str,
        station_row_count: int,
        station_unique_dates: int,
        regime_row_count: int,
        regime_unique_dates: int,
        station_trust_status: str,
        regime_trust_status: str,
    ) -> dict[str, Any]:
        if station_trust_status == "trusted" and regime_trust_status == "trusted":
            return self._probationary_block(
                "covered_low_confidence_trusted_regime",
                subtype="covered_low_confidence",
            )
        if regime_key not in self.covered_low_confidence_regimes:
            return self._probationary_block(
                "covered_low_confidence_not_allowlisted",
                subtype="covered_low_confidence",
            )
        if station_row_count <= 0 or calibration_quality_flag == "unseen_station":
            return self._probationary_block(
                "covered_low_confidence_zero_history",
                subtype="covered_low_confidence",
            )
        if probability_mode == "fallback_distribution":
            return self._probationary_block(
                "fallback_probability_mode",
                subtype="covered_low_confidence",
            )
        if selected_direction == "none":
            return self._probationary_block(
                "no_directional_opportunity",
                subtype="covered_low_confidence",
            )
        if not selected_side_executable:
            return self._probationary_block(
                "covered_low_confidence_not_executable",
                subtype="covered_low_confidence",
            )
        if selected_net_ev is None or float(selected_net_ev) <= 0.0:
            return self._probationary_block(
                "net_ev_non_positive",
                subtype="covered_low_confidence",
            )
        if not selected_edge_policy_passed:
            return self._probationary_block(
                "edge_policy_failed",
                subtype="covered_low_confidence",
            )
        if uncertainty_tier != "low":
            return self._probationary_block(
                "covered_low_confidence_uncertainty_not_low",
                subtype="covered_low_confidence",
            )
        if uncertainty_fallback_level in {"fallback_distribution", "global"}:
            return self._probationary_block(
                "covered_low_confidence_uncertainty_too_coarse",
                subtype="covered_low_confidence",
            )
        if trust_limitation_class == "quality_limited":
            return self._probationary_block(
                "covered_low_confidence_quality_limited",
                subtype="covered_low_confidence",
            )
        if model_confidence_flag != "low":
            return self._probationary_block(
                "covered_low_confidence_not_low_confidence",
                subtype="covered_low_confidence",
            )
        if station_row_count < self.covered_low_confidence_min_station_rows:
            return self._probationary_block(
                "covered_low_confidence_station_history_too_thin",
                subtype="covered_low_confidence",
            )
        if station_unique_dates < self.covered_low_confidence_min_station_unique_dates:
            return self._probationary_block(
                "covered_low_confidence_station_dates_too_thin",
                subtype="covered_low_confidence",
            )
        if regime_row_count < self.covered_low_confidence_min_regime_rows:
            return self._probationary_block(
                "covered_low_confidence_regime_history_too_thin",
                subtype="covered_low_confidence",
            )
        if regime_unique_dates < self.covered_low_confidence_min_regime_unique_dates:
            return self._probationary_block(
                "covered_low_confidence_regime_dates_too_thin",
                subtype="covered_low_confidence",
            )
        return {
            "eligible": True,
            "subtype": "covered_low_confidence",
            "reason": "covered_low_confidence_allowlist",
            "block_reason": None,
        }

    @staticmethod
    def _probationary_block(reason: str, *, subtype: str) -> dict[str, Any]:
        return {
            "eligible": False,
            "subtype": subtype,
            "reason": None,
            "block_reason": reason,
        }

    def _group_summary(
        self,
        frame: pd.DataFrame,
        group_columns: list[str],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for keys, group in frame.groupby(group_columns, dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            payload = {
                column: value
                for column, value in zip(group_columns, keys, strict=True)
            }
            payload.update(
                {
                    "decision_count": len(group),
                    "allowed_trade_count": int(group["trade_allowed"].sum()),
                    "blocked_trade_count": int((~group["trade_allowed"]).sum()),
                    "average_edge": self._float_or_none(group["edge"].mean()),
                    "average_simulated_size_usd": self._float_or_none(
                        group.loc[group["trade_allowed"], "simulated_position_size_usd"].mean()
                    ),
                }
            )
            if "pnl" in group.columns:
                allowed = group.loc[group["trade_allowed"]]
                payload.update(
                    {
                        "turnover": self._float_or_none(
                            allowed["simulated_position_size_usd"].sum()
                        ),
                        "total_pnl": self._float_or_none(allowed["pnl"].sum()),
                        "average_pnl": self._float_or_none(allowed["pnl"].mean()),
                        "win_rate": self._float_or_none(allowed["won_trade"].mean()),
                    }
                )
            rows.append(payload)
        return rows

    @staticmethod
    def _float_or_none(value: Any) -> float | None:
        if value is None or pd.isna(value):
            return None
        return float(value)
