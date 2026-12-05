"""Build a binary promote-or-drop report for the active candidate lane."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class LaneDecisionService:
    """Convert the comparison workflow into a forced binary lane decision."""

    def build_report(
        self,
        *,
        candidate_regime: str,
        primary_lane: dict[str, Any],
        candidate_lane: dict[str, Any],
        comparison_report: dict[str, Any],
        candidate_focus_report: dict[str, Any],
        candidate_timing_report: dict[str, Any],
        candidate_stability_report: dict[str, Any],
        before_context: dict[str, Any] | None,
        after_context: dict[str, Any] | None,
    ) -> dict[str, Any]:
        checklist = candidate_lane.get("checklist", [])
        checklist_score = {
            item.get("criterion", "unknown"): bool(item.get("pass")) for item in checklist
        }
        promoted = (
            comparison_report.get("candidate_evaluation", {}).get("status")
            == "become_trusted_simulated_lane"
        )
        focus_current = candidate_focus_report.get("focus_regime_current", {})
        live_simulation = candidate_focus_report.get("live_simulation", {})
        recurring_outcomes = candidate_lane.get("key_recurring_outcomes", [])
        decisive_reason = (
            "Candidate now passes every promotion checklist item and produces live trusted simulated trades."
            if promoted
            else self._drop_reason(candidate_lane, checklist_score)
        )
        return {
            "status": "ok",
            "candidate_regime": candidate_regime,
            "decision": {
                "verdict": (
                    "promote_to_trusted_simulated_lane"
                    if promoted
                    else "drop_to_monitor_only"
                ),
                "decisive_reason": decisive_reason,
            },
            "before_after": {
                "before": before_context or {},
                "after": after_context or {},
                "delta": self._delta(before_context, after_context),
            },
            "promotion_checklist": {
                "score": int(sum(1 for passed in checklist_score.values() if passed)),
                "total": len(checklist),
                "items": checklist,
            },
            "candidate_current_state": {
                "focus_recommendation": candidate_lane.get("focus_recommendation"),
                "trust_status": candidate_lane.get("trust_status"),
                "trust_failure_reason": candidate_lane.get("trust_failure_reason"),
                "positive_ev_executable_count": candidate_lane.get(
                    "positive_ev_executable_count"
                ),
                "allowed_trade_count": candidate_lane.get("allowed_trade_count"),
                "current_feasible_bucket_count": candidate_lane.get(
                    "current_feasible_bucket_count"
                ),
                "current_snapshot_bucket": candidate_lane.get("current_snapshot_bucket"),
                "blocked_reason_counts": focus_current.get("blocked_reason_counts", {}),
                "selected_direction_counts": focus_current.get(
                    "selected_direction_counts", {}
                ),
                "timing_material_gain": candidate_lane.get("timing_material_gain"),
                "stable_recurring_outcome_count": candidate_lane.get(
                    "stable_recurring_outcome_count"
                ),
                "material_persistence_detected": candidate_lane.get(
                    "material_persistence_detected"
                ),
                "recurring_outcomes": recurring_outcomes[:5],
            },
            "primary_lane_comparison": {
                "primary_regime": primary_lane.get("focus_regime"),
                "primary_city": primary_lane.get("city"),
                "primary_allowed_trade_count": primary_lane.get("allowed_trade_count"),
                "primary_positive_ev_executable_count": primary_lane.get(
                    "positive_ev_executable_count"
                ),
                "primary_checklist": primary_lane.get("checklist", []),
                "metric_delta_vs_primary": comparison_report.get("comparison", {}),
            },
            "simulation_rerun": {
                "overall_allowed_trade_count": live_simulation.get("overall", {}).get(
                    "allowed_trade_count"
                ),
                "overall_blocked_reason_counts": live_simulation.get("overall", {}).get(
                    "blocked_reason_counts", {}
                ),
                "focus_allowed_trade_count": live_simulation.get("focus_allowed_trade_count"),
                "focus_allowed_regimes": live_simulation.get("focus_allowed_regimes", []),
            },
            "timing_profile": {
                "history_snapshot_count": candidate_lane.get("history_snapshot_count"),
                "timing_material_gain": candidate_lane.get("timing_material_gain"),
                "timing_bands": candidate_timing_report.get(
                    "current_target_by_snapshot_bucket", []
                ),
            },
            "stability_profile": {
                "current_target": candidate_stability_report.get("current_target", {}),
                "historical_regime": candidate_stability_report.get("historical_regime", {}),
            },
            "recommended_next_step": (
                "begin_small_scale_paper_trading_workflow_centered_on_strongest_lanes"
                if promoted
                else "keep_focusing_only_on_rjtt"
            ),
        }

    def write_json(self, payload: dict[str, Any], path: str) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def write_markdown(self, payload: dict[str, Any], path: str) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        decision = payload.get("decision", {})
        current = payload.get("candidate_current_state", {})
        before_after = payload.get("before_after", {})
        comparison = payload.get("primary_lane_comparison", {})
        checklist = payload.get("promotion_checklist", {})
        lines = [
            f"# {payload.get('candidate_regime', 'candidate')} Decision",
            "",
            f"Verdict: `{decision.get('verdict', 'unknown')}`",
            "",
            f"Reason: {decision.get('decisive_reason', 'unknown')}",
            "",
            "## Current State",
            f"- Trust status: `{current.get('trust_status', 'unknown')}`",
            f"- Positive-EV executable outcomes: `{current.get('positive_ev_executable_count', 0)}`",
            f"- Allowed simulated trades: `{current.get('allowed_trade_count', 0)}`",
            f"- Current feasible buckets: `{current.get('current_feasible_bucket_count', 0)}`",
            f"- Current snapshot bucket: `{current.get('current_snapshot_bucket', 'unknown')}`",
            "",
            "## Before vs After",
            f"- Before walk-forward rows: `{before_after.get('before', {}).get('walk_forward_rows', 0)}`",
            f"- After walk-forward rows: `{before_after.get('after', {}).get('walk_forward_rows', 0)}`",
            f"- Before unique dates: `{before_after.get('before', {}).get('walk_forward_unique_target_dates', 0)}`",
            f"- After unique dates: `{before_after.get('after', {}).get('walk_forward_unique_target_dates', 0)}`",
            f"- Before RMSE: `{self._fmt(before_after.get('before', {}).get('rmse'))}`",
            f"- After RMSE: `{self._fmt(before_after.get('after', {}).get('rmse'))}`",
            "",
            "## Checklist",
            f"- Passed `{checklist.get('score', 0)}/{checklist.get('total', 0)}` promotion checks",
        ]
        for item in checklist.get("items", []):
            lines.append(
                f"- `{item.get('criterion', 'unknown')}`: "
                f"`{'pass' if item.get('pass') else 'fail'}`"
            )
        lines.extend(
            [
                "",
                "## Versus RJTT",
                f"- Primary regime: `{comparison.get('primary_regime', 'unknown')}`",
                f"- Primary allowed trades: `{comparison.get('primary_allowed_trade_count', 0)}`",
                f"- Primary positive-EV executable outcomes: `{comparison.get('primary_positive_ev_executable_count', 0)}`",
                "",
                f"Recommended next step: `{payload.get('recommended_next_step', 'unknown')}`",
            ]
        )
        output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def _delta(
        before_context: dict[str, Any] | None,
        after_context: dict[str, Any] | None,
    ) -> dict[str, Any]:
        before = before_context or {}
        after = after_context or {}
        return {
            "walk_forward_rows_change": LaneDecisionService._diff(
                before.get("walk_forward_rows"),
                after.get("walk_forward_rows"),
            ),
            "walk_forward_unique_target_dates_change": LaneDecisionService._diff(
                before.get("walk_forward_unique_target_dates"),
                after.get("walk_forward_unique_target_dates"),
            ),
            "rmse_change": LaneDecisionService._diff(before.get("rmse"), after.get("rmse")),
            "mae_change": LaneDecisionService._diff(before.get("mae"), after.get("mae")),
            "bucket_log_loss_change": LaneDecisionService._diff(
                before.get("bucket_log_loss"),
                after.get("bucket_log_loss"),
            ),
            "bucket_brier_score_change": LaneDecisionService._diff(
                before.get("bucket_brier_score"),
                after.get("bucket_brier_score"),
            ),
            "trust_status_before": before.get("trust_status"),
            "trust_status_after": after.get("trust_status"),
            "trust_failure_reason_before": before.get("trust_failure_reason"),
            "trust_failure_reason_after": after.get("trust_failure_reason"),
        }

    @staticmethod
    def _drop_reason(candidate_lane: dict[str, Any], checklist_score: dict[str, bool]) -> str:
        failed_items = [key for key, passed in checklist_score.items() if not passed]
        trust_failure_reason = candidate_lane.get("trust_failure_reason")
        if trust_failure_reason:
            return (
                "Candidate still fails promotion because "
                f"`{trust_failure_reason}` remains the decisive trust blocker."
            )
        if failed_items:
            return (
                "Candidate still fails promotion because these checklist items remain red: "
                + ", ".join(f"`{item}`" for item in failed_items)
            )
        if int(candidate_lane.get("allowed_trade_count", 0) or 0) <= 0:
            return "Candidate still fails promotion because it does not produce live simulated trades."
        return "Candidate still fails promotion because it lacks decisive live evidence."

    @staticmethod
    def _diff(before: Any, after: Any) -> float | None:
        try:
            if before is None or after is None:
                return None
            return float(after) - float(before)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _fmt(value: Any) -> str:
        try:
            if value is None:
                return "n/a"
            return f"{float(value):.4f}"
        except (TypeError, ValueError):
            return "n/a"
