"""Compare the current primary trusted lane against one candidate lane."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class LaneComparisonService:
    """Build a narrow RJTT-vs-EDDM comparison report."""

    def build_report(
        self,
        *,
        primary_summary: dict[str, Any],
        primary_focus_report: dict[str, Any],
        primary_timing_report: dict[str, Any],
        primary_stability_report: dict[str, Any],
        primary_checklist: dict[str, Any],
        candidate_summary: dict[str, Any],
        candidate_focus_report: dict[str, Any],
        candidate_timing_report: dict[str, Any],
        candidate_stability_report: dict[str, Any],
        candidate_checklist: dict[str, Any],
    ) -> dict[str, Any]:
        primary_lane = self._lane_snapshot(
            summary=primary_summary,
            focus_report=primary_focus_report,
            timing_report=primary_timing_report,
            stability_report=primary_stability_report,
            checklist_report=primary_checklist,
        )
        candidate_lane = self._lane_snapshot(
            summary=candidate_summary,
            focus_report=candidate_focus_report,
            timing_report=candidate_timing_report,
            stability_report=candidate_stability_report,
            checklist_report=candidate_checklist,
        )
        candidate_decision = self._candidate_decision(candidate_lane)
        return {
            "status": "ok",
            "primary_lane": primary_lane,
            "candidate_lane": candidate_lane,
            "comparison": {
                "coverage_delta": {
                    "walk_forward_rows_delta": (
                        candidate_lane["walk_forward_rows"] - primary_lane["walk_forward_rows"]
                    ),
                    "walk_forward_unique_dates_delta": (
                        candidate_lane["walk_forward_unique_dates"]
                        - primary_lane["walk_forward_unique_dates"]
                    ),
                },
                "quality_delta": {
                    "rmse_delta": self._diff(candidate_lane["rmse"], primary_lane["rmse"]),
                    "mae_delta": self._diff(candidate_lane["mae"], primary_lane["mae"]),
                },
                "live_opportunity_delta": {
                    "positive_ev_executable_delta": (
                        candidate_lane["positive_ev_executable_count"]
                        - primary_lane["positive_ev_executable_count"]
                    ),
                    "allowed_trade_delta": (
                        candidate_lane["allowed_trade_count"]
                        - primary_lane["allowed_trade_count"]
                    ),
                },
            },
            "candidate_evaluation": candidate_decision,
            "recommendation": {
                "primary_lane": "keep_rjtt_as_main_trusted_lane",
                "candidate_lane": candidate_decision["status"],
                "next_step": (
                    "keep_focusing_on_only_rjtt_and_eddm"
                    if candidate_decision["status"] != "become_trusted_simulated_lane"
                    else "begin_small_scale_paper_trading_workflow_centered_on_strongest_lanes"
                ),
            },
        }

    def write_json(self, payload: dict[str, Any], path: str) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _lane_snapshot(
        self,
        *,
        summary: dict[str, Any],
        focus_report: dict[str, Any],
        timing_report: dict[str, Any],
        stability_report: dict[str, Any],
        checklist_report: dict[str, Any],
    ) -> dict[str, Any]:
        focus = focus_report.get("focus_regime_current", {})
        coverage = focus.get("coverage_and_quality", {})
        recurring = stability_report.get("current_target", {}).get("recurring_outcomes", [])
        checklist = checklist_report.get("promotion_checklist", [])
        return {
            "focus_regime": summary.get("focus_regime"),
            "city": focus.get("city"),
            "station_code": focus.get("station_code"),
            "trust_status": coverage.get("trust_status"),
            "trust_failure_reason": coverage.get("trust_failure_reason"),
            "focus_recommendation": summary.get("focus_recommendation"),
            "station_row_count": coverage.get("station_row_count"),
            "station_unique_dates": coverage.get("station_unique_dates"),
            "regime_row_count": coverage.get("regime_row_count"),
            "regime_unique_dates": coverage.get("regime_unique_dates"),
            "walk_forward_rows": int(coverage.get("walk_forward_rows", 0) or 0),
            "walk_forward_unique_dates": int(
                coverage.get("walk_forward_unique_target_dates", 0) or 0
            ),
            "rmse": coverage.get("rmse"),
            "mae": coverage.get("mae"),
            "positive_ev_executable_count": int(
                focus.get("positive_ev_executable_count", 0) or 0
            ),
            "allowed_trade_count": int(focus.get("allowed_trade_count", 0) or 0),
            "current_feasible_bucket_count": int(
                focus.get("current_timing", {}).get("feasible_bucket_count", 0) or 0
            ),
            "timing_material_gain": bool(
                timing_report.get("earliest_vs_latest_delta", {}).get("material_gain", False)
            ),
            "current_snapshot_bucket": focus.get("current_timing", {}).get(
                "evaluation_snapshot_bucket"
            ),
            "history_snapshot_count": int(
                timing_report.get("history_coverage", {}).get("snapshot_count", 0) or 0
            ),
            "stable_recurring_outcome_count": int(
                stability_report.get("current_target", {}).get(
                    "stable_recurring_outcome_count",
                    0,
                )
                or 0
            ),
            "material_persistence_detected": bool(
                stability_report.get("current_target", {}).get(
                    "material_persistence_detected",
                    False,
                )
            ),
            "key_recurring_outcomes": recurring[:5],
            "checklist": checklist,
        }

    def _candidate_decision(self, lane: dict[str, Any]) -> dict[str, Any]:
        checklist_pass = {
            item.get("criterion"): bool(item.get("pass"))
            for item in lane.get("checklist", [])
        }
        if lane.get("trust_status") == "trusted" and lane.get("allowed_trade_count", 0) > 0:
            status = "become_trusted_simulated_lane"
            rationale = [
                "Candidate already passes trust and produces live simulated trades.",
            ]
        elif (
            checklist_pass.get("coverage")
            and checklist_pass.get("executable_opportunity")
            and checklist_pass.get("timing_profile")
        ):
            status = "remain_candidate_only"
            rationale = [
                "Candidate has enough coverage and executable opportunities to keep studying.",
                f"Trust blocker remains: {lane.get('trust_failure_reason') or 'unknown'}.",
            ]
        else:
            status = "stay_monitor_only"
            rationale = [
                "Candidate still fails too many promotion checks to move past monitoring.",
            ]
        return {
            "status": status,
            "rationale": rationale,
            "failed_checklist_items": [
                item.get("criterion")
                for item in lane.get("checklist", [])
                if not bool(item.get("pass"))
            ],
        }

    @staticmethod
    def _diff(left: Any, right: Any) -> float | None:
        try:
            if left is None or right is None:
                return None
            return float(left) - float(right)
        except (TypeError, ValueError):
            return None
