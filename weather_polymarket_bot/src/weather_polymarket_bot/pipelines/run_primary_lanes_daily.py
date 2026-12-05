"""Run the narrow daily workflow for RJTT and EDDM and compare them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.pipelines import run_rjtt_daily
from weather_polymarket_bot.services.lane_decision_service import LaneDecisionService
from weather_polymarket_bot.services.lane_comparison_service import LaneComparisonService
from weather_polymarket_bot.services.regime_context_loader import load_json, load_regime_context


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    primary_report_dir: str = "artifacts/rjtt_daily",
    candidate_report_dir: str = "artifacts/eddm_daily",
    comparison_report_path: str = "artifacts/primary_lanes_daily/comparison_report.json",
    primary_focus_regime: str = "RJTT|24_48h",
    candidate_focus_regime: str = "EDDM|12_24h",
    monitor_regimes: list[str] | None = None,
    refresh_markets: bool = True,
    signal_history_limit: int = 5000,
) -> dict[str, Any]:
    monitor_regime_list = list(monitor_regimes or ["LTAC|12_24h"])
    primary_summary = run_rjtt_daily.run(
        settings,
        runtime_config,
        report_dir=primary_report_dir,
        focus_regime=primary_focus_regime,
        monitor_regimes=monitor_regime_list,
        regime_report_path="artifacts/ltac_rjtt_regime_report.json",
        historical_focus_report_path="artifacts/ltac_rjtt_focus_report.json",
        focus_artifact_prefix=primary_focus_regime.split("|", 1)[0].lower(),
        refresh_markets=refresh_markets,
        signal_history_limit=signal_history_limit,
    )
    candidate_summary = run_rjtt_daily.run(
        settings,
        runtime_config,
        report_dir=candidate_report_dir,
        focus_regime=candidate_focus_regime,
        monitor_regimes=monitor_regime_list,
        regime_report_path="artifacts/current_walk_forward_report.json",
        historical_focus_report_path="artifacts/ltac_rjtt_focus_report.json",
        focus_artifact_prefix=candidate_focus_regime.split("|", 1)[0].lower(),
        refresh_markets=False,
        signal_history_limit=signal_history_limit,
    )

    comparison_service = LaneComparisonService()
    comparison_report = comparison_service.build_report(
        primary_summary=primary_summary,
        primary_focus_report=_read_json(primary_summary["artifact_paths"]["focus_report"]),
        primary_timing_report=_read_json(primary_summary["artifact_paths"]["timing_report"]),
        primary_stability_report=_read_json(primary_summary["artifact_paths"]["stability_report"]),
        primary_checklist=_read_json(primary_summary["artifact_paths"]["promotion_checklist"]),
        candidate_summary=candidate_summary,
        candidate_focus_report=_read_json(candidate_summary["artifact_paths"]["focus_report"]),
        candidate_timing_report=_read_json(candidate_summary["artifact_paths"]["timing_report"]),
        candidate_stability_report=_read_json(
            candidate_summary["artifact_paths"]["stability_report"]
        ),
        candidate_checklist=_read_json(
            candidate_summary["artifact_paths"]["promotion_checklist"]
        ),
    )
    comparison_service.write_json(comparison_report, comparison_report_path)
    candidate_code = candidate_focus_regime.split("|", 1)[0].lower()
    candidate_decision_json_path = str(
        Path(comparison_report_path).with_name(f"{candidate_code}_promote_or_drop.json")
    )
    candidate_decision_md_path = str(
        Path(comparison_report_path).with_name(f"{candidate_code}_promote_or_drop.md")
    )
    decision_service = LaneDecisionService()
    decision_report = decision_service.build_report(
        candidate_regime=candidate_focus_regime,
        primary_lane=comparison_report["primary_lane"],
        candidate_lane=comparison_report["candidate_lane"],
        comparison_report=comparison_report,
        candidate_focus_report=_read_json(candidate_summary["artifact_paths"]["focus_report"]),
        candidate_timing_report=_read_json(candidate_summary["artifact_paths"]["timing_report"]),
        candidate_stability_report=_read_json(
            candidate_summary["artifact_paths"]["stability_report"]
        ),
        before_context=load_regime_context(
            "artifacts/current_walk_forward_report_before_eddm_deep_pass.json",
            candidate_focus_regime,
        ),
        after_context=load_regime_context(
            "artifacts/current_walk_forward_report.json",
            candidate_focus_regime,
        ),
    )
    decision_service.write_json(decision_report, candidate_decision_json_path)
    decision_service.write_markdown(decision_report, candidate_decision_md_path)

    summary = {
        "status": "ok",
        "primary_summary": primary_summary,
        "candidate_summary": candidate_summary,
        "comparison_report_path": comparison_report_path,
        "candidate_status": comparison_report["candidate_evaluation"]["status"],
        "candidate_decision_report_path": candidate_decision_json_path,
    }
    summary_path = Path(comparison_report_path).with_name("daily_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _read_json(path_str: str) -> dict[str, Any]:
    payload = load_json(path_str)
    return {} if payload is None else payload
