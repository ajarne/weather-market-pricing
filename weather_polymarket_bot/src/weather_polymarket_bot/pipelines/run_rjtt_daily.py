"""Daily RJTT-focused simulation workflow and city-by-city expansion template."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import MarketRepository, SignalRepository
from weather_polymarket_bot.pipelines import (
    discover_markets,
    parse_rules,
    price_markets,
    research_monitor,
)
from weather_polymarket_bot.services.regime_context_loader import (
    load_historical_focus_context,
    load_regime_context,
)
from weather_polymarket_bot.services.regime_expansion_template_service import (
    RegimeExpansionTemplateService,
)
from weather_polymarket_bot.services.regime_focus_analysis_service import (
    RegimeFocusAnalysisService,
)
from weather_polymarket_bot.services.signal_simulation_service import (
    SignalSimulationService,
)


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    report_dir: str = "artifacts/rjtt_daily",
    focus_regime: str = "RJTT|24_48h",
    monitor_regimes: list[str] | None = None,
    regime_report_path: str = "artifacts/ltac_rjtt_regime_report.json",
    historical_focus_report_path: str = "artifacts/ltac_rjtt_focus_report.json",
    focus_artifact_prefix: str | None = None,
    refresh_markets: bool = True,
    signal_history_limit: int = 5000,
) -> dict[str, Any]:
    """Run the main RJTT daily workflow and write focused artifacts."""

    init_db(settings)
    output_dir = Path(report_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    monitor_regime_list = list(monitor_regimes or ["LTAC|12_24h"])
    artifact_prefix = (focus_artifact_prefix or focus_regime.split("|", 1)[0]).lower()

    if refresh_markets:
        discover_markets.run(settings, runtime_config)
        parse_rules.run(settings, runtime_config)

    signals = price_markets.run(settings, runtime_config)
    run_timestamp = datetime.now(UTC)
    simulation_service = _build_simulation_service(runtime_config)
    decisions: list[dict[str, Any]] = []
    for signal in signals:
        decisions.extend(simulation_service.evaluate_signal(signal))
    live_summary = simulation_service.summarize_decisions(decisions)
    simulation_service.write_artifacts(
        decisions=decisions,
        report=live_summary,
        report_path=str(output_dir / "paper_trade_report.json"),
        decisions_path=str(output_dir / "paper_trade_decisions.csv"),
    )

    monitor_report = research_monitor.run(
        settings,
        runtime_config,
        report_path=str(output_dir / "monitor_report.json"),
        latest_outcomes_path=str(output_dir / "monitor_outcomes.csv"),
        history_path=str(output_dir / "monitor_history.csv"),
        history_summary_path=str(output_dir / "monitor_history_summary.json"),
        refresh_markets=False,
    )

    with session_scope(settings) as session:
        market_repo = MarketRepository(session)
        signal_repo = SignalRepository(session)
        market_lookup = {
            market.market_group_id: market
            for market in market_repo.list_markets_with_rules(active_only=False)
        }
        signal_history = signal_repo.list_signals(limit=signal_history_limit)

    focus_service = RegimeFocusAnalysisService()
    focus_report, focus_decisions_frame, focus_timing_frame, focus_opportunity_frame = (
        focus_service.build_report(
            run_timestamp=run_timestamp,
            focus_regime=focus_regime,
            monitor_regimes=monitor_regime_list,
            signals=signals,
            decisions=decisions,
            live_summary=live_summary,
            backtest_summary={},
            monitor_report=monitor_report,
            market_lookup=market_lookup,
            regime_context=load_regime_context(regime_report_path, focus_regime),
            historical_focus_context=load_historical_focus_context(
                historical_focus_report_path,
                [focus_regime, *monitor_regime_list],
            ),
            timing_history_path=str(output_dir / f"{artifact_prefix}_timing_history.csv"),
            opportunity_history_path=str(
                output_dir / f"{artifact_prefix}_opportunity_history.csv"
            ),
        )
    )
    focus_service.write_artifacts(
        report=focus_report,
        decisions_frame=focus_decisions_frame,
        timing_frame=focus_timing_frame,
        opportunity_frame=focus_opportunity_frame,
        report_path=str(output_dir / "focus_report.json"),
        decisions_csv_path=str(output_dir / "focus_decisions.csv"),
        timing_csv_path=str(output_dir / "focus_timing_current.csv"),
        timing_history_path=str(output_dir / f"{artifact_prefix}_timing_history.csv"),
        opportunity_history_path=str(output_dir / f"{artifact_prefix}_opportunity_history.csv"),
    )

    expansion_service = RegimeExpansionTemplateService()
    history_snapshots, history_opportunities = expansion_service.build_focus_history_frames(
        focus_regime=focus_regime,
        signal_history=signal_history,
        simulation_service=simulation_service,
    )
    timing_report = expansion_service.build_timing_report(
        focus_regime=focus_regime,
        snapshots_frame=history_snapshots,
        opportunities_frame=history_opportunities,
    )
    stability_report = expansion_service.build_stability_report(
        focus_regime=focus_regime,
        snapshots_frame=history_snapshots,
        opportunities_frame=history_opportunities,
    )
    ranking_report, ranking_frame = expansion_service.build_candidate_ranking(
        current_signals=signals,
        current_decisions=decisions,
        focus_regime=focus_regime,
        exclude_station_codes=[focus_regime.split("|", 1)[0]],
    )
    checklist_report = expansion_service.build_promotion_checklist(
        focus_regime=focus_regime,
        focus_summary=focus_report.get("focus_regime_current", {}),
        timing_report=timing_report,
        stability_report=stability_report,
    )

    expansion_service.write_json(
        timing_report,
        str(output_dir / f"{artifact_prefix}_timing_report.json"),
    )
    expansion_service.write_json(
        stability_report,
        str(output_dir / f"{artifact_prefix}_stability_report.json"),
    )
    expansion_service.write_json(
        ranking_report,
        str(output_dir / "next_candidate_ranking.json"),
    )
    expansion_service.write_json(
        checklist_report,
        str(output_dir / "promotion_checklist.json"),
    )
    expansion_service.write_csv(
        history_snapshots,
        str(output_dir / f"{artifact_prefix}_daily_snapshots.csv"),
    )
    expansion_service.write_csv(
        history_opportunities,
        str(output_dir / f"{artifact_prefix}_stability_history.csv"),
    )
    expansion_service.write_csv(
        ranking_frame,
        str(output_dir / "next_candidate_ranking.csv"),
    )

    summary = {
        "status": "ok",
        "run_timestamp": run_timestamp.astimezone(UTC).isoformat(),
        "focus_regime": focus_regime,
        "monitor_regimes": monitor_regime_list,
        "live_allowed_trade_count": int(live_summary.get("allowed_trade_count", 0) or 0),
        "focus_allowed_trade_count": int(
            focus_report.get("focus_regime_current", {}).get("allowed_trade_count", 0) or 0
        ),
        "focus_recommendation": focus_report.get("recommendation", {}).get(
            "focus_regime_recommendation"
        ),
        "timing_material_gain": bool(
            timing_report.get("earliest_vs_latest_delta", {}).get("material_gain", False)
        ),
        "next_candidate": (
            None if ranking_frame.empty else ranking_frame.iloc[0].to_dict()
        ),
        "artifact_paths": {
            "focus_report": str(output_dir / "focus_report.json"),
            "paper_trade_report": str(output_dir / "paper_trade_report.json"),
            "timing_report": str(output_dir / f"{artifact_prefix}_timing_report.json"),
            "stability_report": str(output_dir / f"{artifact_prefix}_stability_report.json"),
            "daily_snapshots": str(output_dir / f"{artifact_prefix}_daily_snapshots.csv"),
            "candidate_ranking": str(output_dir / "next_candidate_ranking.json"),
            "promotion_checklist": str(output_dir / "promotion_checklist.json"),
        },
    }
    (output_dir / "daily_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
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
        covered_low_confidence_regimes=runtime_config.simulation.covered_low_confidence_regimes,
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
