"""Pipeline entry point for bulk backfill planning from trust dashboard."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.services.bulk_backfill_planner import BulkBackfillPlanner


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    dashboard_report_path: str | None = None,
    lookback_days: int = 14,
    init_hours: str = "0,6,12,18",
    max_stations: int = 10,
    max_targets: int = 50,
    include_quality_blocked: bool = False,
    report_path: str | None = None,
    end_date: date | None = None,
) -> dict[str, Any]:
    """Generate a prioritized backfill plan from the trust dashboard."""

    resolved_dashboard_path = (
        Path(dashboard_report_path)
        if dashboard_report_path
        else settings.resolved_model_artifact_dir / "trust_dashboard_report.json"
    )
    if not resolved_dashboard_path.exists():
        raise FileNotFoundError(
            f"Trust dashboard report not found at {resolved_dashboard_path}. "
            "Run 'trust-dashboard' first."
        )
    dashboard_report = json.loads(
        resolved_dashboard_path.read_text(encoding="utf-8")
    )

    parsed_init_hours = sorted(
        {int(h.strip()) for h in init_hours.split(",") if h.strip()}
    )

    planner = BulkBackfillPlanner(
        lookback_days=lookback_days,
        init_hours=parsed_init_hours,
        max_stations_per_batch=max_stations,
        max_targets=max_targets,
        include_quality_blocked=include_quality_blocked,
    )

    if end_date is None:
        end_date = date.today() - timedelta(days=1)

    plan = planner.plan_from_dashboard(dashboard_report, end_date=end_date)
    backfill_args = planner.generate_targeted_backfill_args(plan, end_date=end_date)

    payload: dict[str, Any] = {
        "status": "ok",
        "targets": [
            {
                "station_code": t.station_code,
                "city": t.city,
                "regime_key": t.regime_key,
                "tier": t.tier,
                "rows_needed": t.rows_needed,
                "dates_needed": t.dates_needed,
                "missing_obs": t.missing_obs,
                "promotion_priority": t.promotion_priority,
                "recommended_action": t.recommended_action,
            }
            for t in plan.targets
        ],
        "station_codes": plan.station_codes,
        "estimated_api_calls": plan.estimated_api_calls,
        "estimated_new_regimes_promotable": plan.estimated_new_regimes_promotable,
        "plan_metadata": plan.plan_metadata,
        "targeted_backfill_args": {
            "station_codes": backfill_args["station_codes"],
            "start_date": backfill_args["start_date"].isoformat(),
            "end_date": backfill_args["end_date"].isoformat(),
            "lookback_days": backfill_args["lookback_days"],
            "init_hours": backfill_args["init_hours"],
            "batch_days": backfill_args["batch_days"],
            "station_batch_size": backfill_args["station_batch_size"],
        },
    }

    resolved_report_path = (
        Path(report_path)
        if report_path
        else settings.resolved_model_artifact_dir / "bulk_backfill_plan.json"
    )
    resolved_report_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload
