"""Tests for the BulkBackfillPlanner."""

from __future__ import annotations

from datetime import date

from weather_polymarket_bot.services.bulk_backfill_planner import (
    BackfillPlan,
    BackfillTarget,
    BulkBackfillPlanner,
)


def _make_dashboard_report() -> dict:
    """Simulate a trust dashboard report with backfill_plan rows."""
    return {
        "backfill_plan": [
            {
                "regime_key": "KORD|24_48h",
                "station_code": "KORD",
                "station_city": "Chicago",
                "lead_time_bucket": "24_48h",
                "tier": "near_trusted",
                "promotion_priority": 10.0,
                "blocker_summary": "need 2 more unique dates",
                "rows_needed": 0,
                "dates_needed": 2,
                "missing_obs": 1,
                "recommended_action": "backfill 2 more date(s) — closest to graduation",
            },
            {
                "regime_key": "KATL|24_48h",
                "station_code": "KATL",
                "station_city": "Atlanta",
                "lead_time_bucket": "24_48h",
                "tier": "data_starved",
                "promotion_priority": 70.0,
                "blocker_summary": "need 5 more rows; need 4 more unique dates",
                "rows_needed": 5,
                "dates_needed": 4,
                "missing_obs": 3,
                "recommended_action": "backfill 9 forecast+observation pairs across 4 date(s)",
            },
            {
                "regime_key": "KORD|12_24h",
                "station_code": "KORD",
                "station_city": "Chicago",
                "lead_time_bucket": "12_24h",
                "tier": "data_starved",
                "promotion_priority": 50.0,
                "blocker_summary": "need 3 more rows",
                "rows_needed": 3,
                "dates_needed": 1,
                "missing_obs": 0,
                "recommended_action": "backfill 4 forecast+observation pairs across 1 date(s)",
            },
            {
                "regime_key": "LEMD|24_48h",
                "station_code": "LEMD",
                "station_city": "Madrid",
                "lead_time_bucket": "24_48h",
                "tier": "quality_blocked",
                "promotion_priority": 200.0,
                "blocker_summary": "quality: high_rmse (RMSE=4.20)",
                "rows_needed": 0,
                "dates_needed": 0,
                "missing_obs": 0,
                "recommended_action": "needs model quality improvement",
            },
        ],
    }


def test_plan_from_dashboard_basic():
    planner = BulkBackfillPlanner(lookback_days=14, init_hours=[0, 6, 12, 18])
    plan = planner.plan_from_dashboard(
        _make_dashboard_report(),
        end_date=date(2026, 4, 4),
    )
    assert isinstance(plan, BackfillPlan)
    # Quality-blocked should be excluded by default
    assert all(t.tier != "quality_blocked" for t in plan.targets)
    assert len(plan.targets) == 3


def test_plan_excludes_quality_blocked_by_default():
    planner = BulkBackfillPlanner()
    plan = planner.plan_from_dashboard(_make_dashboard_report())
    regime_keys = {t.regime_key for t in plan.targets}
    assert "LEMD|24_48h" not in regime_keys


def test_plan_includes_quality_blocked_when_requested():
    planner = BulkBackfillPlanner(include_quality_blocked=True)
    plan = planner.plan_from_dashboard(_make_dashboard_report())
    regime_keys = {t.regime_key for t in plan.targets}
    assert "LEMD|24_48h" in regime_keys


def test_station_codes_deduplicated_and_ordered():
    planner = BulkBackfillPlanner()
    plan = planner.plan_from_dashboard(_make_dashboard_report())
    # KORD appears twice in targets but once in station_codes
    assert plan.station_codes.count("KORD") == 1
    # Priority order: KORD first (lower priority score), then KATL
    assert plan.station_codes.index("KORD") < plan.station_codes.index("KATL")


def test_api_call_estimate():
    planner = BulkBackfillPlanner(lookback_days=14, init_hours=[0, 6, 12, 18])
    plan = planner.plan_from_dashboard(
        _make_dashboard_report(),
        end_date=date(2026, 4, 4),
    )
    # 2 unique stations × 14 days × 4 init hours = 112
    assert plan.estimated_api_calls == 2 * 14 * 4


def test_generate_targeted_backfill_args():
    planner = BulkBackfillPlanner(lookback_days=14, init_hours=[0, 6, 12, 18])
    plan = planner.plan_from_dashboard(
        _make_dashboard_report(),
        end_date=date(2026, 4, 4),
    )
    args = planner.generate_targeted_backfill_args(plan, end_date=date(2026, 4, 4))

    assert args["station_codes"] == plan.station_codes[:10]
    assert args["end_date"] == date(2026, 4, 4)
    assert args["start_date"] == date(2026, 3, 22)  # 14 days back from Apr 4
    assert args["init_hours"] == [0, 6, 12, 18]
    assert args["with_observations"] is True
    assert args["rebuild_training"] is True


def test_empty_dashboard_returns_empty_plan():
    planner = BulkBackfillPlanner()
    plan = planner.plan_from_dashboard({"backfill_plan": []})
    assert plan.targets == []
    assert plan.station_codes == []
    assert plan.estimated_api_calls == 0


def test_max_targets_respected():
    planner = BulkBackfillPlanner(max_targets=2)
    plan = planner.plan_from_dashboard(_make_dashboard_report())
    assert len(plan.targets) <= 2


def test_promotable_estimate():
    planner = BulkBackfillPlanner(lookback_days=14, init_hours=[0, 6, 12, 18])
    plan = planner.plan_from_dashboard(_make_dashboard_report())
    # near_trusted KORD|24_48h needs 0 rows (within budget)
    # data_starved KORD|12_24h needs 3 rows (within 14*4=56 budget)
    # data_starved KATL|24_48h needs 5 rows (within budget)
    assert plan.estimated_new_regimes_promotable >= 2
