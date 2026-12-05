"""Tests for the RegimeTrustDashboardService."""

from __future__ import annotations

import pandas as pd

from weather_polymarket_bot.config import CalibrationRuntimeConfig
from weather_polymarket_bot.services.regime_trust_dashboard_service import (
    RegimeTrustDashboardService,
)


def _make_service() -> RegimeTrustDashboardService:
    """Build a service instance without real repositories (we test enrichment logic only)."""

    class FakeRepo:
        pass

    # The service's __init__ stores these but we test _enrich directly
    return RegimeTrustDashboardService.__new__(RegimeTrustDashboardService)


def _make_config() -> CalibrationRuntimeConfig:
    return CalibrationRuntimeConfig()


def _make_regime_frame() -> pd.DataFrame:
    """Simulated regime_status DataFrame like RegimeCoverageService produces."""
    return pd.DataFrame([
        {
            "station_code": "RJTT", "lead_time_bucket": "24_48h",
            "station_city": "Tokyo", "regime_key": "RJTT|24_48h",
            "trust_status": "trusted", "trust_failure_reason": None,
            "joined_rows": 25, "joined_unique_target_dates": 12,
            "missing_realized_rows": 0,
            "rows_needed_for_min_station_lead_history": 0,
            "dates_needed_for_regime_trust": 0,
            "walk_forward_rows": 20, "walk_forward_unique_target_dates": 10,
            "quality_limited": False,
            "rmse": 1.8, "residual_std": 1.5,
            "bucket_log_loss": 1.1, "bucket_brier_score": 0.45,
            "below_threshold_rate": 0.05,
        },
        {
            "station_code": "EDDM", "lead_time_bucket": "12_24h",
            "station_city": "Munich", "regime_key": "EDDM|12_24h",
            "trust_status": "trusted", "trust_failure_reason": None,
            "joined_rows": 15, "joined_unique_target_dates": 8,
            "missing_realized_rows": 0,
            "rows_needed_for_min_station_lead_history": 0,
            "dates_needed_for_regime_trust": 0,
            "walk_forward_rows": 12, "walk_forward_unique_target_dates": 7,
            "quality_limited": False,
            "rmse": 2.2, "residual_std": 2.0,
            "bucket_log_loss": 1.3, "bucket_brier_score": 0.55,
            "below_threshold_rate": 0.1,
        },
        {
            "station_code": "KORD", "lead_time_bucket": "24_48h",
            "station_city": "Chicago", "regime_key": "KORD|24_48h",
            "trust_status": "weak", "trust_failure_reason": "insufficient_dates",
            "joined_rows": 10, "joined_unique_target_dates": 4,
            "missing_realized_rows": 2,
            "rows_needed_for_min_station_lead_history": 0,
            "dates_needed_for_regime_trust": 2,
            "walk_forward_rows": 8, "walk_forward_unique_target_dates": 4,
            "quality_limited": False,
            "rmse": 2.5, "residual_std": 2.1,
            "bucket_log_loss": 1.35, "bucket_brier_score": 0.58,
            "below_threshold_rate": 0.12,
        },
        {
            "station_code": "KATL", "lead_time_bucket": "24_48h",
            "station_city": "Atlanta", "regime_key": "KATL|24_48h",
            "trust_status": "weak", "trust_failure_reason": "low_coverage",
            "joined_rows": 3, "joined_unique_target_dates": 2,
            "missing_realized_rows": 5,
            "rows_needed_for_min_station_lead_history": 5,
            "dates_needed_for_regime_trust": 4,
            "walk_forward_rows": 0, "walk_forward_unique_target_dates": 0,
            "quality_limited": False,
            "rmse": None, "residual_std": None,
            "bucket_log_loss": None, "bucket_brier_score": None,
            "below_threshold_rate": None,
        },
        {
            "station_code": "LEMD", "lead_time_bucket": "24_48h",
            "station_city": "Madrid", "regime_key": "LEMD|24_48h",
            "trust_status": "weak", "trust_failure_reason": "high_rmse",
            "joined_rows": 12, "joined_unique_target_dates": 8,
            "missing_realized_rows": 0,
            "rows_needed_for_min_station_lead_history": 0,
            "dates_needed_for_regime_trust": 0,
            "walk_forward_rows": 10, "walk_forward_unique_target_dates": 7,
            "quality_limited": True,
            "rmse": 4.2, "residual_std": 3.5,
            "bucket_log_loss": 1.6, "bucket_brier_score": 0.72,
            "below_threshold_rate": 0.15,
        },
        {
            "station_code": "CYYZ", "lead_time_bucket": "24_48h",
            "station_city": "Toronto", "regime_key": "CYYZ|24_48h",
            "trust_status": "weak", "trust_failure_reason": "low_coverage",
            "joined_rows": 0, "joined_unique_target_dates": 0,
            "missing_realized_rows": 0,
            "rows_needed_for_min_station_lead_history": 8,
            "dates_needed_for_regime_trust": 6,
            "walk_forward_rows": 0, "walk_forward_unique_target_dates": 0,
            "quality_limited": False,
            "rmse": None, "residual_std": None,
            "bucket_log_loss": None, "bucket_brier_score": None,
            "below_threshold_rate": None,
        },
    ])


def test_enrich_assigns_tiers_correctly():
    service = _make_service()
    service.calibration_config = _make_config()

    regime_status = _make_regime_frame()
    enriched = service._enrich_regime_status(regime_status)

    tiers = dict(zip(enriched["regime_key"], enriched["tier"]))
    assert tiers["RJTT|24_48h"] == "trusted"
    assert tiers["EDDM|12_24h"] == "trusted"
    assert tiers["KORD|24_48h"] == "near_trusted"  # only needs 2 more dates
    assert tiers["KATL|24_48h"] == "data_starved"  # needs 5 more rows
    assert tiers["LEMD|24_48h"] == "quality_blocked"  # RMSE 4.2 > 3.0
    assert tiers["CYYZ|24_48h"] == "data_starved"  # zero rows, needs backfill


def test_enrich_promotion_priority_order():
    service = _make_service()
    service.calibration_config = _make_config()

    regime_status = _make_regime_frame()
    enriched = service._enrich_regime_status(regime_status)

    # Trusted regimes should have lowest priority (0.0)
    trusted = enriched[enriched["tier"] == "trusted"]
    assert (trusted["promotion_priority"] == 0.0).all()

    # Near-trusted should have lower priority than data-starved
    kord = enriched[enriched["regime_key"] == "KORD|24_48h"].iloc[0]
    katl = enriched[enriched["regime_key"] == "KATL|24_48h"].iloc[0]
    assert kord["promotion_priority"] < katl["promotion_priority"]

    # Quality-blocked should have highest priority (hardest to fix)
    lemd = enriched[enriched["regime_key"] == "LEMD|24_48h"].iloc[0]
    assert lemd["promotion_priority"] > katl["promotion_priority"]


def test_classify_tiers_produces_all_categories():
    service = _make_service()
    service.calibration_config = _make_config()

    regime_status = _make_regime_frame()
    enriched = service._enrich_regime_status(regime_status)
    tiers = service._classify_tiers(enriched)

    assert len(tiers["trusted"]) == 2
    assert len(tiers["near_trusted"]) == 1
    assert len(tiers["data_starved"]) == 2  # KATL + CYYZ
    assert len(tiers["quality_blocked"]) == 1


def test_backfill_plan_excludes_trusted_and_quality_blocked():
    service = _make_service()
    service.calibration_config = _make_config()

    regime_status = _make_regime_frame()
    enriched = service._enrich_regime_status(regime_status)
    plan = service._build_backfill_plan(enriched)

    regime_keys = plan["regime_key"].tolist()
    # Trusted regimes should not be in backfill plan
    assert "RJTT|24_48h" not in regime_keys
    assert "EDDM|12_24h" not in regime_keys
    # Quality-blocked should not be in backfill plan
    assert "LEMD|24_48h" not in regime_keys
    # Near-trusted and data-starved should be in plan
    assert "KORD|24_48h" in regime_keys
    assert "KATL|24_48h" in regime_keys
    # No data regime should be in plan
    assert "CYYZ|24_48h" in regime_keys


def test_backfill_plan_sorted_by_priority():
    service = _make_service()
    service.calibration_config = _make_config()

    regime_status = _make_regime_frame()
    enriched = service._enrich_regime_status(regime_status)
    plan = service._build_backfill_plan(enriched)

    priorities = plan["promotion_priority"].tolist()
    assert priorities == sorted(priorities)


def test_blocker_summary_is_human_readable():
    service = _make_service()
    service.calibration_config = _make_config()

    regime_status = _make_regime_frame()
    enriched = service._enrich_regime_status(regime_status)

    rjtt = enriched[enriched["regime_key"] == "RJTT|24_48h"].iloc[0]
    assert rjtt["blocker_summary"] == "none"

    kord = enriched[enriched["regime_key"] == "KORD|24_48h"].iloc[0]
    assert "2 more unique dates" in kord["blocker_summary"]

    katl = enriched[enriched["regime_key"] == "KATL|24_48h"].iloc[0]
    assert "5 more rows" in katl["blocker_summary"]


def test_universe_summary_counts():
    service = _make_service()
    service.calibration_config = _make_config()

    regime_status = _make_regime_frame()
    enriched = service._enrich_regime_status(regime_status)
    tiers = service._classify_tiers(enriched)
    universe = service._universe_summary(enriched, tiers)

    assert universe["total_regimes"] == 6
    assert universe["trusted_count"] == 2
    assert universe["trust_rate"] == 2 / 6
    assert set(universe["trusted_stations"]) == {"RJTT", "EDDM"}


def test_progress_tracking_against_baseline():
    baseline = {
        "universe": {
            "total_regimes": 4,
            "trusted_count": 1,
            "trusted_stations": ["RJTT"],
        }
    }
    current = {
        "total_regimes": 6,
        "trusted_count": 2,
        "trusted_stations": ["RJTT", "EDDM"],
    }
    progress = RegimeTrustDashboardService._compute_progress(baseline, current)
    assert progress["delta_trusted"] == 1
    assert progress["newly_trusted_stations"] == ["EDDM"]
    assert progress["lost_trusted_stations"] == []


def test_recommend_action_for_near_trusted():
    service = _make_service()
    service.calibration_config = _make_config()

    row = pd.Series({
        "tier": "near_trusted",
        "rows_needed": 0,
        "dates_needed": 1,
        "missing_obs": 0,
    })
    action = service._recommend_action(row)
    assert "1 more date" in action
    assert "graduation" in action
