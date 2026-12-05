from weather_polymarket_bot.services.lane_comparison_service import (
    LaneComparisonService,
)


def test_lane_comparison_marks_candidate_only_when_quality_is_still_weak() -> None:
    service = LaneComparisonService()
    report = service.build_report(
        primary_summary={
            "focus_regime": "RJTT|24_48h",
            "focus_recommendation": "remain_trusted_simulated_lane",
        },
        primary_focus_report={
            "focus_regime_current": {
                "station_code": "RJTT",
                "city": "Tokyo",
                "positive_ev_executable_count": 3,
                "allowed_trade_count": 3,
                "current_timing": {
                    "feasible_bucket_count": 3,
                    "evaluation_snapshot_bucket": "later_morning",
                },
                "coverage_and_quality": {
                    "trust_status": "trusted",
                    "walk_forward_rows": 94,
                    "walk_forward_unique_target_dates": 24,
                    "rmse": 0.78,
                    "mae": 0.40,
                },
            }
        },
        primary_timing_report={"earliest_vs_latest_delta": {"material_gain": False}},
        primary_stability_report={
            "current_target": {
                "stable_recurring_outcome_count": 2,
                "material_persistence_detected": True,
                "recurring_outcomes": [{"outcome_label": "18°C", "snapshot_count": 4}],
            }
        },
        primary_checklist={
            "promotion_checklist": [
                {"criterion": "coverage", "pass": True},
                {"criterion": "out_of_sample_quality", "pass": True},
                {"criterion": "executable_opportunity", "pass": True},
                {"criterion": "timing_profile", "pass": True},
                {"criterion": "repeated_simulation_evidence", "pass": True},
            ]
        },
        candidate_summary={
            "focus_regime": "EDDM|12_24h",
            "focus_recommendation": "keep_under_review",
        },
        candidate_focus_report={
            "focus_regime_current": {
                "station_code": "EDDM",
                "city": "Munich",
                "positive_ev_executable_count": 6,
                "allowed_trade_count": 0,
                "current_timing": {
                    "feasible_bucket_count": 10,
                    "evaluation_snapshot_bucket": "early_morning",
                },
                "coverage_and_quality": {
                    "trust_status": "weak",
                    "trust_failure_reason": "high_below_threshold_rate",
                    "walk_forward_rows": 27,
                    "walk_forward_unique_target_dates": 14,
                    "rmse": 0.58,
                    "mae": 0.44,
                },
            }
        },
        candidate_timing_report={"earliest_vs_latest_delta": {"material_gain": True}},
        candidate_stability_report={
            "current_target": {
                "stable_recurring_outcome_count": 1,
                "material_persistence_detected": True,
                "recurring_outcomes": [{"outcome_label": "8°C", "snapshot_count": 3}],
            }
        },
        candidate_checklist={
            "promotion_checklist": [
                {"criterion": "coverage", "pass": True},
                {"criterion": "out_of_sample_quality", "pass": False},
                {"criterion": "executable_opportunity", "pass": True},
                {"criterion": "timing_profile", "pass": True},
                {"criterion": "repeated_simulation_evidence", "pass": True},
            ]
        },
    )

    assert report["candidate_evaluation"]["status"] == "remain_candidate_only"
    assert report["candidate_lane"]["key_recurring_outcomes"][0]["outcome_label"] == "8°C"


def test_lane_comparison_marks_trusted_candidate_when_it_already_trades() -> None:
    service = LaneComparisonService()
    report = service.build_report(
        primary_summary={
            "focus_regime": "RJTT|24_48h",
            "focus_recommendation": "remain_trusted_simulated_lane",
        },
        primary_focus_report={
            "focus_regime_current": {"coverage_and_quality": {}, "current_timing": {}}
        },
        primary_timing_report={},
        primary_stability_report={"current_target": {"recurring_outcomes": []}},
        primary_checklist={"promotion_checklist": []},
        candidate_summary={
            "focus_regime": "EDDM|12_24h",
            "focus_recommendation": "remain_trusted_simulated_lane",
        },
        candidate_focus_report={
            "focus_regime_current": {
                "station_code": "EDDM",
                "city": "Munich",
                "positive_ev_executable_count": 2,
                "allowed_trade_count": 2,
                "current_timing": {"feasible_bucket_count": 8},
                "coverage_and_quality": {
                    "trust_status": "trusted",
                    "walk_forward_rows": 30,
                    "walk_forward_unique_target_dates": 15,
                },
            }
        },
        candidate_timing_report={"earliest_vs_latest_delta": {"material_gain": False}},
        candidate_stability_report={"current_target": {"recurring_outcomes": []}},
        candidate_checklist={"promotion_checklist": [{"criterion": "coverage", "pass": True}]},
    )

    assert report["candidate_evaluation"]["status"] == "become_trusted_simulated_lane"
