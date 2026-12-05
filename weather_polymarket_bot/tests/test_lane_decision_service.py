from weather_polymarket_bot.services.lane_decision_service import LaneDecisionService


def test_lane_decision_service_promotes_when_candidate_is_trusted_and_trading() -> None:
    service = LaneDecisionService()
    report = service.build_report(
        candidate_regime="EDDM|12_24h",
        primary_lane={"focus_regime": "RJTT|24_48h", "allowed_trade_count": 3},
        candidate_lane={
            "focus_regime": "EDDM|12_24h",
            "trust_status": "trusted",
            "trust_failure_reason": None,
            "allowed_trade_count": 3,
            "positive_ev_executable_count": 3,
            "current_feasible_bucket_count": 10,
            "current_snapshot_bucket": "early_morning",
            "timing_material_gain": False,
            "stable_recurring_outcome_count": 3,
            "material_persistence_detected": True,
            "focus_recommendation": "remain_trusted_simulated_lane",
            "checklist": [
                {"criterion": "coverage", "pass": True},
                {"criterion": "out_of_sample_quality", "pass": True},
            ],
        },
        comparison_report={
            "candidate_evaluation": {"status": "become_trusted_simulated_lane"},
            "comparison": {},
        },
        candidate_focus_report={
            "focus_regime_current": {
                "blocked_reason_counts": {},
                "selected_direction_counts": {},
            },
            "live_simulation": {"overall": {"allowed_trade_count": 6}},
        },
        candidate_timing_report={"current_target_by_snapshot_bucket": []},
        candidate_stability_report={"current_target": {}, "historical_regime": {}},
        before_context={"walk_forward_rows": 27, "trust_status": "weak"},
        after_context={"walk_forward_rows": 40, "trust_status": "trusted"},
    )
    assert report["decision"]["verdict"] == "promote_to_trusted_simulated_lane"
    assert report["recommended_next_step"] == (
        "begin_small_scale_paper_trading_workflow_centered_on_strongest_lanes"
    )
