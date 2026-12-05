from datetime import UTC, datetime

from weather_polymarket_bot.domain.enums import ExecutionMode, SignalAction
from weather_polymarket_bot.domain.models import (
    ContinuousDistribution,
    FeatureSnapshot,
    MarketSignal,
    OutcomeSignal,
)
from weather_polymarket_bot.services.regime_expansion_template_service import (
    RegimeExpansionTemplateService,
)


class _DummySimulationService:
    def evaluate_signal(self, signal: MarketSignal) -> list[dict]:
        if signal.feature_snapshot.station_code == "RJTT":
            if signal.created_at.hour == 16:
                return [
                    {
                        "market_group_id": signal.market_group_id,
                        "question": signal.question,
                        "station_code": "RJTT",
                        "city": "Tokyo",
                        "target_date": "2026-04-01",
                        "regime_key": "RJTT|24_48h",
                        "outcome_label": "18C",
                        "selected_direction": "buy_yes",
                        "selected_net_ev": 0.12,
                        "selected_relative_edge": 0.40,
                        "selected_side_executable": True,
                        "trade_allowed": True,
                        "blocked_reason": None,
                    }
                ]
            return [
                {
                    "market_group_id": signal.market_group_id,
                    "question": signal.question,
                    "station_code": "RJTT",
                    "city": "Tokyo",
                    "target_date": "2026-04-01",
                    "regime_key": "RJTT|24_48h",
                    "outcome_label": "18C",
                    "selected_direction": "buy_yes",
                    "selected_net_ev": 0.10,
                    "selected_relative_edge": 0.25,
                    "selected_side_executable": True,
                    "trade_allowed": True,
                    "blocked_reason": None,
                }
            ]
        return [
            {
                "market_group_id": signal.market_group_id,
                "question": signal.question,
                "station_code": signal.feature_snapshot.station_code,
                "city": signal.feature_snapshot.metadata["city"],
                "target_date": "2026-04-01",
                "regime_key": f"{signal.feature_snapshot.station_code}|24_48h",
                "outcome_label": "20C",
                "selected_direction": "buy_yes",
                "selected_net_ev": 0.08,
                "selected_relative_edge": 0.18,
                "selected_side_executable": True,
                "trade_allowed": False,
                "blocked_reason": "station_not_trusted",
            }
        ]


def _signal(
    *,
    market_group_id: str,
    station_code: str,
    city: str,
    created_at: datetime,
    target_date: str = "2026-04-01",
    timezone_name: str = "Asia/Tokyo",
    lead_time_hours: float = 30.0,
    eliminated_labels: set[str] | None = None,
) -> MarketSignal:
    eliminated = eliminated_labels or set()
    outcomes = [
        OutcomeSignal(
            outcome_label="17C",
            market_id=f"{market_group_id}-17",
            token_id="tok-17",  # noqa: S106
            fair_probability=0.25,
            action=SignalAction.SKIP,
            reasons=["eliminated_by_observation"] if "17C" in eliminated else [],
        ),
        OutcomeSignal(
            outcome_label="18C",
            market_id=f"{market_group_id}-18",
            token_id="tok-18",  # noqa: S106
            fair_probability=0.35,
            action=SignalAction.BUY,
        ),
        OutcomeSignal(
            outcome_label="19C",
            market_id=f"{market_group_id}-19",
            token_id="tok-19",  # noqa: S106
            fair_probability=0.40,
            action=SignalAction.SKIP,
        ),
    ]
    return MarketSignal(
        market_group_id=market_group_id,
        question=f"Highest temperature in {city}?",
        created_at=created_at,
        mode=ExecutionMode.PAPER,
        distribution=ContinuousDistribution(mean=18.5, std=1.0),
        fair_probabilities={},
        market_probabilities={},
        feature_snapshot=FeatureSnapshot(
            market_group_id=market_group_id,
            station_code=station_code,
            target_date=datetime.fromisoformat(f"{target_date}T00:00:00+00:00").date(),
            init_time=datetime(2026, 3, 31, 0, 0, tzinfo=UTC),
            features={"lead_time_hours": lead_time_hours},
            metadata={"city": city, "station_timezone": timezone_name},
        ),
        outcomes=outcomes,
        metadata={},
    )


def test_build_focus_history_frames_tracks_snapshot_buckets_and_recurring_outcomes() -> None:
    service = RegimeExpansionTemplateService()
    simulation_service = _DummySimulationService()
    signals = [
        _signal(
            market_group_id="rjtt-prior",
            station_code="RJTT",
            city="Tokyo",
            created_at=datetime(2026, 3, 31, 5, 0, tzinfo=UTC),
        ),
        _signal(
            market_group_id="rjtt-early",
            station_code="RJTT",
            city="Tokyo",
            created_at=datetime(2026, 3, 31, 16, 0, tzinfo=UTC),
        ),
        _signal(
            market_group_id="rjtt-later",
            station_code="RJTT",
            city="Tokyo",
            created_at=datetime(2026, 3, 31, 22, 0, tzinfo=UTC),
            eliminated_labels={"17C"},
        ),
    ]

    snapshots_frame, opportunities_frame = service.build_focus_history_frames(
        focus_regime="RJTT|24_48h",
        signal_history=signals,
        simulation_service=simulation_service,
    )

    assert set(snapshots_frame["evaluation_snapshot_bucket"]) == {
        "prior_day",
        "early_morning",
        "later_morning",
    }

    timing_report = service.build_timing_report(
        focus_regime="RJTT|24_48h",
        snapshots_frame=snapshots_frame,
        opportunities_frame=opportunities_frame,
    )
    assert timing_report["history_coverage"]["snapshot_count"] == 3
    assert timing_report["earliest_vs_latest_delta"]["material_gain"] is True

    stability_report = service.build_stability_report(
        focus_regime="RJTT|24_48h",
        snapshots_frame=snapshots_frame,
        opportunities_frame=opportunities_frame,
    )
    recurring = stability_report["current_target"]["recurring_outcomes"]
    assert recurring[0]["outcome_label"] == "18C"
    assert recurring[0]["snapshot_count"] == 3


def test_build_candidate_ranking_excludes_focus_and_zero_history() -> None:
    service = RegimeExpansionTemplateService()
    current_signals = [
        _signal(
            market_group_id="rjtt-current",
            station_code="RJTT",
            city="Tokyo",
            created_at=datetime(2026, 4, 1, 0, 0, tzinfo=UTC),
        ),
        _signal(
            market_group_id="cyyz-current",
            station_code="CYYZ",
            city="Toronto",
            created_at=datetime(2026, 4, 1, 0, 0, tzinfo=UTC),
            timezone_name="America/Toronto",
        ),
        _signal(
            market_group_id="ltac-current",
            station_code="LTAC",
            city="Ankara",
            created_at=datetime(2026, 4, 1, 0, 0, tzinfo=UTC),
            timezone_name="Europe/Istanbul",
            lead_time_hours=18.0,
        ),
    ]
    current_decisions = [
        {
            "regime_key": "RJTT|24_48h",
            "station_code": "RJTT",
            "city": "Tokyo",
            "station_row_count": 281,
            "station_unique_dates": 24,
            "regime_row_count": 94,
            "regime_unique_dates": 12,
            "regime_trust_status": "trusted",
            "model_confidence_flag": "high",
            "trust_limitation_class": "trusted",
            "trust_failure_reason": "",
            "selected_net_ev": 0.12,
            "selected_side_executable": True,
            "trade_allowed": True,
            "blocked_reason": None,
        },
        {
            "regime_key": "LTAC|12_24h",
            "station_code": "LTAC",
            "city": "Ankara",
            "station_row_count": 292,
            "station_unique_dates": 18,
            "regime_row_count": 48,
            "regime_unique_dates": 9,
            "regime_trust_status": "weak",
            "model_confidence_flag": "medium",
            "trust_limitation_class": "quality_limited",
            "trust_failure_reason": "high_rmse",
            "selected_net_ev": 0.07,
            "selected_side_executable": True,
            "trade_allowed": False,
            "blocked_reason": "covered_low_confidence_quality_limited",
        },
        {
            "regime_key": "CYYZ|24_48h",
            "station_code": "CYYZ",
            "city": "Toronto",
            "station_row_count": 0,
            "station_unique_dates": 0,
            "regime_row_count": 0,
            "regime_unique_dates": 0,
            "regime_trust_status": "weak",
            "model_confidence_flag": "low",
            "trust_limitation_class": "low_coverage_limited",
            "trust_failure_reason": "low_coverage",
            "selected_net_ev": 0.11,
            "selected_side_executable": True,
            "trade_allowed": False,
            "blocked_reason": "unseen_station",
        },
    ]

    report, ranking_frame = service.build_candidate_ranking(
        current_signals=current_signals,
        current_decisions=current_decisions,
        focus_regime="RJTT|24_48h",
        exclude_station_codes=["RJTT"],
    )

    assert report["status"] == "ok"
    assert ranking_frame.shape[0] == 1
    assert ranking_frame.iloc[0]["regime_key"] == "LTAC|12_24h"
    assert ranking_frame.iloc[0]["promotion_category"] == "quality_limited_monitor"
