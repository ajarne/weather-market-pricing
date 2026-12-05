from datetime import UTC, datetime

from weather_polymarket_bot.domain.enums import ExecutionMode
from weather_polymarket_bot.domain.models import (
    ContinuousDistribution,
    FeatureSnapshot,
    MarketSignal,
)
from weather_polymarket_bot.services.regime_focus_analysis_service import (
    RegimeFocusAnalysisService,
)


def _signal(*, station_code: str, city: str, lead_time_hours: float) -> MarketSignal:
    return MarketSignal(
        market_group_id=f"{station_code}-market",
        question=f"Highest temperature in {city}?",
        created_at=datetime(2026, 4, 1, 6, 0, tzinfo=UTC),
        mode=ExecutionMode.PAPER,
        distribution=ContinuousDistribution(mean=20.0, std=1.0),
        fair_probabilities={},
        market_probabilities={},
        feature_snapshot=FeatureSnapshot(
            market_group_id=f"{station_code}-market",
            station_code=station_code,
            target_date=datetime(2026, 4, 1, 0, 0, tzinfo=UTC).date(),
            init_time=datetime(2026, 3, 31, 0, 0, tzinfo=UTC),
            features={"lead_time_hours": lead_time_hours},
            metadata={
                "city": city,
                "station_timezone": "Asia/Tokyo"
                if station_code == "RJTT"
                else "Europe/Istanbul",
            },
        ),
        outcomes=[],
        metadata={
            "regime_key": f"{station_code}|24_48h"
            if station_code == "RJTT"
            else f"{station_code}|12_24h"
        },
    )


def test_regime_focus_analysis_summarizes_focus_and_monitor_regimes(tmp_path) -> None:
    service = RegimeFocusAnalysisService()
    run_timestamp = datetime(2026, 4, 1, 0, 0, tzinfo=UTC)
    decisions = [
        {
            "market_group_id": "RJTT-market",
            "question": "Highest temperature in Tokyo?",
            "station_code": "RJTT",
            "city": "Tokyo",
            "target_date": "2026-04-01",
            "regime_key": "RJTT|24_48h",
            "outcome_label": "20C",
            "selected_direction": "buy_yes",
            "selected_net_ev": 0.12,
            "selected_side_executable": True,
            "trade_allowed": True,
            "blocked_reason": None,
            "selected_relative_edge": 0.25,
        },
        {
            "market_group_id": "LTAC-market",
            "question": "Highest temperature in Ankara?",
            "station_code": "LTAC",
            "city": "Ankara",
            "target_date": "2026-04-01",
            "regime_key": "LTAC|12_24h",
            "outcome_label": "17C",
            "selected_direction": "buy_yes",
            "selected_net_ev": 0.09,
            "selected_side_executable": True,
            "trade_allowed": False,
            "blocked_reason": "covered_low_confidence_quality_limited",
            "selected_relative_edge": 0.30,
        },
    ]
    report, relevant, timing_frame, opportunity_frame = service.build_report(
        run_timestamp=run_timestamp,
        focus_regime="RJTT|24_48h",
        monitor_regimes=["LTAC|12_24h"],
        signals=[
            _signal(station_code="RJTT", city="Tokyo", lead_time_hours=30.0),
            _signal(station_code="LTAC", city="Ankara", lead_time_hours=18.0),
        ],
        decisions=decisions,
        live_summary={"allowed_trade_count": 1},
        backtest_summary={"simulation_summary": {"performance_by_regime": []}},
        monitor_report={"status": "ok"},
        market_lookup={},
        regime_context={"trust_status": "trusted"},
        historical_focus_context={
            "RJTT|24_48h": {"delta": {"rows_change": 10}},
            "LTAC|12_24h": {"delta": {"rows_change": 5}},
        },
        timing_history_path=str(tmp_path / "timing_history.csv"),
        opportunity_history_path=str(tmp_path / "opportunities.csv"),
    )

    assert report["focus_regime_current"]["allowed_trade_count"] == 1
    assert report["focus_regime_current"]["current_timing"]["regime_key"] == "RJTT|24_48h"
    assert (
        report["focus_regime_current"]["current_timing"]["evaluation_snapshot_bucket"]
        == "later_morning"
    )
    assert report["monitor_regime_current"][0]["regime_key"] == "LTAC|12_24h"
    assert (
        report["recommendation"]["focus_regime_recommendation"]
        == "remain_trusted_simulated_lane"
    )
    assert not relevant.empty
    assert not timing_frame.empty
    assert not opportunity_frame.empty
