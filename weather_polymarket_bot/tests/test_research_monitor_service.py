from datetime import UTC, datetime

import pandas as pd

from weather_polymarket_bot.services.research_monitor_service import ResearchMonitorService


def test_research_monitor_service_writes_history_and_summary(tmp_path) -> None:
    service = ResearchMonitorService()
    frame = service.build_monitor_frame(
        rows=[
            {
                "market_group_id": "322390",
                "question": "Highest temperature in Toronto on March 30?",
                "outcome_label": "5°C or below",
                "regime_key": "CYYZ|lt_6h",
                "regime_trust_status": "trusted",
                "displayed_best_bid": 0.20,
                "displayed_best_ask": 0.40,
                "executable_ask": None,
                "spread": None,
                "ask_depth": None,
                "fair_probability": 0.70,
                "bottleneck_category": "no_executable_market",
                "blocked_reason": "no_orderbook",
                "fetch_status": "no_book",
                "pricing_reasons": [],
            }
        ],
        run_timestamp=datetime(2026, 3, 31, 0, 0, tzinfo=UTC),
        interesting_edge_threshold=0.03,
        hybrid_regimes=["KATL|24_48h"],
    )

    report = service.write_artifacts(
        frame=frame,
        report_path=str(tmp_path / "report.json"),
        latest_outcomes_path=str(tmp_path / "latest.csv"),
        history_path=str(tmp_path / "history.csv"),
        history_summary_path=str(tmp_path / "history_summary.json"),
    )

    history = pd.read_csv(tmp_path / "history.csv")
    assert report["status"] == "ok"
    assert report["trusted"]["row_count"] == 1
    assert len(history) == 1
    assert history.iloc[0]["regime_bucket"] == "trusted"
    assert bool(history.iloc[0]["interesting_headline_discrepancy"])
