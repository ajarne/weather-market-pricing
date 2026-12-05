# ruff: noqa: S105

from datetime import datetime

from weather_polymarket_bot.config import AppSettings
from weather_polymarket_bot.domain.models import BucketContract, WeatherMarket
from weather_polymarket_bot.integrations.polymarket.clob_client import ClobClient


def test_build_market_snapshot_records_diagnostics_for_closed_and_missing_books(
    monkeypatch,
) -> None:
    market = WeatherMarket(
        market_group_id="miami-2026-03-29",
        question="Highest temperature in Miami on March 29?",
        contracts=[
            BucketContract(
                market_id="1",
                slug="open",
                title="71F or below",
                question="Q1",
                bucket_label="71F or below",
                token_ids={"Yes": "tok-open"},
                accepting_orders=True,
                closed=False,
            ),
            BucketContract(
                market_id="2",
                slug="closed",
                title="72-73F",
                question="Q2",
                bucket_label="72-73F",
                token_ids={"Yes": "tok-closed"},
                accepting_orders=False,
                closed=True,
            ),
            BucketContract(
                market_id="3",
                slug="missing",
                title="74-75F",
                question="Q3",
                bucket_label="74-75F",
                token_ids={"Yes": "tok-missing"},
                accepting_orders=True,
                closed=False,
            ),
        ],
    )
    client = ClobClient(AppSettings())

    def fake_get_order_book_result(token_id: str):
        if token_id == "tok-open":
            return {
                "fetch_status": "ok",
                "http_status": 200,
                "error": None,
                "payload": {
                    "bids": [{"price": 0.45, "size": 100}],
                    "asks": [{"price": 0.47, "size": 100}],
                    "timestamp": datetime(2026, 3, 29, 12, 0, 0).isoformat(),
                },
            }
        if token_id == "tok-missing":
            return {
                "fetch_status": "no_book",
                "http_status": 404,
                "error": None,
                "payload": None,
            }
        raise AssertionError(f"unexpected token_id {token_id}")

    monkeypatch.setattr(client, "get_order_book_result", fake_get_order_book_result)

    snapshot = client.build_market_snapshot(market)

    assert list(snapshot.books) == ["71F or below"]
    assert snapshot.books["71F or below"].best_bid == 0.45
    assert snapshot.books["71F or below"].best_ask == 0.47
    assert snapshot.diagnostics["71F or below"]["fetch_status"] == "ok"
    assert snapshot.diagnostics["71F or below"]["book_state"] == "two_sided"
    assert snapshot.diagnostics["72-73F"]["fetch_status"] == "contract_inactive"
    assert snapshot.diagnostics["74-75F"]["fetch_status"] == "no_book"
