# ruff: noqa: S106

from datetime import UTC, datetime

from weather_polymarket_bot.domain.enums import ExecutionMode, SignalAction
from weather_polymarket_bot.domain.models import (
    BucketContract,
    ContinuousDistribution,
    FeatureSnapshot,
    MarketRules,
    MarketSignal,
    OutcomeSignal,
    Station,
    TemperatureBucket,
    WeatherMarket,
)
from weather_polymarket_bot.services.market_execution_verification_service import (
    MarketExecutionVerificationService,
)


class _StubClobClient:
    def __init__(self, results):
        self.results = results

    def get_order_book_result(self, token_id: str):
        return self.results[token_id]


def _market_signal() -> tuple[WeatherMarket, MarketSignal]:
    market = WeatherMarket(
        market_group_id="322390",
        event_id="322390",
        slug="highest-temperature-in-toronto-on-march-30-2026",
        question="Highest temperature in Toronto on March 30?",
        contracts=[
            BucketContract(
                market_id="1779469",
                slug="highest-temperature-in-toronto-on-march-30-2026-5corbelow",
                title="Will the highest temperature in Toronto be 5°C or below on March 30?",
                question="Will the highest temperature in Toronto be 5°C or below on March 30?",
                bucket_label="5°C or below",
                token_ids={"Yes": "yes-token", "No": "no-token"},
                end_time=datetime(2099, 3, 30, 12, 0, tzinfo=UTC),
            )
        ],
        parsed_rules=MarketRules(
            city="Toronto",
            station=Station(station_code="CYYZ", name="Toronto Pearson"),
            buckets=[
                TemperatureBucket(
                    outcome_name="5°C or below",
                    display_label="5°C or below",
                    upper_bound=5.0,
                )
            ],
        ),
    )
    signal = MarketSignal(
        market_group_id=market.market_group_id,
        question=market.question,
        created_at=datetime(2026, 3, 30, 0, 0, tzinfo=UTC),
        mode=ExecutionMode.PAPER,
        distribution=ContinuousDistribution(mean=5.0, std=1.0),
        fair_probabilities={"5°C or below": 0.70},
        market_probabilities={"5°C or below": None},
        feature_snapshot=FeatureSnapshot(
            market_group_id=market.market_group_id,
            station_code="CYYZ",
            target_date=datetime(2026, 3, 30, tzinfo=UTC).date(),
            init_time=datetime(2026, 3, 29, 12, 0, tzinfo=UTC),
            features={},
        ),
        outcomes=[
            OutcomeSignal(
                outcome_label="5°C or below",
                market_id="1779469",
                token_id="yes-token",
                fair_probability=0.70,
                action=SignalAction.SKIP,
            )
        ],
        metadata={
            "selected_model_variant": "baseline_gbr",
            "selection_reason": "baseline_default",
            "station_trust_status": "trusted",
            "regime_trust_status": "trusted",
        },
    )
    return market, signal


def test_market_execution_verification_detects_headline_only_market() -> None:
    market, signal = _market_signal()
    fresh_event = {
        "id": "322390",
        "slug": market.slug,
        "active": True,
        "closed": False,
        "endDate": "2026-03-30T12:00:00Z",
        "markets": [
            {
                "id": "1779469",
                "active": True,
                "closed": False,
                "acceptingOrders": True,
                "bestBid": "0.20",
                "bestAsk": "0.40",
                "outcomes": ["Yes", "No"],
                "clobTokenIds": ["yes-token", "no-token"],
            }
        ],
    }
    service = MarketExecutionVerificationService(
        clob_client=_StubClobClient(
            {
                "yes-token": {
                    "fetch_status": "no_book",
                    "http_status": 404,
                    "payload": None,
                    "error": None,
                },
                "no-token": {
                    "fetch_status": "no_book",
                    "http_status": 404,
                    "payload": None,
                    "error": None,
                },
            }
        )
    )

    rows = service.build_rows(
        market=market,
        signal=signal,
        fresh_event=fresh_event,
        sample_type="trusted_scope",
        sample_outcomes_per_market=1,
    )
    frame = service.enrich_decision_bottlenecks(
        service.build_report(rows=rows)[1]
    )

    assert len(rows) == 1
    assert rows[0]["mapping_status"] == "verified_yes_no_mapping"
    assert rows[0]["tradability_reason"] == "headline_only_no_executable_orderbook"
    assert frame.iloc[0]["decision_bottleneck"] == "edge_exists_but_no_executable_orderbook"


def test_market_execution_verification_detects_inactive_contract() -> None:
    market, signal = _market_signal()
    fresh_event = {
        "id": "322390",
        "slug": market.slug,
        "active": True,
        "closed": True,
        "endDate": "2026-03-30T12:00:00Z",
        "markets": [
            {
                "id": "1779469",
                "active": True,
                "closed": True,
                "acceptingOrders": False,
                "bestBid": "0.20",
                "bestAsk": "0.40",
                "outcomes": ["Yes", "No"],
                "clobTokenIds": ["yes-token", "no-token"],
            }
        ],
    }
    service = MarketExecutionVerificationService(
        clob_client=_StubClobClient(
            {
                "yes-token": {
                    "fetch_status": "no_book",
                    "http_status": 404,
                    "payload": None,
                    "error": None,
                },
                "no-token": {
                    "fetch_status": "no_book",
                    "http_status": 404,
                    "payload": None,
                    "error": None,
                },
            }
        )
    )

    rows = service.build_rows(
        market=market,
        signal=signal,
        fresh_event=fresh_event,
        sample_type="trusted_scope",
        sample_outcomes_per_market=1,
    )
    frame = service.enrich_decision_bottlenecks(
        service.build_report(rows=rows)[1]
    )

    assert rows[0]["tradability_reason"] == "contract_inactive"
    assert frame.iloc[0]["decision_bottleneck"] == "inactive_resolved_stale"
