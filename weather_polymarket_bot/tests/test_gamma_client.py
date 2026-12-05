from weather_polymarket_bot.config import AppSettings
from weather_polymarket_bot.integrations.polymarket.gamma_client import (
    GammaClient,
    GammaEventPayload,
    GammaMarketPayload,
)


def test_discovery_builds_grouped_market_from_temperature_event_payload(monkeypatch) -> None:
    client = GammaClient(AppSettings())
    event_payload = GammaEventPayload(
        id="306331",
        slug="highest-temperature-in-miami-on-march-29-2026",
        title="Highest temperature in Miami on March 29?",
        description=(
            "This market will resolve to the temperature range that contains the highest "
            "temperature recorded at the Miami Intl Airport Station in degrees Fahrenheit."
        ),
        resolutionSource="https://www.wunderground.com/history/daily/us/fl/miami/KMIA",
        active=True,
        closed=False,
        eventDate="2026-03-29",
        tags=[{"slug": "temperature"}],
        markets=[
            GammaMarketPayload(
                id="1714860",
                eventId="306331",
                question="Will the highest temperature in Miami be 71F or below on March 29?",
                groupItemTitle="71F or below",
                enableOrderBook=True,
                endDate="2026-03-29T12:00:00Z",
                resolutionDate="2026-03-29T12:05:00Z",
                outcomes=["Yes", "No"],
            ),
            GammaMarketPayload(
                id="1714861",
                eventId="306331",
                question="Will the highest temperature in Miami be between 72-73F on March 29?",
                groupItemTitle="72-73F",
                outcomes=["Yes", "No"],
            ),
            GammaMarketPayload(
                id="1714870",
                eventId="306331",
                question="Will the highest temperature in Miami be 90F or higher on March 29?",
                groupItemTitle="90F or higher",
                outcomes=["Yes", "No"],
            ),
        ],
    )

    monkeypatch.setattr(client, "iter_events", lambda **_: [event_payload])

    markets = client.discover_weather_markets(page_size=100, max_pages=1)

    assert len(markets) == 1
    market = markets[0]
    assert market.market_group_id == "306331"
    assert market.event_id == "306331"
    assert market.slug == "highest-temperature-in-miami-on-march-29-2026"
    assert market.question == "Highest temperature in Miami on March 29?"
    assert market.rules_text is not None
    assert "Miami Intl Airport Station" in market.rules_text
    assert [contract.bucket_label for contract in market.contracts] == [
        "71F or below",
        "72-73F",
        "90F or higher",
    ]
    assert market.contracts[0].enable_order_book is True
    assert market.contracts[0].end_time is not None
    assert market.contracts[0].resolution_time is not None


def test_discovery_filter_rejects_non_bucket_temperature_events() -> None:
    client = GammaClient(AppSettings())

    global_record_event = GammaEventPayload(
        id="2",
        title="Will August 2021 average global temperature be the highest August temperature on record?",
        tags=[{"slug": "temperature"}],
        markets=[
            GammaMarketPayload(
                id="3",
                question="Will August 2021 average global temperature be the highest August temperature on record?",
                outcomes=["Yes", "No"],
            )
        ],
    )
    threshold_event = GammaEventPayload(
        id="4",
        title="Will the high temperature in New York's Central Park be 60F or higher on November 2, 2021?",
        tags=[{"slug": "temperature"}],
        markets=[
            GammaMarketPayload(
                id="5",
                question="Will the high temperature in New York's Central Park be 60F or higher on November 2, 2021?",
                outcomes=["Yes", "No"],
            )
        ],
    )

    assert client._is_target_weather_event(global_record_event, []) is False
    assert client._is_target_weather_event(threshold_event, []) is False


def test_discovery_filters_to_requested_event_date(monkeypatch) -> None:
    client = GammaClient(AppSettings())
    march29 = GammaEventPayload(
        id="1",
        slug="highest-temperature-in-miami-on-march-29-2026",
        title="Highest temperature in Miami on March 29?",
        eventDate="2026-03-29",
        markets=[
            GammaMarketPayload(
                id="11",
                eventId="1",
                question="Will the highest temperature in Miami be 71F or below on March 29?",
                groupItemTitle="71F or below",
                outcomes=["Yes", "No"],
            )
        ],
    )
    april1 = GammaEventPayload(
        id="2",
        slug="highest-temperature-in-miami-on-april-1-2026",
        title="Highest temperature in Miami on April 1?",
        eventDate="2026-04-01",
        markets=[
            GammaMarketPayload(
                id="12",
                eventId="2",
                question="Will the highest temperature in Miami be 75F or below on April 1?",
                groupItemTitle="75F or below",
                outcomes=["Yes", "No"],
            )
        ],
    )

    monkeypatch.setattr(client, "iter_events", lambda **_: [march29, april1])

    markets = client.discover_weather_markets(page_size=100, max_pages=1, event_date="2026-03-29")

    assert [market.market_group_id for market in markets] == ["1"]
