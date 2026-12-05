from datetime import UTC

from weather_polymarket_bot.integrations.polymarket.orderbook import parse_timestamp


def test_parse_timestamp_handles_epoch_milliseconds() -> None:
    parsed = parse_timestamp(1711742400000)
    assert parsed is not None
    assert parsed.tzinfo == UTC
    assert parsed.year == 2024
