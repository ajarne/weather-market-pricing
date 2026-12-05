from datetime import date

from weather_polymarket_bot.utils.clock import resolve_target_date


def test_resolve_target_date_today_and_all() -> None:
    resolved = resolve_target_date("today", "Europe/Madrid")
    assert isinstance(resolved, date)
    assert resolve_target_date("all", "Europe/Madrid") is None
    assert resolve_target_date(None, "Europe/Madrid") is None
    assert resolve_target_date("2026-03-29", "Europe/Madrid") == date(2026, 3, 29)
