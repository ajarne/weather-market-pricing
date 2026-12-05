"""ASGI entrypoint."""

from __future__ import annotations

from weather_polymarket_bot.api.app import create_app

app = create_app()
