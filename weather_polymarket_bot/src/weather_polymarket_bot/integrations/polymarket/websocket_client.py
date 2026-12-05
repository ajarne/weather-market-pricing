"""WebSocket client for Polymarket market data streams."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import websockets

from weather_polymarket_bot.config import AppSettings


class PolymarketWebSocketClient:
    """Simple reconnecting market-channel websocket client."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings

    async def stream_market_data(self, asset_ids: list[str]) -> AsyncIterator[dict]:
        """Yield decoded market-channel messages for a set of asset ids."""

        subscribe_payload = {"type": "market", "assets_ids": asset_ids}
        while True:
            async with websockets.connect(self.settings.market_ws_url, ping_interval=None) as websocket:
                await websocket.send(json.dumps(subscribe_payload))
                heartbeat = asyncio.create_task(self._heartbeat(websocket))
                try:
                    async for message in websocket:
                        if isinstance(message, bytes):
                            message = message.decode("utf-8")
                        yield json.loads(message)
                finally:
                    heartbeat.cancel()

    async def _heartbeat(self, websocket: websockets.ClientConnection) -> None:
        while True:
            await websocket.send("PING")
            await asyncio.sleep(15)
