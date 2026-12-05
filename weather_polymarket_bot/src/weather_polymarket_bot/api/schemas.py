"""FastAPI request/response schemas."""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, Field


class MarketSummary(BaseModel):
    market_group_id: str
    slug: str | None = None
    question: str
    city: str | None = None
    target_date: date | None = None
    status: str
    active: bool
    closed: bool


class PaperTradeRunRequest(BaseModel):
    iterations: int = Field(default=1, ge=1, le=100)
    sleep_seconds: float = Field(default=0.0, ge=0.0, le=3600.0)


class PaperTradeRunResponse(BaseModel):
    signals_generated: int
    trades_executed: int
    trade_ids: list[str]


class HealthResponse(BaseModel):
    database_ok: bool
    forecast_source: str
    execution_mode: str
    markets_tracked: int
    latest_signal_at: datetime | None = None
    details: dict[str, object]
