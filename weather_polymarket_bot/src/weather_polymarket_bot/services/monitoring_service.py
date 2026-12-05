"""Simple monitoring/health service."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from weather_polymarket_bot.config import AppSettings
from weather_polymarket_bot.data.db import MarketTable, SignalTable
from weather_polymarket_bot.domain.models import HealthStatus


class MonitoringService:
    """Expose lightweight service health information."""

    def __init__(self, *, session: Session, settings: AppSettings) -> None:
        self.session = session
        self.settings = settings

    def health(self) -> HealthStatus:
        market_count = int(self.session.scalar(select(func.count()).select_from(MarketTable)) or 0)
        latest_signal_row = self.session.execute(
            select(SignalTable).order_by(SignalTable.created_at.desc()).limit(1)
        ).scalars().first()
        return HealthStatus(
            database_ok=True,
            forecast_source=self.settings.forecast_source.value,
            execution_mode=self.settings.execution_mode,
            markets_tracked=market_count,
            latest_signal_at=None if latest_signal_row is None else latest_signal_row.created_at,
            details={"database_url": self.settings.database_url},
        )
