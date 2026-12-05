from datetime import UTC, datetime

from weather_polymarket_bot.config import AppSettings
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import TradeRepository
from weather_polymarket_bot.domain.enums import ExecutionMode, OrderSide
from weather_polymarket_bot.domain.models import TradeAudit


def test_trade_repository_persists_datetime_fields(tmp_path) -> None:
    settings = AppSettings(
        database_url=f"sqlite:///{tmp_path / 'trades.db'}",
        debug=False,
    )
    init_db(settings)
    created_at = datetime(2026, 4, 1, 8, 30, tzinfo=UTC)
    trade = TradeAudit(
        market_group_id="group-1",
        market_id="market-1",
        token_id="token-1",
        outcome_label="20C",
        side=OrderSide.BUY,
        mode=ExecutionMode.PAPER,
        price=0.22,
        size_usd=15.0,
        status="simulated",
        rationale="trusted_regime_approved",
        created_at=created_at,
        payload={"selected_direction": "buy_yes"},
    )

    with session_scope(settings) as session:
        repository = TradeRepository(session)
        repository.save_trade(trade)

    with session_scope(settings) as session:
        repository = TradeRepository(session)
        persisted = repository.list_trades(limit=1)

    assert len(persisted) == 1
    assert persisted[0].created_at.replace(tzinfo=UTC) == created_at
    assert persisted[0].mode == ExecutionMode.PAPER
    assert persisted[0].side == OrderSide.BUY
