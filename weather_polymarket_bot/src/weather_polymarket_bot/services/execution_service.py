"""Dry-run, paper, and isolated live execution service."""

from __future__ import annotations

from weather_polymarket_bot.config import AppSettings
from weather_polymarket_bot.data.repositories import TradeRepository
from weather_polymarket_bot.domain.enums import ExecutionMode, OrderSide, SignalAction
from weather_polymarket_bot.domain.models import MarketSignal, TradeAudit
from weather_polymarket_bot.integrations.polymarket.clob_client import ClobClient


class ExecutionService:
    """Convert pricing signals into persisted trade audit events."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        trade_repository: TradeRepository,
        clob_client: ClobClient | None = None,
    ) -> None:
        self.settings = settings
        self.trade_repository = trade_repository
        self.clob_client = clob_client

    def execute_signal(self, signal: MarketSignal) -> list[TradeAudit]:
        audits: list[TradeAudit] = []
        mode = ExecutionMode.DRY_RUN if self.settings.dry_run else self.settings.execution_mode
        for outcome in signal.outcomes:
            if outcome.action != SignalAction.BUY or outcome.size_usd <= 0:
                continue
            price = (
                outcome.selected_market_ask_probability
                if outcome.selected_market_ask_probability is not None
                else outcome.market_ask_probability
                or 0.0
            )
            token_id = outcome.selected_token_id or outcome.token_id
            status = "simulated"
            payload = {
                "signal_reasons": outcome.reasons,
                "selected_direction": outcome.selected_direction,
            }
            if mode == ExecutionMode.LIVE:
                if self.clob_client is None:
                    raise RuntimeError("Live mode requires a CLOB client")
                payload = self.clob_client.submit_limit_order(
                    {
                        "market_id": outcome.market_id,
                        "token_id": token_id,
                        "price": price,
                        "size_usd": outcome.size_usd,
                    }
                )
                status = "submitted"
            audit = TradeAudit(
                market_group_id=signal.market_group_id,
                market_id=outcome.market_id,
                token_id=token_id,
                outcome_label=outcome.outcome_label,
                side=OrderSide.BUY,
                mode=mode,
                price=price,
                size_usd=outcome.size_usd,
                status=status,
                rationale=";".join(outcome.reasons) if outcome.reasons else "approved",
                created_at=signal.created_at,
                payload=payload,
            )
            audits.append(self.trade_repository.save_trade(audit))
        return audits
