"""FastAPI routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from weather_polymarket_bot.api.schemas import (
    HealthResponse,
    MarketSummary,
    PaperTradeRunRequest,
    PaperTradeRunResponse,
)
from weather_polymarket_bot.data.db import session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    MarketRepository,
    SignalRepository,
    TradeRepository,
)
from weather_polymarket_bot.integrations.polymarket.clob_client import ClobClient
from weather_polymarket_bot.pipelines.execute_trades import run as execute_trades_run
from weather_polymarket_bot.services.market_scope import filter_markets_in_scope, market_is_in_scope
from weather_polymarket_bot.services.monitoring_service import MonitoringService

router = APIRouter()


@router.get("/markets", response_model=list[MarketSummary])
def list_markets(request: Request) -> list[MarketSummary]:
    settings = request.app.state.settings
    runtime_config = request.app.state.runtime_config
    with session_scope(settings) as session:
        markets = filter_markets_in_scope(
            MarketRepository(session).list_markets(),
            runtime_config.discovery.target_date,
            settings.default_timezone,
        )
        return [
            MarketSummary(
                market_group_id=market.market_group_id,
                slug=market.slug,
                question=market.question,
                city=market.city,
                target_date=market.target_date,
                status=market.status.value,
                active=market_is_in_scope(
                    market,
                    runtime_config.discovery.target_date,
                    settings.default_timezone,
                ),
                closed=market.closed,
            )
            for market in markets
        ]


@router.get("/markets/{market_id}")
def get_market(market_id: str, request: Request):
    settings = request.app.state.settings
    with session_scope(settings) as session:
        market = MarketRepository(session).get_market(market_id)
        if market is None:
            raise HTTPException(status_code=404, detail="Market not found")
        return market


@router.get("/forecasts/{market_id}")
def get_forecast(market_id: str, request: Request):
    settings = request.app.state.settings
    with session_scope(settings) as session:
        forecast = ForecastRepository(session).latest_forecast(market_id)
        if forecast is None:
            raise HTTPException(status_code=404, detail="Forecast not found")
        return forecast


@router.get("/prices/{market_id}")
def get_price_signal(market_id: str, request: Request):
    settings = request.app.state.settings
    with session_scope(settings) as session:
        signal = SignalRepository(session).latest_signal(market_id)
        if signal is None:
            raise HTTPException(status_code=404, detail="Signal not found")
        return signal


@router.get("/signals")
def list_signals(request: Request):
    settings = request.app.state.settings
    with session_scope(settings) as session:
        return SignalRepository(session).list_signals()


@router.post("/paper-trade/run", response_model=PaperTradeRunResponse)
def run_paper_trade(request_body: PaperTradeRunRequest, request: Request) -> PaperTradeRunResponse:
    settings = request.app.state.settings
    runtime_config = request.app.state.runtime_config
    signals = execute_trades_run(
        settings,
        runtime_config,
        iterations=request_body.iterations,
        sleep_seconds=request_body.sleep_seconds,
    )
    return PaperTradeRunResponse(
        signals_generated=len(signals),
        trades_executed=len(signals),
        trade_ids=[str(index) for index, _ in enumerate(signals)],
    )


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    with session_scope(settings) as session:
        status = MonitoringService(session=session, settings=settings).health()
        return HealthResponse(
            database_ok=status.database_ok,
            forecast_source=status.forecast_source,
            execution_mode=status.execution_mode.value,
            markets_tracked=status.markets_tracked,
            latest_signal_at=status.latest_signal_at,
            details=status.details,
        )
