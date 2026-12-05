"""FastAPI application factory."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from weather_polymarket_bot.api.dashboard_routes import dashboard_router
from weather_polymarket_bot.api.routes import router
from weather_polymarket_bot.config import AppSettings, RuntimeConfig, get_settings, load_runtime_config
from weather_polymarket_bot.data.db import init_db
from weather_polymarket_bot.utils.logging import configure_logging


def create_app(
    settings: AppSettings | None = None,
    runtime_config: RuntimeConfig | None = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    app_runtime_config = runtime_config or load_runtime_config()
    configure_logging(app_settings.log_level)
    init_db(app_settings)
    app = FastAPI(title="Weather Polymarket Bot")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5174", "http://127.0.0.1:5174"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = app_settings
    app.state.runtime_config = app_runtime_config
    app.include_router(router)
    app.include_router(dashboard_router)
    return app
