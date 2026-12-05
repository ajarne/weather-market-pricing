"""Helpers for source-integrity filtering of training data."""

from __future__ import annotations

import pandas as pd

from weather_polymarket_bot.config import AppSettings
from weather_polymarket_bot.domain.enums import ForecastSource


def allowed_forecast_source_values(settings: AppSettings) -> set[str]:
    """Return the persisted forecast-source values that belong to the active source."""

    if settings.forecast_source == ForecastSource.MOCK_GRAPHCAST:
        return {"mock_graphcast"}
    if settings.forecast_source == ForecastSource.LOCAL_FILE:
        return {"local_graphcast_file"}
    if settings.forecast_source == ForecastSource.GRAPHCAST_REPO:
        return {"local_graphcast_file", "graphcast_repo"}
    if settings.forecast_source == ForecastSource.GRAPHCAST_GFS:
        return {
            f"open_meteo_{settings.open_meteo_model}",
            "graphcast_gfs_http",
            # Include standard GFS variants used by historical backfill
            "open_meteo_gfs_seamless",
            "open_meteo_gfs_global",
        }
    if settings.forecast_source == ForecastSource.GENCAST:
        return {"mock_gencast", "gencast"}
    return {settings.forecast_source.value}


def filter_active_forecast_source(
    frame: pd.DataFrame,
    settings: AppSettings,
    *,
    source_column: str = "forecast_source",
) -> pd.DataFrame:
    """Filter a frame down to rows belonging to the active forecast source."""

    if frame.empty or source_column not in frame.columns:
        return frame
    allowed_sources = allowed_forecast_source_values(settings)
    return frame[frame[source_column].isin(allowed_sources)].copy()
