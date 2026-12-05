"""Extract model-ready features from GraphCast forecast runs."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import numpy as np

from weather_polymarket_bot.domain.models import (
    FeatureSnapshot,
    ForecastPoint,
    ForecastRun,
    Station,
)


class GraphCastFeatureExtractor:
    """Convert raw forecast grid data into engineered features for calibration."""

    def build_feature_snapshot(
        self,
        *,
        market_group_id: str,
        station: Station,
        target_date: date,
        forecast_run: ForecastRun,
        previous_forecast_run: ForecastRun | None = None,
        recent_observations: list[Any] | None = None,
    ) -> FeatureSnapshot:
        points = forecast_run.forecast_points
        if not points:
            return self._empty_snapshot(
                market_group_id, station, target_date, forecast_run
            )

        temps = [p.temperature_c for p in points]
        forecast_max = float(max(temps))
        forecast_min = float(min(temps))
        forecast_mean = float(np.mean(temps))
        forecast_first = temps[0]
        forecast_last = temps[-1]
        diurnal_spread = forecast_max - forecast_min

        # Find peak hour.
        peak_idx = int(np.argmax(temps))
        peak_hour = float(points[peak_idx].valid_time.hour)

        # Local gradient: temperature change rate near peak.
        local_gradient = 0.0
        if len(temps) >= 3 and peak_idx > 0 and peak_idx < len(temps) - 1:
            local_gradient = (temps[peak_idx] - temps[peak_idx - 1]) - (
                temps[peak_idx] - temps[peak_idx + 1]
            )

        # Peak minus mean (how spiky the daily curve is).
        peak_minus_mean = forecast_max - forecast_mean

        # Neighboring grid point statistics.
        neighbor_temps_flat = [
            t for p in points for t in p.neighboring_temperatures_c
        ]
        neighbor_spread = (
            float(max(neighbor_temps_flat) - min(neighbor_temps_flat))
            if neighbor_temps_flat
            else 0.0
        )

        # Lead time.
        lead_time_hours = forecast_run.lead_time_hours

        # Recent observations for gap features.
        recent_obs_last_c = 0.0
        recent_obs_mean_c = 0.0
        if recent_observations:
            recent_temps = []
            for obs in recent_observations:
                if hasattr(obs, "max_temperature") and obs.max_temperature is not None:
                    recent_temps.append(float(obs.max_temperature))
            if recent_temps:
                recent_obs_last_c = recent_temps[-1]
                recent_obs_mean_c = float(np.mean(recent_temps[-3:])) if len(recent_temps) >= 3 else float(np.mean(recent_temps))

        features: dict[str, float] = {
            "forecast_max_temp_c": forecast_max,
            "forecast_min_temp_c": forecast_min,
            "forecast_mean_temp_c": forecast_mean,
            "forecast_first_temp_c": forecast_first,
            "forecast_last_temp_c": forecast_last,
            "diurnal_spread_c": diurnal_spread,
            "peak_hour_local": peak_hour,
            "local_gradient_c": local_gradient,
            "peak_minus_mean_c": peak_minus_mean,
            "neighbor_spread_c": neighbor_spread,
            "lead_time_hours": lead_time_hours,
            "month": float(target_date.month),
            "recent_obs_last_c": recent_obs_last_c,
            "recent_obs_3day_mean_c": recent_obs_mean_c,
        }

        return FeatureSnapshot(
            market_group_id=market_group_id,
            station_code=station.station_code,
            target_date=target_date,
            init_time=forecast_run.init_time,
            features=features,
            metadata={
                "source_model": forecast_run.source_model,
                "grid_resolution_deg": forecast_run.grid_resolution_deg,
                "forecast_point_count": len(points),
                "neighbor_point_count": len(neighbor_temps_flat),
            },
        )

    @staticmethod
    def _empty_snapshot(
        market_group_id: str,
        station: Station,
        target_date: date,
        forecast_run: ForecastRun,
    ) -> FeatureSnapshot:
        return FeatureSnapshot(
            market_group_id=market_group_id,
            station_code=station.station_code,
            target_date=target_date,
            init_time=forecast_run.init_time,
            features={
                "forecast_max_temp_c": 0.0,
                "lead_time_hours": forecast_run.lead_time_hours,
                "month": float(target_date.month),
            },
            metadata={"source_model": forecast_run.source_model, "empty_forecast": True},
        )
