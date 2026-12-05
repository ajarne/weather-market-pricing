"""Bias-aware and warm-day-focused features for deterministic calibration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import floor
from typing import Any

import airportsdata
import numpy as np
import pandas as pd

from weather_polymarket_bot.integrations.graphcast.station_mapper import KNOWN_STATIONS

AIRPORT_METADATA = airportsdata.load()


@dataclass
class CalibrationFeatureBuilder:
    """Build derived features and historical lookups for calibration."""

    min_station_count: int = 4
    min_station_lead_count: int = 3
    min_station_month_count: int = 3
    min_station_lead_month_count: int = 2
    min_forecast_bin_count: int = 4
    min_station_climo_count: int = 4
    min_station_month_climo_count: int = 3
    global_bias_c: float = 0.0
    global_abs_error_c: float = 1.5
    global_forecast_climo_c: float = 0.0
    global_realized_climo_c: float = 0.0
    lookup_bias: dict[str, dict[tuple[Any, ...], float]] = field(default_factory=dict)
    lookup_abs_error: dict[str, dict[tuple[Any, ...], float]] = field(default_factory=dict)
    lookup_counts: dict[str, dict[tuple[Any, ...], int]] = field(default_factory=dict)
    lookup_forecast_climo: dict[str, dict[tuple[Any, ...], float]] = field(default_factory=dict)
    lookup_realized_climo: dict[str, dict[tuple[Any, ...], float]] = field(default_factory=dict)
    station_metadata_cache: dict[str, dict[str, Any]] = field(default_factory=dict)

    ADDED_FEATURE_COLUMNS: tuple[str, ...] = (
        "forecast_max_temp_bin",
        "forecast_max_minus_recent_last_c",
        "forecast_max_minus_recent_mean_c",
        "forecast_mean_minus_recent_mean_c",
        "forecast_max_minus_first_c",
        "forecast_max_minus_last_c",
        "forecast_last_minus_first_c",
        "path_asymmetry_c",
        "lead_time_x_diurnal_spread",
        "lead_time_x_local_gradient",
        "peak_hour_offset_from_15",
        "lead_time_x_peak_hour_offset",
        "season_phase_sin",
        "season_phase_cos",
        "station_lat",
        "station_lon",
        "station_abs_lat",
        "station_elevation_m",
        "station_longitude_sin",
        "station_longitude_cos",
        "station_country",
        "station_subd",
        "station_region_group",
        "station_climate_band",
        "station_us_flag",
        "station_northern_hemisphere_flag",
        "station_climo_forecast_max_c",
        "station_month_climo_forecast_max_c",
        "station_climo_realized_max_c",
        "station_month_climo_realized_max_c",
        "station_climo_uplift_c",
        "station_month_climo_uplift_c",
        "forecast_vs_station_climo_c",
        "forecast_vs_station_month_climo_c",
        "forecast_vs_station_realized_climo_c",
        "warm_day_score",
        "warm_day_band",
        "warm_day_anomaly_c",
        "warm_station_month_uplift_interaction",
        "warm_season_interaction",
        "warm_diurnal_interaction",
        "warm_gradient_interaction",
        "warm_recent_gap_interaction",
        "warm_lat_interaction",
        "warm_elevation_interaction",
        "warm_peak_loading_interaction",
        "warm_path_asymmetry_interaction",
        "warm_positive_recent_gap_c",
        "warm_positive_gradient_c",
        "peak_loading_ratio",
        "station_heat_risk_score",
        "warm_us_subtropical_flag",
        "historical_station_bias_c",
        "historical_station_lead_bias_c",
        "historical_station_month_bias_c",
        "historical_station_lead_month_bias_c",
        "historical_lead_forecast_bin_bias_c",
        "historical_station_abs_error_c",
        "historical_station_lead_abs_error_c",
        "historical_bias_c",
        "historical_bias_abs_error_c",
        "historical_bias_lookup_level_rank",
        "forecast_max_bias_adjusted_c",
        "recent_obs_gap_c",
        "warm_uplift_proxy_c",
    )

    def fit(
        self,
        frame: pd.DataFrame,
        *,
        target_column: str,
    ) -> CalibrationFeatureBuilder:
        working = self._coerce_frame(frame)
        if target_column not in working.columns or "forecast_max_temp_c" not in working.columns:
            self._reset()
            return self

        working = working[working[target_column].notna()].copy()
        if working.empty:
            self._reset()
            return self

        working["forecast_error_c"] = (
            pd.to_numeric(working[target_column], errors="coerce")
            - pd.to_numeric(working["forecast_max_temp_c"], errors="coerce")
        )
        working["forecast_abs_error_c"] = working["forecast_error_c"].abs()
        working["forecast_max_temp_bin"] = working["forecast_max_temp_c"].map(
            self._forecast_bin
        )
        working = working.dropna(subset=["forecast_error_c", "forecast_max_temp_bin"])
        if working.empty:
            self._reset()
            return self

        self.global_bias_c = float(working["forecast_error_c"].mean())
        self.global_abs_error_c = float(max(0.75, working["forecast_abs_error_c"].mean()))
        self.global_forecast_climo_c = float(
            pd.to_numeric(working["forecast_max_temp_c"], errors="coerce").mean()
        )
        self.global_realized_climo_c = float(
            pd.to_numeric(working[target_column], errors="coerce").mean()
        )
        self.station_metadata_cache = {}

        bias_group_specs = {
            "station": ("station_code",),
            "station_lead": ("station_code", "lead_time_bucket"),
            "station_month": ("station_code", "month"),
            "station_lead_month": ("station_code", "lead_time_bucket", "month"),
            "lead_forecast_bin": ("lead_time_bucket", "forecast_max_temp_bin"),
        }
        min_counts = {
            "station": self.min_station_count,
            "station_lead": self.min_station_lead_count,
            "station_month": self.min_station_month_count,
            "station_lead_month": self.min_station_lead_month_count,
            "lead_forecast_bin": self.min_forecast_bin_count,
        }

        self.lookup_bias = {}
        self.lookup_abs_error = {}
        self.lookup_counts = {}
        for name, columns in bias_group_specs.items():
            self._build_error_lookup(
                working,
                columns=columns,
                min_count=min_counts[name],
                name=name,
            )

        climo_group_specs = {
            "station": ("station_code",),
            "station_month": ("station_code", "month"),
        }
        climo_min_counts = {
            "station": self.min_station_climo_count,
            "station_month": self.min_station_month_climo_count,
        }
        self.lookup_forecast_climo = {}
        self.lookup_realized_climo = {}
        for name, columns in climo_group_specs.items():
            self._build_climo_lookup(
                working,
                columns=columns,
                min_count=climo_min_counts[name],
                target_column=target_column,
                name=name,
            )
        return self

    def transform_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        working = self._coerce_frame(frame).copy()
        if working.empty:
            return working
        rows = [self.transform_row(row) for row in working.to_dict(orient="records")]
        return pd.DataFrame.from_records(rows)

    def transform_row(self, row: Mapping[str, Any]) -> dict[str, Any]:
        working = self._coerce_mapping(row)
        forecast_max = self._float_value(working.get("forecast_max_temp_c"))
        forecast_mean = self._float_value(working.get("forecast_mean_temp_c"))
        forecast_first = self._float_value(working.get("forecast_first_temp_c"))
        forecast_last = self._float_value(working.get("forecast_last_temp_c"))
        peak_minus_mean = self._float_value(working.get("peak_minus_mean_c"))
        recent_last = self._float_value(working.get("recent_obs_last_c"))
        recent_mean = self._float_value(working.get("recent_obs_3day_mean_c"))
        diurnal_spread = self._float_value(working.get("diurnal_spread_c"))
        local_gradient = self._float_value(working.get("local_gradient_c"))
        peak_hour = self._float_value(working.get("peak_hour_local"))
        lead_time_hours = self._float_value(working.get("lead_time_hours"))
        month = int(self._float_value(working.get("month")))
        forecast_bin = self._forecast_bin(forecast_max)
        season_phase = ((month - 1) / 12.0) * 2.0 * np.pi

        metadata = self._station_metadata(str(working.get("station_code") or ""))
        station_lat = self._float_value(metadata.get("lat"))
        station_lon = self._float_value(metadata.get("lon"))
        station_abs_lat = abs(station_lat)
        station_elevation_m = self._float_value(metadata.get("elevation_m"))
        station_country = str(metadata.get("country") or "UNKNOWN")
        station_subd = str(metadata.get("subd") or "UNKNOWN")
        station_region_group = str(metadata.get("region_group") or "unknown")
        station_climate_band = str(metadata.get("climate_band") or "unknown")
        station_us_flag = 1.0 if station_country == "US" else 0.0
        station_northern_hemisphere_flag = 1.0 if station_lat >= 0.0 else 0.0

        bias_c, bias_rank = self._lookup_historical_bias(working, forecast_bin)
        bias_abs_error = self._lookup_abs_error_proxy(working, forecast_bin)
        station_bias = self._lookup_value("station", (working.get("station_code"),), 0.0)
        station_lead_bias = self._lookup_value(
            "station_lead",
            (working.get("station_code"), working.get("lead_time_bucket")),
            station_bias,
        )
        station_month_bias = self._lookup_value(
            "station_month",
            (working.get("station_code"), working.get("month")),
            station_bias,
        )
        station_lead_month_bias = self._lookup_value(
            "station_lead_month",
            (
                working.get("station_code"),
                working.get("lead_time_bucket"),
                working.get("month"),
            ),
            station_lead_bias,
        )
        lead_forecast_bin_bias = self._lookup_value(
            "lead_forecast_bin",
            (working.get("lead_time_bucket"), forecast_bin),
            self.global_bias_c,
        )
        station_abs_error = self._lookup_abs_error_value(
            "station",
            (working.get("station_code"),),
            self.global_abs_error_c,
        )
        station_lead_abs_error = self._lookup_abs_error_value(
            "station_lead",
            (working.get("station_code"), working.get("lead_time_bucket")),
            station_abs_error,
        )
        station_climo_forecast = self._lookup_climo(
            self.lookup_forecast_climo,
            row=working,
            default=self.global_forecast_climo_c,
        )
        station_month_climo_forecast = self._lookup_climo(
            self.lookup_forecast_climo,
            row=working,
            default=station_climo_forecast,
            station_month_first=True,
        )
        station_climo_realized = self._lookup_climo(
            self.lookup_realized_climo,
            row=working,
            default=self.global_realized_climo_c,
        )
        station_month_climo_realized = self._lookup_climo(
            self.lookup_realized_climo,
            row=working,
            default=station_climo_realized,
            station_month_first=True,
        )

        forecast_vs_station_climo = forecast_max - station_climo_forecast
        forecast_vs_station_month_climo = forecast_max - station_month_climo_forecast
        forecast_vs_station_realized_climo = forecast_max - station_month_climo_realized
        station_climo_uplift = station_climo_realized - station_climo_forecast
        station_month_climo_uplift = (
            station_month_climo_realized - station_month_climo_forecast
        )
        warm_day_anomaly = max(0.0, forecast_vs_station_month_climo)
        warm_day_score = warm_day_anomaly / 4.0 + max(
            0.0, forecast_max - 27.0
        ) / 8.0
        warm_day_band = self._warm_day_band(
            forecast_vs_station_month_climo,
            forecast_max=forecast_max,
        )
        peak_loading_ratio = (forecast_max - forecast_mean) / max(diurnal_spread, 1.0)
        station_heat_risk_score = (
            max(0.0, station_month_climo_realized - 24.0) / 4.0
            + max(0.0, 35.0 - station_abs_lat) / 15.0
        )
        warm_positive_recent_gap = max(0.0, forecast_max - recent_last)
        warm_positive_gradient = max(0.0, local_gradient)
        warm_us_subtropical_flag = 1.0 if (
            station_country == "US"
            and station_climate_band in {"tropical", "subtropical"}
        ) else 0.0
        warm_uplift_proxy = max(0.0, station_lead_bias) + (
            max(0.0, forecast_vs_station_month_climo) * 0.25
        ) + (warm_positive_recent_gap * 0.10)

        working.update(
            {
                "forecast_max_temp_bin": float(forecast_bin),
                "forecast_max_minus_recent_last_c": forecast_max - recent_last,
                "forecast_max_minus_recent_mean_c": forecast_max - recent_mean,
                "forecast_mean_minus_recent_mean_c": forecast_mean - recent_mean,
                "forecast_max_minus_first_c": forecast_max - forecast_first,
                "forecast_max_minus_last_c": forecast_max - forecast_last,
                "forecast_last_minus_first_c": forecast_last - forecast_first,
                "path_asymmetry_c": (forecast_max - forecast_first)
                - (forecast_max - forecast_last),
                "lead_time_x_diurnal_spread": lead_time_hours * diurnal_spread,
                "lead_time_x_local_gradient": lead_time_hours * local_gradient,
                "peak_hour_offset_from_15": peak_hour - 15.0,
                "lead_time_x_peak_hour_offset": lead_time_hours * (peak_hour - 15.0),
                "season_phase_sin": float(np.sin(season_phase)),
                "season_phase_cos": float(np.cos(season_phase)),
                "station_lat": station_lat,
                "station_lon": station_lon,
                "station_abs_lat": station_abs_lat,
                "station_elevation_m": station_elevation_m,
                "station_longitude_sin": float(np.sin(np.deg2rad(station_lon))),
                "station_longitude_cos": float(np.cos(np.deg2rad(station_lon))),
                "station_country": station_country,
                "station_subd": station_subd,
                "station_region_group": station_region_group,
                "station_climate_band": station_climate_band,
                "station_us_flag": station_us_flag,
                "station_northern_hemisphere_flag": station_northern_hemisphere_flag,
                "station_climo_forecast_max_c": station_climo_forecast,
                "station_month_climo_forecast_max_c": station_month_climo_forecast,
                "station_climo_realized_max_c": station_climo_realized,
                "station_month_climo_realized_max_c": station_month_climo_realized,
                "station_climo_uplift_c": station_climo_uplift,
                "station_month_climo_uplift_c": station_month_climo_uplift,
                "forecast_vs_station_climo_c": forecast_vs_station_climo,
                "forecast_vs_station_month_climo_c": forecast_vs_station_month_climo,
                "forecast_vs_station_realized_climo_c": forecast_vs_station_realized_climo,
                "warm_day_score": warm_day_score,
                "warm_day_band": warm_day_band,
                "warm_day_anomaly_c": warm_day_anomaly,
                "warm_station_month_uplift_interaction": (
                    warm_day_score * station_month_climo_uplift
                ),
                "warm_season_interaction": warm_day_score * float(np.sin(season_phase)),
                "warm_diurnal_interaction": warm_day_score * diurnal_spread,
                "warm_gradient_interaction": warm_day_score * local_gradient,
                "warm_recent_gap_interaction": warm_day_score * warm_positive_recent_gap,
                "warm_lat_interaction": warm_day_score * station_abs_lat,
                "warm_elevation_interaction": warm_day_score * station_elevation_m,
                "warm_peak_loading_interaction": warm_day_score * peak_loading_ratio,
                "warm_path_asymmetry_interaction": warm_day_score
                * ((forecast_max - forecast_first) - (forecast_max - forecast_last)),
                "warm_positive_recent_gap_c": warm_positive_recent_gap,
                "warm_positive_gradient_c": warm_positive_gradient,
                "peak_loading_ratio": peak_loading_ratio,
                "station_heat_risk_score": station_heat_risk_score,
                "warm_us_subtropical_flag": warm_us_subtropical_flag,
                "historical_station_bias_c": station_bias,
                "historical_station_lead_bias_c": station_lead_bias,
                "historical_station_month_bias_c": station_month_bias,
                "historical_station_lead_month_bias_c": station_lead_month_bias,
                "historical_lead_forecast_bin_bias_c": lead_forecast_bin_bias,
                "historical_station_abs_error_c": station_abs_error,
                "historical_station_lead_abs_error_c": station_lead_abs_error,
                "historical_bias_c": bias_c,
                "historical_bias_abs_error_c": bias_abs_error,
                "historical_bias_lookup_level_rank": float(bias_rank),
                "forecast_max_bias_adjusted_c": forecast_max + bias_c,
                "recent_obs_gap_c": recent_last - recent_mean,
                "warm_uplift_proxy_c": warm_uplift_proxy
                + (peak_minus_mean * max(0.0, warm_day_score) * 0.10),
            }
        )
        return working

    @property
    def added_feature_columns(self) -> list[str]:
        return list(self.ADDED_FEATURE_COLUMNS)

    def _build_error_lookup(
        self,
        working: pd.DataFrame,
        *,
        columns: tuple[str, ...],
        min_count: int,
        name: str,
    ) -> None:
        available_columns = [column for column in columns if column in working.columns]
        if len(available_columns) != len(columns):
            return
        grouped = (
            working.groupby(list(columns), dropna=False)
            .agg(
                count=("forecast_error_c", "size"),
                bias=("forecast_error_c", "mean"),
                abs_error=("forecast_abs_error_c", "mean"),
            )
            .reset_index()
        )
        grouped = grouped[grouped["count"] >= min_count].copy()
        self.lookup_counts[name] = {}
        self.lookup_bias[name] = {}
        self.lookup_abs_error[name] = {}
        for item in grouped.to_dict(orient="records"):
            key = tuple(item[column] for column in columns)
            self.lookup_counts[name][key] = int(item["count"])
            self.lookup_bias[name][key] = float(item["bias"])
            self.lookup_abs_error[name][key] = float(max(0.75, item["abs_error"]))

    def _build_climo_lookup(
        self,
        working: pd.DataFrame,
        *,
        columns: tuple[str, ...],
        min_count: int,
        target_column: str,
        name: str,
    ) -> None:
        available_columns = [column for column in columns if column in working.columns]
        if len(available_columns) != len(columns):
            return
        grouped = (
            working.groupby(list(columns), dropna=False)
            .agg(
                count=("forecast_max_temp_c", "size"),
                forecast_mean=("forecast_max_temp_c", "mean"),
                realized_mean=(target_column, "mean"),
            )
            .reset_index()
        )
        grouped = grouped[grouped["count"] >= min_count].copy()
        self.lookup_forecast_climo[name] = {}
        self.lookup_realized_climo[name] = {}
        for item in grouped.to_dict(orient="records"):
            key = tuple(item[column] for column in columns)
            self.lookup_forecast_climo[name][key] = float(item["forecast_mean"])
            self.lookup_realized_climo[name][key] = float(item["realized_mean"])

    def _lookup_historical_bias(
        self,
        row: Mapping[str, Any],
        forecast_bin: int,
    ) -> tuple[float, int]:
        options = [
            (
                "station_lead_month",
                5,
                (
                    row.get("station_code"),
                    row.get("lead_time_bucket"),
                    row.get("month"),
                ),
            ),
            ("station_lead", 4, (row.get("station_code"), row.get("lead_time_bucket"))),
            ("station_month", 3, (row.get("station_code"), row.get("month"))),
            ("station", 2, (row.get("station_code"),)),
            ("lead_forecast_bin", 1, (row.get("lead_time_bucket"), forecast_bin)),
        ]
        for name, rank, key in options:
            value = self.lookup_bias.get(name, {}).get(key)
            if value is not None:
                return float(value), rank
        return float(self.global_bias_c), 0

    def _lookup_abs_error_proxy(
        self,
        row: Mapping[str, Any],
        forecast_bin: int,
    ) -> float:
        options = [
            ("station_lead", (row.get("station_code"), row.get("lead_time_bucket"))),
            ("station", (row.get("station_code"),)),
            ("lead_forecast_bin", (row.get("lead_time_bucket"), forecast_bin)),
        ]
        for name, key in options:
            value = self.lookup_abs_error.get(name, {}).get(key)
            if value is not None:
                return float(value)
        return float(self.global_abs_error_c)

    def _lookup_climo(
        self,
        lookup: dict[str, dict[tuple[Any, ...], float]],
        *,
        row: Mapping[str, Any],
        default: float,
        station_month_first: bool = False,
    ) -> float:
        options = (
            [
                ("station_month", (row.get("station_code"), row.get("month"))),
                ("station", (row.get("station_code"),)),
            ]
            if station_month_first
            else [
                ("station", (row.get("station_code"),)),
                ("station_month", (row.get("station_code"), row.get("month"))),
            ]
        )
        for name, key in options:
            value = lookup.get(name, {}).get(key)
            if value is not None:
                return float(value)
        return float(default)

    def _lookup_value(
        self,
        name: str,
        key: tuple[Any, ...],
        default: float,
    ) -> float:
        value = self.lookup_bias.get(name, {}).get(key)
        if value is None:
            return float(default)
        return float(value)

    def _lookup_abs_error_value(
        self,
        name: str,
        key: tuple[Any, ...],
        default: float,
    ) -> float:
        value = self.lookup_abs_error.get(name, {}).get(key)
        if value is None:
            return float(default)
        return float(value)

    def _station_metadata(self, station_code: str) -> dict[str, Any]:
        code = station_code.strip().upper()
        if code in self.station_metadata_cache:
            return self.station_metadata_cache[code]

        metadata: dict[str, Any]
        airport = AIRPORT_METADATA.get(code)
        if airport is not None:
            lat = self._float_value(airport.get("lat"))
            metadata = {
                "lat": lat,
                "lon": self._float_value(airport.get("lon")),
                "elevation_m": self._float_value(airport.get("elevation")) * 0.3048,
                "country": str(airport.get("country") or "UNKNOWN"),
                "subd": str(airport.get("subd") or "UNKNOWN"),
                "timezone": str(airport.get("tz") or "UTC"),
                "region_group": self._region_group(
                    country=str(airport.get("country") or "UNKNOWN"),
                    timezone_name=str(airport.get("tz") or "UTC"),
                ),
                "climate_band": self._climate_band(lat),
            }
        else:
            station = KNOWN_STATIONS.get(code)
            if station is None:
                metadata = {
                    "lat": 0.0,
                    "lon": 0.0,
                    "elevation_m": 0.0,
                    "country": "UNKNOWN",
                    "subd": "UNKNOWN",
                    "timezone": "UTC",
                    "region_group": "unknown",
                    "climate_band": "unknown",
                }
            else:
                metadata = {
                    "lat": self._float_value(station.lat),
                    "lon": self._float_value(station.lon),
                    "elevation_m": 0.0,
                    "country": self._country_from_station_code(code),
                    "subd": "UNKNOWN",
                    "timezone": station.timezone,
                    "region_group": self._region_group(
                        country=self._country_from_station_code(code),
                        timezone_name=station.timezone,
                    ),
                    "climate_band": self._climate_band(self._float_value(station.lat)),
                }
        self.station_metadata_cache[code] = metadata
        return metadata

    @staticmethod
    def _country_from_station_code(code: str) -> str:
        if code.startswith("K"):
            return "US"
        if code.startswith("C"):
            return "CA"
        if code.startswith("E"):
            return "EU"
        if code.startswith("R") or code.startswith("Z"):
            return "AS"
        return "UNKNOWN"

    @staticmethod
    def _region_group(*, country: str, timezone_name: str) -> str:
        if country in {"US", "CA", "MX"}:
            return "north_america"
        if country in {"DE", "GB", "FR", "ES", "IT", "PL", "EU"}:
            return "europe"
        if country in {"CN", "JP", "KR", "TW", "HK", "AS"}:
            return "east_asia"
        if country in {"TR", "IL", "AE", "SA"}:
            return "middle_east"
        if country in {"AR", "BR", "CL"}:
            return "south_america"
        if timezone_name.startswith("America/"):
            return "americas"
        if timezone_name.startswith("Europe/"):
            return "europe"
        if timezone_name.startswith("Asia/"):
            return "asia"
        if timezone_name.startswith("Pacific/"):
            return "oceania"
        return "unknown"

    @staticmethod
    def _climate_band(lat: float) -> str:
        abs_lat = abs(float(lat))
        if abs_lat < 23.5:
            return "tropical"
        if abs_lat < 35.0:
            return "subtropical"
        if abs_lat < 50.0:
            return "temperate"
        return "cool"

    @staticmethod
    def _warm_day_band(anomaly: float, *, forecast_max: float) -> str:
        if anomaly >= 6.0 or forecast_max >= 33.0:
            return "extreme_hot"
        if anomaly >= 3.0 or forecast_max >= 28.0:
            return "hot"
        if anomaly >= 1.0 or forecast_max >= 24.0:
            return "warm"
        return "baseline"

    def _reset(self) -> None:
        self.global_bias_c = 0.0
        self.global_abs_error_c = 1.5
        self.global_forecast_climo_c = 0.0
        self.global_realized_climo_c = 0.0
        self.lookup_bias = {}
        self.lookup_abs_error = {}
        self.lookup_counts = {}
        self.lookup_forecast_climo = {}
        self.lookup_realized_climo = {}
        self.station_metadata_cache = {}

    @staticmethod
    def _forecast_bin(value: Any) -> int:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return 0
        return int(floor(numeric / 5.0) * 5)

    @staticmethod
    def _float_value(value: Any, default: float = 0.0) -> float:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return float(default)
        if np.isnan(numeric):
            return float(default)
        return float(numeric)

    def _coerce_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        working = frame.copy()
        if "lead_time_bucket" not in working.columns and "lead_time_hours" in working.columns:
            working["lead_time_bucket"] = working["lead_time_hours"].map(
                self._lead_time_bucket_label
            )
        if "month" not in working.columns and "target_date" in working.columns:
            working["month"] = pd.to_datetime(working["target_date"]).dt.month.astype(float)
        return working

    def _coerce_mapping(self, features: Mapping[str, Any]) -> dict[str, Any]:
        row = dict(features)
        if "lead_time_bucket" not in row and "lead_time_hours" in row:
            row["lead_time_bucket"] = self._lead_time_bucket_label(row["lead_time_hours"])
        if "month" not in row and "target_date" in row:
            row["month"] = float(pd.to_datetime(row["target_date"]).month)
        return row

    @staticmethod
    def _lead_time_bucket_label(value: Any) -> str:
        lead_time_hours = float(value)
        if lead_time_hours < 6:
            return "lt_6h"
        if lead_time_hours < 12:
            return "6_12h"
        if lead_time_hours < 24:
            return "12_24h"
        if lead_time_hours < 48:
            return "24_48h"
        if lead_time_hours < 72:
            return "48_72h"
        return "72h_plus"
