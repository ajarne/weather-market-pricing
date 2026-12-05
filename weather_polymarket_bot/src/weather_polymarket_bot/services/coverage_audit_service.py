"""Coverage and integrity diagnostics for historical calibration data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from weather_polymarket_bot.config import AppSettings, CalibrationRuntimeConfig
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    ObservationRepository,
    TrainingRepository,
)
from weather_polymarket_bot.services.training_integrity import (
    allowed_forecast_source_values,
    filter_active_forecast_source,
)


@dataclass(slots=True)
class CoverageAuditArtifacts:
    """Structured coverage report plus grouped tabular summaries."""

    report: dict[str, Any]
    tables: dict[str, pd.DataFrame]


class CoverageAuditService:
    """Compute active-source coverage diagnostics for calibration data."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        calibration_config: CalibrationRuntimeConfig,
        forecast_repository: ForecastRepository,
        observation_repository: ObservationRepository,
        training_repository: TrainingRepository,
    ) -> None:
        self.settings = settings
        self.calibration_config = calibration_config
        self.forecast_repository = forecast_repository
        self.observation_repository = observation_repository
        self.training_repository = training_repository

    def build_report(self) -> CoverageAuditArtifacts:
        all_feature_rows = self.forecast_repository.feature_frame()
        all_training_rows = self.training_repository.training_frame(realized_only=False)
        all_observation_rows = self.observation_repository.observation_frame()

        active_feature_rows = filter_active_forecast_source(all_feature_rows, self.settings)
        active_training_rows = filter_active_forecast_source(all_training_rows, self.settings)
        joined_training_rows = active_training_rows[
            active_training_rows["realized_max_temperature_c"].notna()
        ].copy()
        excluded_training_rows = all_training_rows[
            ~all_training_rows["forecast_source"].isin(allowed_forecast_source_values(self.settings))
        ].copy()

        station_dates = _station_date_frame(active_feature_rows)
        observation_dates = _station_date_frame(all_observation_rows)
        joined_station_dates = _station_date_frame(joined_training_rows)

        feature_by_station = _count_series(active_feature_rows, "station_code", "feature_rows")
        joined_by_station = _count_series(joined_training_rows, "station_code", "joined_rows")
        observation_days_by_station = _count_series(
            observation_dates,
            "station_code",
            "observation_days",
        )
        missing_observation_days = _missing_pair_counts(
            left_frame=station_dates,
            right_frame=observation_dates,
            count_name="missing_observation_days",
        )
        missing_forecast_days = _missing_pair_counts(
            left_frame=observation_dates,
            right_frame=station_dates,
            count_name="missing_forecast_days",
        )

        if active_feature_rows.empty or "station_code" not in active_feature_rows.columns:
            station_lookup = pd.DataFrame(columns=["station_code", "city"])
        else:
            station_lookup = (
                active_feature_rows[["station_code", "city"]]
                .dropna(subset=["station_code"])
                .drop_duplicates(subset=["station_code"])
            )
        if station_lookup.empty and not active_training_rows.empty:
            training_station_lookup = (
                active_training_rows[["station_code", "city"]]
                .dropna(subset=["station_code"])
                .drop_duplicates(subset=["station_code"])
            )
            station_lookup = pd.concat(
                [station_lookup, training_station_lookup],
                ignore_index=True,
            ).drop_duplicates(subset=["station_code"])
        station_coverage = (
            station_lookup.merge(feature_by_station, on="station_code", how="outer")
            .merge(joined_by_station, on="station_code", how="outer")
            .merge(observation_days_by_station, on="station_code", how="outer")
            .merge(missing_observation_days, on="station_code", how="outer")
            .merge(missing_forecast_days, on="station_code", how="outer")
        )
        if station_coverage.empty:
            station_coverage = pd.DataFrame(
                columns=[
                    "station_code",
                    "city",
                    "feature_rows",
                    "joined_rows",
                    "observation_days",
                    "missing_observation_days",
                    "missing_forecast_days",
                ]
            )
        else:
            station_coverage["city"] = station_coverage["city"].fillna("")
            for column, default_value in {
                "feature_rows": 0,
                "joined_rows": 0,
                "observation_days": 0,
                "missing_observation_days": 0,
                "missing_forecast_days": 0,
            }.items():
                station_coverage[column] = (
                    pd.to_numeric(station_coverage[column], errors="coerce")
                    .fillna(default_value)
                )
        for column in [
            "feature_rows",
            "joined_rows",
            "observation_days",
            "missing_observation_days",
            "missing_forecast_days",
        ]:
            station_coverage[column] = station_coverage[column].astype(int)
        station_coverage["meets_min_station_history"] = (
            station_coverage["joined_rows"] >= self.calibration_config.min_station_history
        )
        station_coverage["rows_needed_for_min_station_history"] = (
            self.calibration_config.min_station_history - station_coverage["joined_rows"]
        ).clip(lower=0)
        station_coverage["blocked_by_missing_observations"] = (
            station_coverage["missing_observation_days"] > 0
        )
        station_coverage["blocked_by_missing_forecast_history"] = (
            station_coverage["missing_forecast_days"] > 0
        )
        station_coverage = station_coverage.sort_values(
            ["joined_rows", "feature_rows", "station_code"],
            ascending=[False, False, True],
        ).reset_index(drop=True)

        station_lead_coverage = (
            joined_training_rows.groupby(["station_code", "lead_time_bucket"], as_index=False)
            .size()
            .rename(columns={"size": "joined_rows"})
        )
        if station_lead_coverage.empty:
            station_lead_coverage = pd.DataFrame(
                columns=["station_code", "lead_time_bucket", "joined_rows"]
            )
        station_lead_coverage["meets_min_station_lead_history"] = (
            station_lead_coverage["joined_rows"] >= self.calibration_config.min_station_lead_history
        )
        station_lead_coverage["rows_needed_for_min_station_lead_history"] = (
            self.calibration_config.min_station_lead_history
            - station_lead_coverage["joined_rows"]
        ).clip(lower=0)
        station_lead_coverage = station_lead_coverage.sort_values(
            ["joined_rows", "station_code", "lead_time_bucket"],
            ascending=[False, True, True],
        ).reset_index(drop=True)

        month_coverage = joined_training_rows.copy()
        if month_coverage.empty:
            month_summary = pd.DataFrame(columns=["month", "joined_rows"])
        else:
            month_coverage["month"] = pd.to_datetime(month_coverage["target_date"]).dt.month
            month_summary = (
                month_coverage.groupby("month", as_index=False)
                .size()
                .rename(columns={"size": "joined_rows"})
                .sort_values("month")
                .reset_index(drop=True)
            )
        if not month_summary.empty:
            month_summary["meets_min_month_history"] = (
                month_summary["joined_rows"] >= self.calibration_config.min_month_history
            )
            month_summary["rows_needed_for_min_month_history"] = (
                self.calibration_config.min_month_history - month_summary["joined_rows"]
            ).clip(lower=0)

        excluded_by_source = (
            excluded_training_rows.groupby("forecast_source", as_index=False)
            .size()
            .rename(columns={"size": "rows_excluded"})
            .sort_values(["rows_excluded", "forecast_source"], ascending=[False, True])
            .reset_index(drop=True)
        )
        blocked_stations = station_coverage[
            (
                station_coverage["blocked_by_missing_observations"]
                | station_coverage["blocked_by_missing_forecast_history"]
            )
        ].copy()
        weak_stations = station_coverage[
            ~station_coverage["meets_min_station_history"]
        ].copy()
        weak_station_lead_regimes = station_lead_coverage[
            ~station_lead_coverage["meets_min_station_lead_history"]
        ].copy()
        sample_joined_rows = joined_training_rows.head(10).copy()

        distinct_target_dates = (
            sorted(pd.to_datetime(joined_training_rows["target_date"]).dt.date.unique().tolist())
            if not joined_training_rows.empty
            else []
        )
        report = {
            "active_forecast_source_values": sorted(allowed_forecast_source_values(self.settings)),
            "forecast_source_setting": self.settings.forecast_source.value,
            "overall": {
                "active_source_feature_rows": len(active_feature_rows),
                "active_source_training_rows": len(active_training_rows),
                "active_source_joined_rows": len(joined_training_rows),
                "active_source_unique_station_days": len(joined_station_dates),
                "active_source_unique_target_dates": len(distinct_target_dates),
                "excluded_other_source_rows": len(excluded_training_rows),
                "total_feature_rows_all_sources": len(all_feature_rows),
                "total_training_rows_all_sources": len(all_training_rows),
                "total_observation_station_days": len(observation_dates),
            },
            "thresholds": {
                "min_station_history": self.calibration_config.min_station_history,
                "min_station_lead_history": self.calibration_config.min_station_lead_history,
                "min_month_history": self.calibration_config.min_month_history,
                "min_walk_forward_train_dates": (
                    self.calibration_config.min_walk_forward_train_dates
                ),
            },
            "trust_progress": {
                "stations_meeting_min_station_history": int(
                    station_coverage["meets_min_station_history"].sum()
                )
                if not station_coverage.empty
                else 0,
                "station_lead_regimes_meeting_min_station_lead_history": int(
                    station_lead_coverage["meets_min_station_lead_history"].sum()
                )
                if not station_lead_coverage.empty
                else 0,
                "more_unique_target_dates_needed_for_walk_forward": max(
                    0,
                    self.calibration_config.min_walk_forward_train_dates
                    - len(distinct_target_dates),
                ),
                "target_dates_available": [item.isoformat() for item in distinct_target_dates],
            },
            "blocked_station_counts": {
                "missing_observations": int(
                    station_coverage["blocked_by_missing_observations"].sum()
                )
                if not station_coverage.empty
                else 0,
                "missing_forecast_history": int(
                    station_coverage["blocked_by_missing_forecast_history"].sum()
                )
                if not station_coverage.empty
                else 0,
            },
            "stations_passing_thresholds": station_coverage.loc[
                station_coverage["meets_min_station_history"],
                "station_code",
            ].tolist(),
            "remaining_weak_stations": weak_stations[
                [
                    "station_code",
                    "city",
                    "joined_rows",
                    "rows_needed_for_min_station_history",
                    "missing_observation_days",
                    "missing_forecast_days",
                ]
            ].to_dict(orient="records"),
            "station_lead_regimes_passing_thresholds": station_lead_coverage.loc[
                station_lead_coverage["meets_min_station_lead_history"],
                ["station_code", "lead_time_bucket"],
            ].to_dict(orient="records"),
            "remaining_weak_station_lead_regimes": weak_station_lead_regimes[
                [
                    "station_code",
                    "lead_time_bucket",
                    "joined_rows",
                    "rows_needed_for_min_station_lead_history",
                ]
            ].to_dict(orient="records"),
        }

        tables = {
            "station_coverage": station_coverage,
            "station_lead_coverage": station_lead_coverage,
            "month_coverage": month_summary,
            "excluded_other_sources": excluded_by_source,
            "blocked_stations": blocked_stations,
            "weak_stations": weak_stations,
            "weak_station_lead_regimes": weak_station_lead_regimes,
            "sample_joined_rows": sample_joined_rows,
        }
        return CoverageAuditArtifacts(report=report, tables=tables)


def _station_date_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "station_code" not in frame.columns or "target_date" not in frame.columns:
        return pd.DataFrame(columns=["station_code", "target_date"])
    return frame[["station_code", "target_date"]].drop_duplicates().reset_index(drop=True)


def _count_series(frame: pd.DataFrame, group_column: str, count_name: str) -> pd.DataFrame:
    if frame.empty or group_column not in frame.columns:
        return pd.DataFrame(columns=[group_column, count_name])
    return (
        frame.groupby(group_column, as_index=False)
        .size()
        .rename(columns={"size": count_name})
        .sort_values(group_column)
        .reset_index(drop=True)
    )


def _missing_pair_counts(
    *,
    left_frame: pd.DataFrame,
    right_frame: pd.DataFrame,
    count_name: str,
) -> pd.DataFrame:
    if left_frame.empty:
        return pd.DataFrame(columns=["station_code", count_name])
    if right_frame.empty:
        missing = left_frame.copy()
    else:
        missing = left_frame.merge(
            right_frame,
            on=["station_code", "target_date"],
            how="left",
            indicator=True,
        )
        missing = missing[missing["_merge"] == "left_only"][
            ["station_code", "target_date"]
        ].copy()
    return (
        missing.groupby("station_code", as_index=False)
        .size()
        .rename(columns={"size": count_name})
        .sort_values("station_code")
        .reset_index(drop=True)
    )
