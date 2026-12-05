"""Regime-focused coverage and trust diagnostics for calibration data."""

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
from weather_polymarket_bot.services.coverage_audit_service import CoverageAuditService
from weather_polymarket_bot.services.training_integrity import filter_active_forecast_source


@dataclass(slots=True)
class RegimeCoverageArtifacts:
    """Structured regime-level trust report plus tabular summaries."""

    report: dict[str, Any]
    tables: dict[str, pd.DataFrame]


class RegimeCoverageService:
    """Build station+lead coverage and trust diagnostics from persisted data."""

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

    def build_report(
        self,
        *,
        evaluation_report: dict[str, Any],
        station_codes: list[str] | None = None,
    ) -> RegimeCoverageArtifacts:
        coverage_artifacts = CoverageAuditService(
            settings=self.settings,
            calibration_config=self.calibration_config,
            forecast_repository=self.forecast_repository,
            observation_repository=self.observation_repository,
            training_repository=self.training_repository,
        ).build_report()

        all_training_rows = self.training_repository.training_frame(realized_only=False)
        active_training_rows = filter_active_forecast_source(all_training_rows, self.settings)
        if active_training_rows.empty:
            empty = pd.DataFrame()
            return RegimeCoverageArtifacts(
                report={
                    "status": "no_active_source_rows",
                    "priority_station_codes": sorted(
                        {code.strip().upper() for code in station_codes or [] if code.strip()}
                    ),
                    "trusted_regimes": [],
                    "closest_to_trusted": [],
                    "quality_limited_regimes": [],
                    "missing_observation_blocked_regimes": [],
                },
                tables={"regime_status": empty},
            )

        active_training_rows = active_training_rows.copy()
        active_training_rows["station_code"] = active_training_rows["station_code"].astype(str)
        active_training_rows["lead_time_bucket"] = active_training_rows["lead_time_bucket"].astype(
            str
        )
        active_training_rows["city"] = active_training_rows["city"].fillna("").astype(str)
        active_training_rows["target_date"] = pd.to_datetime(active_training_rows["target_date"])
        if station_codes:
            requested = {code.strip().upper() for code in station_codes if code.strip()}
            active_training_rows = active_training_rows[
                active_training_rows["station_code"].str.upper().isin(requested)
            ].copy()

        joined_rows = active_training_rows[
            active_training_rows["realized_max_temperature_c"].notna()
        ].copy()
        missing_realized_rows = active_training_rows[
            active_training_rows["realized_max_temperature_c"].isna()
        ].copy()

        joined_summary = self._regime_counts(
            joined_rows,
            count_name="joined_rows",
            unique_dates_name="joined_unique_target_dates",
        )
        missing_summary = self._regime_counts(
            missing_realized_rows,
            count_name="missing_realized_rows",
            unique_dates_name="missing_realized_unique_target_dates",
        )
        city_lookup = (
            active_training_rows[["station_code", "city"]]
            .drop_duplicates(subset=["station_code"])
            .rename(columns={"city": "station_city"})
        )
        station_blockers = coverage_artifacts.tables["station_coverage"][
            [
                "station_code",
                "missing_observation_days",
                "missing_forecast_days",
                "blocked_by_missing_observations",
                "blocked_by_missing_forecast_history",
            ]
        ].copy()
        evaluation_summary = self._evaluation_summary_frame(evaluation_report)

        regime_status = (
            joined_summary.merge(
                missing_summary,
                on=["station_code", "lead_time_bucket"],
                how="outer",
            )
            .merge(city_lookup, on="station_code", how="left")
            .merge(station_blockers, on="station_code", how="left")
            .merge(evaluation_summary, on=["station_code", "lead_time_bucket"], how="outer")
        )
        if regime_status.empty:
            regime_status = pd.DataFrame(
                columns=[
                    "station_code",
                    "lead_time_bucket",
                    "joined_rows",
                    "joined_unique_target_dates",
                    "missing_realized_rows",
                    "walk_forward_rows",
                    "walk_forward_unique_target_dates",
                    "trust_status",
                    "trust_failure_reason",
                ]
            )
        regime_status = regime_status.fillna(
            {
                "joined_rows": 0,
                "joined_unique_target_dates": 0,
                "missing_realized_rows": 0,
                "missing_realized_unique_target_dates": 0,
                "station_city": "",
                "missing_observation_days": 0,
                "missing_forecast_days": 0,
                "blocked_by_missing_observations": False,
                "blocked_by_missing_forecast_history": False,
                "walk_forward_rows": 0,
                "walk_forward_unique_target_dates": 0,
                "trust_status": "unknown",
            }
        )
        integer_columns = [
            "joined_rows",
            "joined_unique_target_dates",
            "missing_realized_rows",
            "missing_realized_unique_target_dates",
            "missing_observation_days",
            "missing_forecast_days",
            "walk_forward_rows",
            "walk_forward_unique_target_dates",
        ]
        for column in integer_columns:
            regime_status[column] = regime_status[column].astype(int)
        regime_status["rows_needed_for_min_station_lead_history"] = (
            self.calibration_config.min_station_lead_history - regime_status["joined_rows"]
        ).clip(lower=0)
        regime_status["dates_needed_for_regime_trust"] = (
            self.calibration_config.trusted_regime_min_unique_dates
            - regime_status["joined_unique_target_dates"]
        ).clip(lower=0)
        regime_status["trust_gap_score"] = (
            regime_status["rows_needed_for_min_station_lead_history"] * 10
            + regime_status["dates_needed_for_regime_trust"]
        )
        regime_status["blocked_mainly_by_missing_observations"] = (
            regime_status["missing_realized_rows"] > 0
        ) & (
            regime_status["missing_observation_days"] >= regime_status["missing_forecast_days"]
        )
        regime_status["blocked_mainly_by_missing_forecast_history"] = (
            regime_status["missing_forecast_days"] > regime_status["missing_observation_days"]
        )
        regime_status["quality_limited"] = (
            regime_status["joined_rows"] >= self.calibration_config.min_station_lead_history
        ) & (
            (
                pd.to_numeric(regime_status["below_threshold_rate"], errors="coerce").fillna(0.0)
                > self.calibration_config.trusted_regime_max_below_threshold_rate
            )
            | (
                pd.to_numeric(regime_status["rmse"], errors="coerce").fillna(0.0)
                > self.calibration_config.trusted_regime_max_rmse_c
            )
            | (
                pd.to_numeric(regime_status["residual_std"], errors="coerce").fillna(0.0)
                > self.calibration_config.trusted_regime_max_residual_std_c
            )
            | (
                pd.to_numeric(regime_status["bucket_log_loss"], errors="coerce").fillna(0.0)
                > self.calibration_config.trusted_regime_max_bucket_log_loss
            )
            | (
                pd.to_numeric(regime_status["bucket_brier_score"], errors="coerce").fillna(0.0)
                > self.calibration_config.trusted_regime_max_bucket_brier_score
            )
        )
        regime_status["near_threshold"] = (
            regime_status["trust_status"] != "trusted"
        ) & (
            regime_status["trust_failure_reason"].isin({"low_coverage", "insufficient_dates"})
        )
        regime_status["regime_key"] = (
            regime_status["station_code"] + "|" + regime_status["lead_time_bucket"]
        )
        regime_status = regime_status.sort_values(
            [
                "trust_status",
                "quality_limited",
                "trust_gap_score",
                "joined_rows",
                "station_code",
                "lead_time_bucket",
            ],
            ascending=[True, True, True, False, True, True],
        ).reset_index(drop=True)

        closest_to_trusted = regime_status[
            regime_status["near_threshold"]
        ].sort_values(
            [
                "trust_gap_score",
                "rows_needed_for_min_station_lead_history",
                "dates_needed_for_regime_trust",
                "missing_realized_rows",
            ],
            ascending=[True, True, True, False],
        ).reset_index(drop=True)
        quality_limited_regimes = regime_status[
            regime_status["quality_limited"]
        ].sort_values(
            ["rmse", "residual_std", "bucket_log_loss"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
        missing_observation_blocked_regimes = regime_status[
            regime_status["blocked_mainly_by_missing_observations"]
        ].sort_values(
            ["missing_realized_rows", "trust_gap_score"],
            ascending=[False, True],
        ).reset_index(drop=True)
        priority_station_codes = sorted(
            {
                code.strip().upper()
                for code in station_codes or []
                if code.strip()
            }
        )
        priority_station_regimes = regime_status[
            regime_status["station_code"].str.upper().isin(priority_station_codes)
        ].copy()

        report = {
            "status": "ok",
            "priority_station_codes": priority_station_codes,
            "thresholds": {
                "min_station_lead_history": self.calibration_config.min_station_lead_history,
                "trusted_regime_min_unique_dates": (
                    self.calibration_config.trusted_regime_min_unique_dates
                ),
            },
            "summary": {
                "active_source_joined_rows": int(joined_rows.shape[0]),
                "active_source_unique_target_dates": int(joined_rows["target_date"].nunique())
                if not joined_rows.empty
                else 0,
                "trusted_regime_count": int(
                    (regime_status["trust_status"] == "trusted").sum()
                ),
                "weak_regime_count": int((regime_status["trust_status"] == "weak").sum()),
                "priority_regime_count": int(priority_station_regimes.shape[0]),
            },
            "trusted_regimes": priority_station_regimes[
                priority_station_regimes["trust_status"] == "trusted"
            ]
            .head(25)
            .to_dict(orient="records"),
            "closest_to_trusted": closest_to_trusted.head(25).to_dict(orient="records"),
            "quality_limited_regimes": quality_limited_regimes.head(25).to_dict(orient="records"),
            "missing_observation_blocked_regimes": missing_observation_blocked_regimes.head(25)
            .to_dict(orient="records"),
        }

        tables = {
            "regime_status": regime_status,
            "priority_station_regimes": priority_station_regimes,
            "closest_to_trusted": closest_to_trusted,
            "quality_limited_regimes": quality_limited_regimes,
            "missing_observation_blocked_regimes": missing_observation_blocked_regimes,
        }
        return RegimeCoverageArtifacts(report=report, tables=tables)

    @staticmethod
    def _regime_counts(
        frame: pd.DataFrame,
        *,
        count_name: str,
        unique_dates_name: str,
    ) -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame(
                columns=["station_code", "lead_time_bucket", count_name, unique_dates_name]
            )
        grouped = (
            frame.groupby(["station_code", "lead_time_bucket"], as_index=False)
            .agg(
                **{
                    count_name: ("market_group_id", "size"),
                    unique_dates_name: ("target_date", "nunique"),
                }
            )
            .sort_values(["station_code", "lead_time_bucket"])
            .reset_index(drop=True)
        )
        return grouped

    @staticmethod
    def _evaluation_summary_frame(evaluation_report: dict[str, Any]) -> pd.DataFrame:
        by_regime = evaluation_report.get("by_station_lead_time_bucket", {})
        trust_summary = evaluation_report.get("trust_summary", {})
        trusted = {
            str(item.get("group")): {
                "trust_status": "trusted",
                "trust_failure_reason": None,
            }
            for item in trust_summary.get("trusted_station_lead_regimes", [])
        }
        weak = {
            str(item.get("group")): {
                "trust_status": "weak",
                "trust_failure_reason": item.get("reason"),
            }
            for item in trust_summary.get("weak_station_lead_regimes", [])
        }
        rows: list[dict[str, Any]] = []
        for group_name, metrics in by_regime.items():
            if "|" not in str(group_name):
                continue
            station_code, lead_time_bucket = str(group_name).split("|", 1)
            trust_payload = trusted.get(str(group_name)) or weak.get(str(group_name)) or {
                "trust_status": "unknown",
                "trust_failure_reason": None,
            }
            rows.append(
                {
                    "station_code": station_code,
                    "lead_time_bucket": lead_time_bucket,
                    "walk_forward_rows": int(metrics.get("rows", 0) or 0),
                    "walk_forward_unique_target_dates": int(
                        metrics.get("unique_target_dates", 0) or 0
                    ),
                    "rmse": metrics.get("rmse"),
                    "mae": metrics.get("mae"),
                    "residual_std": metrics.get("residual_std"),
                    "below_threshold_rate": metrics.get("below_threshold_rate"),
                    "top_outcome_hit_rate": metrics.get("top_outcome_hit_rate"),
                    "bucket_brier_score": metrics.get("bucket_brier_score"),
                    "bucket_log_loss": metrics.get("bucket_log_loss"),
                    **trust_payload,
                }
            )
        if not rows:
            return pd.DataFrame(
                columns=[
                    "station_code",
                    "lead_time_bucket",
                    "walk_forward_rows",
                    "walk_forward_unique_target_dates",
                    "rmse",
                    "mae",
                    "residual_std",
                    "below_threshold_rate",
                    "top_outcome_hit_rate",
                    "bucket_brier_score",
                    "bucket_log_loss",
                    "trust_status",
                    "trust_failure_reason",
                ]
            )
        return pd.DataFrame.from_records(rows)
