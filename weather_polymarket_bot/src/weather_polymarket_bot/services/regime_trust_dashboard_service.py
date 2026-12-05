"""Unified regime trust dashboard for systematic expansion of the trusted set.

Consolidates regime coverage, walk-forward quality, weak-regime diagnosis,
and backfill priority into a single actionable report across the full
station/horizon universe.
"""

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
from weather_polymarket_bot.services.regime_coverage_service import RegimeCoverageService
from weather_polymarket_bot.services.training_integrity import filter_active_forecast_source


@dataclass(slots=True)
class TrustDashboardArtifacts:
    """Complete trust dashboard output."""

    report: dict[str, Any]
    tables: dict[str, pd.DataFrame]


class RegimeTrustDashboardService:
    """Build a full-universe regime trust dashboard with backfill recommendations.

    Combines coverage data, walk-forward quality metrics, and weak-regime
    diagnosis into a single ranked view that answers:
    - How many regimes are trusted / near-trusted / quality-blocked / data-starved?
    - Which regimes are closest to graduation and what do they need?
    - What is the optimal backfill plan to maximize trust expansion?
    """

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

    def build_dashboard(
        self,
        *,
        evaluation_report: dict[str, Any],
        baseline_report: dict[str, Any] | None = None,
    ) -> TrustDashboardArtifacts:
        """Build the full trust dashboard from a walk-forward evaluation report."""

        coverage_artifacts = RegimeCoverageService(
            settings=self.settings,
            calibration_config=self.calibration_config,
            forecast_repository=self.forecast_repository,
            observation_repository=self.observation_repository,
            training_repository=self.training_repository,
        ).build_report(evaluation_report=evaluation_report)

        regime_status = coverage_artifacts.tables.get("regime_status", pd.DataFrame())
        if regime_status.empty:
            return TrustDashboardArtifacts(
                report={
                    "status": "no_regime_data",
                    "universe": self._empty_universe(),
                    "tiers": self._empty_tiers(),
                    "backfill_plan": [],
                    "progress": None,
                },
                tables={"regime_status": pd.DataFrame()},
            )

        regime_status = self._enrich_regime_status(regime_status)
        tiers = self._classify_tiers(regime_status)
        backfill_plan = self._build_backfill_plan(regime_status)
        universe = self._universe_summary(regime_status, tiers)
        progress = (
            self._compute_progress(baseline_report, universe)
            if baseline_report is not None
            else None
        )

        report = {
            "status": "ok",
            "universe": universe,
            "tiers": {
                name: tier_frame.to_dict(orient="records")
                for name, tier_frame in tiers.items()
            },
            "backfill_plan": backfill_plan.head(30).to_dict(orient="records"),
            "progress": progress,
            "thresholds": {
                "min_rows": self.calibration_config.min_station_lead_history,
                "min_unique_dates": self.calibration_config.trusted_regime_min_unique_dates,
                "max_rmse_c": self.calibration_config.trusted_regime_max_rmse_c,
                "max_residual_std_c": self.calibration_config.trusted_regime_max_residual_std_c,
                "max_bucket_log_loss": self.calibration_config.trusted_regime_max_bucket_log_loss,
                "max_bucket_brier": self.calibration_config.trusted_regime_max_bucket_brier_score,
            },
        }

        tables = {
            "regime_status": regime_status,
            "backfill_plan": backfill_plan,
            **tiers,
        }
        return TrustDashboardArtifacts(report=report, tables=tables)

    def _enrich_regime_status(self, regime_status: pd.DataFrame) -> pd.DataFrame:
        """Add computed fields for tier classification and backfill priority."""
        rs = regime_status.copy()

        # Ensure numeric types
        for col in (
            "joined_rows", "joined_unique_target_dates", "missing_realized_rows",
            "walk_forward_rows", "walk_forward_unique_target_dates",
            "rows_needed_for_min_station_lead_history", "dates_needed_for_regime_trust",
        ):
            if col in rs.columns:
                rs[col] = pd.to_numeric(rs[col], errors="coerce").fillna(0).astype(int)

        for col in ("rmse", "residual_std", "bucket_log_loss", "bucket_brier_score",
                     "below_threshold_rate"):
            if col in rs.columns:
                rs[col] = pd.to_numeric(rs[col], errors="coerce")

        # Classify each regime into an actionable tier
        rs["tier"] = rs.apply(self._assign_tier, axis=1)

        # Compute a promotion priority score (lower = closer to trusted)
        rs["promotion_priority"] = rs.apply(self._promotion_priority_score, axis=1)

        # Compute what specifically blocks each regime
        rs["blocker_summary"] = rs.apply(self._blocker_summary, axis=1)

        return rs.sort_values("promotion_priority").reset_index(drop=True)

    def _assign_tier(self, row: pd.Series) -> str:
        """Assign a regime to one of five tiers."""
        trust_status = str(row.get("trust_status", ""))
        if trust_status == "trusted":
            return "trusted"

        rows_needed = int(row.get("rows_needed_for_min_station_lead_history", 99))
        dates_needed = int(row.get("dates_needed_for_regime_trust", 99))
        quality_limited = bool(row.get("quality_limited", False))
        joined_rows = int(row.get("joined_rows", 0))

        # Near-trusted: has enough data, only minor quality gaps or just needs 1-2 more dates
        if rows_needed == 0 and dates_needed <= 2 and not quality_limited:
            return "near_trusted"

        # Data-starved: primary blocker is insufficient rows/dates
        if rows_needed > 0 or dates_needed > 0:
            if quality_limited:
                return "mixed_blocked"
            return "data_starved"

        # Quality-blocked: has enough data but fails quality thresholds
        if quality_limited:
            return "quality_blocked"

        # Fallback: unknown issue
        if joined_rows == 0:
            return "no_data"
        return "data_starved"

    def _promotion_priority_score(self, row: pd.Series) -> float:
        """Score for sorting: lower = more promotable. Trusted regimes get 0."""
        tier = str(row.get("tier", ""))
        if tier == "trusted":
            return 0.0

        rows_needed = int(row.get("rows_needed_for_min_station_lead_history", 99))
        dates_needed = int(row.get("dates_needed_for_regime_trust", 99))
        quality_limited = bool(row.get("quality_limited", False))

        # Data gap component (each missing row costs 10, each missing date costs 5)
        data_score = rows_needed * 10.0 + dates_needed * 5.0

        # Quality penalty (quality-blocked regimes are harder to fix)
        quality_penalty = 0.0
        if quality_limited:
            rmse = float(row.get("rmse") or 0.0)
            rmse_limit = self.calibration_config.trusted_regime_max_rmse_c
            quality_penalty = max(0.0, (rmse - rmse_limit) * 50.0) + 100.0

        # Missing observations penalty (need obs before we can build training data)
        missing_obs = int(row.get("missing_realized_rows", 0))
        obs_penalty = missing_obs * 3.0

        return data_score + quality_penalty + obs_penalty

    def _blocker_summary(self, row: pd.Series) -> str:
        """Human-readable summary of what blocks this regime from trust."""
        tier = str(row.get("tier", ""))
        if tier == "trusted":
            return "none"

        parts: list[str] = []
        rows_needed = int(row.get("rows_needed_for_min_station_lead_history", 0))
        dates_needed = int(row.get("dates_needed_for_regime_trust", 0))
        missing_obs = int(row.get("missing_realized_rows", 0))

        if rows_needed > 0:
            parts.append(f"need {rows_needed} more rows")
        if dates_needed > 0:
            parts.append(f"need {dates_needed} more unique dates")
        if missing_obs > 0:
            parts.append(f"{missing_obs} forecasts missing observations")

        trust_failure = str(row.get("trust_failure_reason", "") or "")
        if trust_failure in ("high_rmse", "high_residual_variance", "poor_bucket_metrics"):
            rmse = row.get("rmse")
            rmse_str = f" (RMSE={rmse:.2f})" if rmse is not None and pd.notna(rmse) else ""
            parts.append(f"quality: {trust_failure}{rmse_str}")
        if trust_failure == "high_below_threshold_rate":
            rate = row.get("below_threshold_rate")
            rate_str = f" ({rate:.0%})" if rate is not None and pd.notna(rate) else ""
            parts.append(f"too many low-coverage predictions{rate_str}")

        return "; ".join(parts) if parts else "unknown"

    def _classify_tiers(self, regime_status: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Split regimes into tier DataFrames."""
        columns = [
            "regime_key", "station_code", "station_city", "lead_time_bucket",
            "tier", "promotion_priority", "blocker_summary",
            "joined_rows", "joined_unique_target_dates",
            "rows_needed_for_min_station_lead_history", "dates_needed_for_regime_trust",
            "missing_realized_rows", "rmse", "residual_std",
            "bucket_log_loss", "bucket_brier_score", "trust_failure_reason",
        ]
        available = [c for c in columns if c in regime_status.columns]

        def tier_frame(tier_name: str) -> pd.DataFrame:
            frame = regime_status[regime_status["tier"] == tier_name][available].copy()
            return frame.reset_index(drop=True)

        return {
            "trusted": tier_frame("trusted"),
            "near_trusted": tier_frame("near_trusted"),
            "data_starved": tier_frame("data_starved"),
            "quality_blocked": tier_frame("quality_blocked"),
            "mixed_blocked": tier_frame("mixed_blocked"),
            "no_data": tier_frame("no_data"),
        }

    def _build_backfill_plan(self, regime_status: pd.DataFrame) -> pd.DataFrame:
        """Generate a prioritized backfill plan for non-trusted regimes.

        Returns rows sorted by promotion_priority (most promotable first),
        filtered to regimes where additional data could help (excludes
        pure quality-blocked regimes).
        """
        candidates = regime_status[
            regime_status["tier"].isin({"near_trusted", "data_starved", "mixed_blocked", "no_data"})
        ].copy()

        if candidates.empty:
            return pd.DataFrame(columns=[
                "regime_key", "station_code", "station_city", "lead_time_bucket",
                "tier", "promotion_priority", "blocker_summary",
                "rows_needed", "dates_needed", "missing_obs",
                "recommended_action",
            ])

        candidates["rows_needed"] = candidates["rows_needed_for_min_station_lead_history"]
        candidates["dates_needed"] = candidates["dates_needed_for_regime_trust"]
        candidates["missing_obs"] = candidates["missing_realized_rows"]
        candidates["recommended_action"] = candidates.apply(self._recommend_action, axis=1)

        plan_columns = [
            "regime_key", "station_code", "station_city", "lead_time_bucket",
            "tier", "promotion_priority", "blocker_summary",
            "rows_needed", "dates_needed", "missing_obs",
            "recommended_action",
        ]
        available = [c for c in plan_columns if c in candidates.columns]
        return candidates[available].sort_values("promotion_priority").reset_index(drop=True)

    def _recommend_action(self, row: pd.Series) -> str:
        """Generate a specific recommended action for this regime."""
        tier = str(row.get("tier", ""))
        rows_needed = int(row.get("rows_needed", 0))
        dates_needed = int(row.get("dates_needed", 0))
        missing_obs = int(row.get("missing_obs", 0))

        if tier == "near_trusted":
            if dates_needed > 0:
                return f"backfill {dates_needed} more date(s) — closest to graduation"
            if missing_obs > 0:
                return f"ingest {missing_obs} missing observation(s) — forecasts already exist"
            return "re-run walk-forward evaluation — may already qualify"

        if missing_obs > 0 and missing_obs >= rows_needed:
            return f"ingest observations first ({missing_obs} missing) then re-evaluate"

        if rows_needed > 0:
            total = rows_needed + max(0, dates_needed)
            return f"backfill {total} forecast+observation pairs across {max(dates_needed, 1)} date(s)"

        if tier == "mixed_blocked":
            return "needs both more data and model quality improvement"

        return "backfill forecasts and observations"

    def _universe_summary(
        self,
        regime_status: pd.DataFrame,
        tiers: dict[str, pd.DataFrame],
    ) -> dict[str, Any]:
        """Summary statistics for the full regime universe."""
        total = len(regime_status)
        trusted_count = len(tiers.get("trusted", pd.DataFrame()))
        near_trusted_count = len(tiers.get("near_trusted", pd.DataFrame()))
        data_starved_count = len(tiers.get("data_starved", pd.DataFrame()))
        quality_blocked_count = len(tiers.get("quality_blocked", pd.DataFrame()))
        mixed_count = len(tiers.get("mixed_blocked", pd.DataFrame()))
        no_data_count = len(tiers.get("no_data", pd.DataFrame()))

        unique_stations = int(regime_status["station_code"].nunique())
        unique_lead_buckets = int(regime_status["lead_time_bucket"].nunique())
        trusted_stations = (
            regime_status[regime_status["tier"] == "trusted"]["station_code"]
            .unique()
            .tolist()
        )

        return {
            "total_regimes": total,
            "unique_stations": unique_stations,
            "unique_lead_time_buckets": unique_lead_buckets,
            "trusted_count": trusted_count,
            "near_trusted_count": near_trusted_count,
            "data_starved_count": data_starved_count,
            "quality_blocked_count": quality_blocked_count,
            "mixed_blocked_count": mixed_count,
            "no_data_count": no_data_count,
            "trust_rate": trusted_count / total if total > 0 else 0.0,
            "promotable_count": near_trusted_count + data_starved_count,
            "trusted_stations": sorted(trusted_stations),
        }

    @staticmethod
    def _compute_progress(
        baseline_report: dict[str, Any],
        current_universe: dict[str, Any],
    ) -> dict[str, Any]:
        """Compare current state against a baseline to track promotion progress."""
        baseline_universe = baseline_report.get("universe", {})
        baseline_trusted = int(baseline_universe.get("trusted_count", 0))
        current_trusted = int(current_universe.get("trusted_count", 0))
        baseline_total = int(baseline_universe.get("total_regimes", 0))
        current_total = int(current_universe.get("total_regimes", 0))
        baseline_stations = set(baseline_universe.get("trusted_stations", []))
        current_stations = set(current_universe.get("trusted_stations", []))

        return {
            "delta_trusted": current_trusted - baseline_trusted,
            "delta_total": current_total - baseline_total,
            "baseline_trust_rate": baseline_trusted / baseline_total if baseline_total > 0 else 0.0,
            "current_trust_rate": current_trusted / current_total if current_total > 0 else 0.0,
            "newly_trusted_stations": sorted(current_stations - baseline_stations),
            "lost_trusted_stations": sorted(baseline_stations - current_stations),
        }

    @staticmethod
    def _empty_universe() -> dict[str, Any]:
        return {
            "total_regimes": 0,
            "unique_stations": 0,
            "unique_lead_time_buckets": 0,
            "trusted_count": 0,
            "near_trusted_count": 0,
            "data_starved_count": 0,
            "quality_blocked_count": 0,
            "mixed_blocked_count": 0,
            "no_data_count": 0,
            "trust_rate": 0.0,
            "promotable_count": 0,
            "trusted_stations": [],
        }

    @staticmethod
    def _empty_tiers() -> dict[str, list]:
        return {
            "trusted": [],
            "near_trusted": [],
            "data_starved": [],
            "quality_blocked": [],
            "mixed_blocked": [],
            "no_data": [],
        }
