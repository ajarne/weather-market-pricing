"""Bulk backfill planner that converts trust dashboard output into targeted backfill configs.

Takes the regime trust dashboard and generates an optimal backfill plan:
station codes, date ranges, and init hours, prioritized by proximity to trust.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class BackfillTarget:
    """One station+lead_time backfill target with estimated effort."""

    station_code: str
    city: str
    lead_time_bucket: str
    regime_key: str
    tier: str
    rows_needed: int
    dates_needed: int
    missing_obs: int
    promotion_priority: float
    recommended_action: str


@dataclass
class BackfillPlan:
    """Complete backfill execution plan."""

    targets: list[BackfillTarget]
    station_codes: list[str]
    estimated_api_calls: int
    estimated_new_regimes_promotable: int
    plan_metadata: dict[str, Any] = field(default_factory=dict)


class BulkBackfillPlanner:
    """Generate targeted backfill plans from trust dashboard data.

    Given the output of RegimeTrustDashboardService, this planner:
    1. Identifies which stations need backfill (prioritized by closeness to trust)
    2. Groups by station to minimize API call overhead
    3. Computes date ranges and init hours for each station
    4. Estimates total API cost
    """

    def __init__(
        self,
        *,
        lookback_days: int = 14,
        init_hours: list[int] | None = None,
        max_stations_per_batch: int = 10,
        max_targets: int = 50,
        include_quality_blocked: bool = False,
    ) -> None:
        self.lookback_days = lookback_days
        self.init_hours = init_hours or [0, 6, 12, 18]
        self.max_stations_per_batch = max_stations_per_batch
        self.max_targets = max_targets
        self.include_quality_blocked = include_quality_blocked

    def plan_from_dashboard(
        self,
        dashboard_report: dict[str, Any],
        *,
        end_date: date | None = None,
    ) -> BackfillPlan:
        """Build a backfill plan from a trust dashboard report.

        Args:
            dashboard_report: The ``report`` dict from ``TrustDashboardArtifacts``.
            end_date: Latest date to backfill through. Defaults to yesterday.
        """
        if end_date is None:
            end_date = date.today() - timedelta(days=1)

        plan_rows = dashboard_report.get("backfill_plan", [])
        if not plan_rows:
            return BackfillPlan(
                targets=[],
                station_codes=[],
                estimated_api_calls=0,
                estimated_new_regimes_promotable=0,
                plan_metadata={"reason": "no_backfill_targets"},
            )

        targets = self._build_targets(plan_rows)
        station_codes = self._prioritized_station_codes(targets)
        api_estimate = self._estimate_api_calls(
            station_codes=station_codes,
            lookback_days=self.lookback_days,
            init_hours_count=len(self.init_hours),
        )
        promotable = sum(
            1 for t in targets
            if t.tier in ("near_trusted", "data_starved")
            and t.rows_needed <= self.lookback_days * len(self.init_hours)
        )

        return BackfillPlan(
            targets=targets,
            station_codes=station_codes,
            estimated_api_calls=api_estimate,
            estimated_new_regimes_promotable=promotable,
            plan_metadata={
                "lookback_days": self.lookback_days,
                "init_hours": self.init_hours,
                "end_date": end_date.isoformat(),
                "start_date": (end_date - timedelta(days=self.lookback_days - 1)).isoformat(),
                "max_stations_per_batch": self.max_stations_per_batch,
                "total_targets": len(targets),
                "unique_stations": len(station_codes),
            },
        )

    def plan_from_dataframe(
        self,
        backfill_frame: pd.DataFrame,
        *,
        end_date: date | None = None,
    ) -> BackfillPlan:
        """Build a backfill plan from the backfill_plan DataFrame."""
        if backfill_frame.empty:
            return BackfillPlan(
                targets=[],
                station_codes=[],
                estimated_api_calls=0,
                estimated_new_regimes_promotable=0,
                plan_metadata={"reason": "empty_frame"},
            )

        rows = backfill_frame.to_dict(orient="records")
        return self.plan_from_dashboard(
            {"backfill_plan": rows},
            end_date=end_date,
        )

    def generate_targeted_backfill_args(
        self,
        plan: BackfillPlan,
        *,
        end_date: date | None = None,
        batch_days: int = 7,
    ) -> dict[str, Any]:
        """Generate arguments suitable for ``targeted_backfill.run()``.

        Returns a dict that can be spread into the targeted_backfill pipeline.
        """
        if end_date is None:
            end_date = date.today() - timedelta(days=1)

        start_date = end_date - timedelta(days=self.lookback_days - 1)

        return {
            "station_codes": plan.station_codes[:self.max_stations_per_batch],
            "start_date": start_date,
            "end_date": end_date,
            "lookback_days": 2,
            "init_hours": self.init_hours,
            "with_observations": True,
            "rebuild_training": True,
            "batch_days": batch_days,
            "station_batch_size": self.max_stations_per_batch,
            "continue_on_error": True,
        }

    def _build_targets(self, plan_rows: list[dict[str, Any]]) -> list[BackfillTarget]:
        """Convert raw dashboard plan rows into BackfillTarget objects."""
        targets: list[BackfillTarget] = []
        for row in plan_rows:
            tier = str(row.get("tier", ""))

            # Skip quality-blocked unless explicitly included
            if tier == "quality_blocked" and not self.include_quality_blocked:
                continue

            targets.append(BackfillTarget(
                station_code=str(row.get("station_code", "")),
                city=str(row.get("station_city", "")),
                lead_time_bucket=str(row.get("lead_time_bucket", "")),
                regime_key=str(row.get("regime_key", "")),
                tier=tier,
                rows_needed=int(row.get("rows_needed", 0)),
                dates_needed=int(row.get("dates_needed", 0)),
                missing_obs=int(row.get("missing_obs", 0)),
                promotion_priority=float(row.get("promotion_priority", 999.0)),
                recommended_action=str(row.get("recommended_action", "")),
            ))

            if len(targets) >= self.max_targets:
                break

        return targets

    def _prioritized_station_codes(self, targets: list[BackfillTarget]) -> list[str]:
        """Deduplicate station codes, preserving priority order."""
        seen: set[str] = set()
        result: list[str] = []
        for target in targets:
            code = target.station_code.upper()
            if code and code not in seen:
                seen.add(code)
                result.append(code)
        return result

    @staticmethod
    def _estimate_api_calls(
        *,
        station_codes: list[str],
        lookback_days: int,
        init_hours_count: int,
    ) -> int:
        """Rough estimate of Open-Meteo API calls for the backfill."""
        return len(station_codes) * lookback_days * init_hours_count
