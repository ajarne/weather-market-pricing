"""RJTT-first timing, stability, and city-by-city promotion template reporting."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, ClassVar
from zoneinfo import ZoneInfo

import pandas as pd

from weather_polymarket_bot.domain.models import MarketSignal
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)
from weather_polymarket_bot.services.signal_simulation_service import (
    SignalSimulationService,
)


class RegimeExpansionTemplateService:
    """Build RJTT-first timing/stability reports and next-candidate rankings."""

    SNAPSHOT_BUCKET_ORDER: ClassVar[list[str]] = [
        "prior_day",
        "early_morning",
        "later_morning",
        "midday",
        "afternoon_or_late",
        "post_target",
    ]

    def build_focus_history_frames(
        self,
        *,
        focus_regime: str,
        signal_history: list[MarketSignal],
        simulation_service: SignalSimulationService,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Turn stored signal history into per-snapshot and per-opportunity frames."""

        snapshot_rows: list[dict[str, Any]] = []
        opportunity_rows: list[dict[str, Any]] = []
        for signal in signal_history:
            regime_key = self._regime_key(signal)
            if regime_key != focus_regime:
                continue
            decisions = simulation_service.evaluate_signal(signal)
            if not decisions:
                continue
            local_time = self._local_time(signal)
            target_date = signal.feature_snapshot.target_date
            snapshot_bucket = self._snapshot_bucket(
                local_date=local_time.date(),
                target_date=target_date,
                hour=local_time.hour,
            )
            blocked_reason_counts = Counter(
                str(item["blocked_reason"])
                for item in decisions
                if item.get("blocked_reason")
            )
            positive_net_ev_count = sum(
                1
                for item in decisions
                if self._positive_net_ev(item.get("selected_net_ev"))
            )
            positive_net_ev_executable_count = sum(
                1
                for item in decisions
                if self._positive_net_ev(item.get("selected_net_ev"))
                and bool(item.get("selected_side_executable"))
            )
            allowed_trade_count = sum(1 for item in decisions if bool(item.get("trade_allowed")))
            eliminated_bucket_count = sum(
                1
                for outcome in signal.outcomes
                if "eliminated_by_observation" in outcome.reasons
            )
            snapshot_rows.append(
                {
                    "run_timestamp": signal.created_at.astimezone(UTC).isoformat(),
                    "market_group_id": signal.market_group_id,
                    "question": signal.question,
                    "target_date": target_date.isoformat(),
                    "station_code": signal.feature_snapshot.station_code,
                    "city": signal.feature_snapshot.metadata.get("city"),
                    "regime_key": regime_key,
                    "evaluation_local_time": local_time.isoformat(),
                    "evaluation_local_hour": float(local_time.hour),
                    "evaluation_day_relation": self._day_relation(
                        local_date=local_time.date(),
                        target_date=target_date,
                    ),
                    "evaluation_snapshot_bucket": snapshot_bucket,
                    "total_bucket_count": len(signal.outcomes),
                    "eliminated_bucket_count": eliminated_bucket_count,
                    "feasible_bucket_count": max(0, len(signal.outcomes) - eliminated_bucket_count),
                    "positive_net_ev_count": positive_net_ev_count,
                    "positive_net_ev_executable_count": positive_net_ev_executable_count,
                    "simulated_trade_count": allowed_trade_count,
                    "blocked_reason_counts": json.dumps(dict(blocked_reason_counts)),
                }
            )
            for decision in decisions:
                opportunity_rows.append(
                    {
                        "run_timestamp": signal.created_at.astimezone(UTC).isoformat(),
                        "market_group_id": signal.market_group_id,
                        "question": signal.question,
                        "target_date": target_date.isoformat(),
                        "station_code": signal.feature_snapshot.station_code,
                        "city": signal.feature_snapshot.metadata.get("city"),
                        "regime_key": regime_key,
                        "evaluation_local_time": local_time.isoformat(),
                        "evaluation_day_relation": self._day_relation(
                            local_date=local_time.date(),
                            target_date=target_date,
                        ),
                        "evaluation_snapshot_bucket": snapshot_bucket,
                        "outcome_label": decision.get("outcome_label"),
                        "selected_direction": decision.get("selected_direction"),
                        "selected_net_ev": decision.get("selected_net_ev"),
                        "selected_relative_edge": decision.get("selected_relative_edge"),
                        "selected_side_executable": bool(
                            decision.get("selected_side_executable")
                        ),
                        "trade_allowed": bool(decision.get("trade_allowed")),
                        "blocked_reason": decision.get("blocked_reason"),
                        "positive_net_ev": self._positive_net_ev(
                            decision.get("selected_net_ev")
                        ),
                        "positive_net_ev_executable": (
                            self._positive_net_ev(decision.get("selected_net_ev"))
                            and bool(decision.get("selected_side_executable"))
                        ),
                    }
                )
        snapshots_frame = pd.DataFrame(snapshot_rows)
        if not snapshots_frame.empty:
            snapshots_frame = snapshots_frame.sort_values("run_timestamp").reset_index(drop=True)
        opportunities_frame = pd.DataFrame(opportunity_rows)
        if not opportunities_frame.empty:
            opportunities_frame = opportunities_frame.sort_values(
                ["run_timestamp", "outcome_label"]
            ).reset_index(drop=True)
        return snapshots_frame, opportunities_frame

    def build_timing_report(
        self,
        *,
        focus_regime: str,
        snapshots_frame: pd.DataFrame,
        opportunities_frame: pd.DataFrame,
    ) -> dict[str, Any]:
        """Summarize RJTT timing by prior-day / morning / midday style buckets."""

        if snapshots_frame.empty:
            return {
                "status": "no_history",
                "focus_regime": focus_regime,
            }
        current_target_date = str(snapshots_frame["target_date"].max())
        current_target = snapshots_frame.loc[
            snapshots_frame["target_date"].astype(str) == current_target_date
        ].copy()
        current_opportunities = opportunities_frame.loc[
            opportunities_frame["target_date"].astype(str) == current_target_date
        ].copy()
        current_by_bucket = self._bucket_summary(
            snapshots_frame=current_target,
            opportunities_frame=current_opportunities,
        )
        historical_by_bucket = self._bucket_summary(
            snapshots_frame=snapshots_frame,
            opportunities_frame=opportunities_frame,
        )
        sequence = current_target.sort_values("evaluation_local_time").to_dict(orient="records")
        earliest_later_delta = self._earliest_vs_latest_delta(current_by_bucket)
        missing_buckets = [
            bucket
            for bucket in self.SNAPSHOT_BUCKET_ORDER
            if bucket not in {item["evaluation_snapshot_bucket"] for item in current_by_bucket}
        ]
        return {
            "status": "ok",
            "focus_regime": focus_regime,
            "current_target_date": current_target_date,
            "snapshot_bucket_definitions": {
                "prior_day": "Station-local calendar day before settlement date.",
                "early_morning": "Settlement day, local 00:00-05:59.",
                "later_morning": "Settlement day, local 06:00-10:59.",
                "midday": "Settlement day, local 11:00-13:59.",
                "afternoon_or_late": "Settlement day, local 14:00 onward.",
                "post_target": "Any snapshot after the settlement day.",
            },
            "history_coverage": {
                "snapshot_count": int(snapshots_frame["run_timestamp"].nunique()),
                "unique_target_dates": int(snapshots_frame["target_date"].nunique()),
                "observed_snapshot_buckets": [
                    item["evaluation_snapshot_bucket"] for item in historical_by_bucket
                ],
            },
            "current_target_by_snapshot_bucket": current_by_bucket,
            "all_history_by_snapshot_bucket": historical_by_bucket,
            "current_target_time_sequence": sequence,
            "current_target_missing_snapshot_buckets": missing_buckets,
            "earliest_vs_latest_delta": earliest_later_delta,
        }

    def build_stability_report(
        self,
        *,
        focus_regime: str,
        snapshots_frame: pd.DataFrame,
        opportunities_frame: pd.DataFrame,
    ) -> dict[str, Any]:
        """Summarize whether RJTT opportunities recur and persist across snapshots."""

        if snapshots_frame.empty or opportunities_frame.empty:
            return {
                "status": "no_history",
                "focus_regime": focus_regime,
            }
        current_target_date = str(snapshots_frame["target_date"].max())
        current_opportunities = opportunities_frame.loc[
            opportunities_frame["target_date"].astype(str) == current_target_date
        ].copy()
        current_positive = current_opportunities.loc[
            current_opportunities["positive_net_ev_executable"].fillna(False)
        ].copy()
        recurring_current = self._recurring_outcomes(current_positive)
        recurring_history = self._recurring_outcomes(
            opportunities_frame.loc[
                opportunities_frame["positive_net_ev_executable"].fillna(False)
            ].copy()
        )
        per_target = self._per_target_date_summary(opportunities_frame)
        return {
            "status": "ok",
            "focus_regime": focus_regime,
            "current_target_date": current_target_date,
            "current_target": {
                "snapshot_count": int(current_opportunities["run_timestamp"].nunique()),
                "positive_net_ev_executable_count": int(current_positive.shape[0]),
                "allowed_trade_count": int(
                    current_opportunities["trade_allowed"].fillna(False).sum()
                ),
                "recurring_outcomes": recurring_current,
                "stable_recurring_outcome_count": len(recurring_current),
                "material_persistence_detected": any(
                    (item.get("snapshot_count", 0) >= 2)
                    and (item.get("persistence_minutes", 0.0) >= 60.0)
                    for item in recurring_current
                ),
            },
            "historical_regime": {
                "snapshot_count": int(opportunities_frame["run_timestamp"].nunique()),
                "target_date_count": int(opportunities_frame["target_date"].nunique()),
                "recurring_outcomes": recurring_history,
                "per_target_date": per_target,
            },
        }

    def build_candidate_ranking(
        self,
        *,
        current_signals: list[MarketSignal],
        current_decisions: list[dict[str, Any]],
        focus_regime: str,
        exclude_station_codes: list[str] | None = None,
    ) -> tuple[dict[str, Any], pd.DataFrame]:
        """Rank covered non-focus regimes by coverage, confidence, opportunity, timing."""

        frame = pd.DataFrame(current_decisions)
        if frame.empty:
            return {
                "status": "no_current_decisions",
                "focus_regime": focus_regime,
            }, pd.DataFrame()
        excluded = {code.upper() for code in exclude_station_codes or []}
        working = frame.copy()
        for column in (
            "station_row_count",
            "station_unique_dates",
            "regime_row_count",
            "regime_unique_dates",
        ):
            working[column] = (
                pd.to_numeric(working.get(column), errors="coerce").fillna(0).astype(int)
            )
        working["selected_net_ev"] = pd.to_numeric(
            working.get("selected_net_ev"), errors="coerce"
        )
        working["selected_side_executable"] = working["selected_side_executable"].fillna(False)
        working = working.loc[
            (working["station_row_count"] > 0)
            & (working["regime_row_count"] > 0)
            & (~working["station_code"].astype(str).str.upper().isin(excluded))
            & (working["regime_key"].astype(str) != focus_regime)
        ].copy()
        if working.empty:
            return {
                "status": "no_covered_candidates",
                "focus_regime": focus_regime,
                "excluded_station_codes": sorted(excluded),
            }, pd.DataFrame()
        signal_timing = self._signal_timing_map(current_signals)
        rows: list[dict[str, Any]] = []
        for regime_key, group in working.groupby("regime_key", dropna=False):
            positive_ev_mask = group["selected_net_ev"].fillna(0.0) > 0.0
            executable_positive_mask = positive_ev_mask & group["selected_side_executable"].astype(
                bool
            )
            blocked_reasons = (
                group["blocked_reason"].dropna().astype(str).value_counts().sort_values(
                    ascending=False
                )
            )
            timing_payload = signal_timing.get(str(regime_key), {})
            coverage_score = min(int(group["regime_row_count"].max()), 100) / 5.0 + min(
                int(group["regime_unique_dates"].max()), 30
            )
            confidence_score = (
                20.0
                if str(group["regime_trust_status"].iloc[0]) == "trusted"
                else 8.0
                if str(group["model_confidence_flag"].iloc[0]) == "medium"
                else 4.0
                if str(group["model_confidence_flag"].iloc[0]) == "low"
                else 0.0
            )
            executable_score = (
                12.0 * int(executable_positive_mask.sum())
                + 20.0 * int(group["trade_allowed"].fillna(False).sum())
                + max(float(group["selected_net_ev"].max() or 0.0), 0.0) * 10.0
            )
            timing_score = float(timing_payload.get("feasible_bucket_fraction", 0.0)) * 10.0
            quality_penalty = (
                20.0
                if str(group["trust_limitation_class"].iloc[0]) == "quality_limited"
                else 0.0
            )
            ranking_score = coverage_score + confidence_score + executable_score + timing_score
            ranking_score -= quality_penalty
            rows.append(
                {
                    "regime_key": str(regime_key),
                    "station_code": str(group["station_code"].dropna().astype(str).iloc[0]),
                    "city": str(group["city"].dropna().astype(str).iloc[0]),
                    "station_row_count": int(group["station_row_count"].max()),
                    "station_unique_dates": int(group["station_unique_dates"].max()),
                    "regime_row_count": int(group["regime_row_count"].max()),
                    "regime_unique_dates": int(group["regime_unique_dates"].max()),
                    "regime_trust_status": str(group["regime_trust_status"].iloc[0]),
                    "model_confidence_flag": str(group["model_confidence_flag"].iloc[0]),
                    "trust_limitation_class": str(group["trust_limitation_class"].iloc[0]),
                    "trust_failure_reason": str(group["trust_failure_reason"].iloc[0]),
                    "positive_net_ev_count": int(positive_ev_mask.sum()),
                    "positive_net_ev_executable_count": int(executable_positive_mask.sum()),
                    "allowed_trade_count": int(group["trade_allowed"].fillna(False).sum()),
                    "max_selected_net_ev": self._float_or_none(group["selected_net_ev"].max()),
                    "average_positive_net_ev": self._float_or_none(
                        group.loc[positive_ev_mask, "selected_net_ev"].mean()
                    ),
                    "current_feasible_bucket_count": int(
                        timing_payload.get("feasible_bucket_count", 0)
                    ),
                    "current_total_bucket_count": int(
                        timing_payload.get("total_bucket_count", 0)
                    ),
                    "current_snapshot_bucket": timing_payload.get("evaluation_snapshot_bucket"),
                    "timing_viability": timing_payload.get("timing_viability"),
                    "top_blocked_reasons": [
                        {"reason": str(reason), "count": int(count)}
                        for reason, count in blocked_reasons.head(3).items()
                    ],
                    "promotion_category": self._promotion_category(
                        regime_trust_status=str(group["regime_trust_status"].iloc[0]),
                        trust_limitation_class=str(group["trust_limitation_class"].iloc[0]),
                        model_confidence_flag=str(group["model_confidence_flag"].iloc[0]),
                    ),
                    "ranking_score": round(ranking_score, 4),
                }
            )
        ranking_frame = pd.DataFrame(rows).sort_values(
            ["ranking_score", "positive_net_ev_executable_count", "regime_row_count"],
            ascending=[False, False, False],
        )
        ranking_frame.insert(0, "rank", range(1, len(ranking_frame) + 1))
        report = {
            "status": "ok",
            "focus_regime": focus_regime,
            "excluded_station_codes": sorted(excluded),
            "ranking_basis": {
                "coverage": "nonzero active-source station/regime history only",
                "confidence": "regime trust status plus model confidence flag",
                "opportunity": "positive-net-EV executable rows and allowed simulated trades",
                "timing": "current feasible-bucket fraction and snapshot bucket",
            },
            "candidates": ranking_frame.head(10).to_dict(orient="records"),
        }
        return report, ranking_frame

    def build_promotion_checklist(
        self,
        *,
        focus_regime: str,
        focus_summary: dict[str, Any],
        timing_report: dict[str, Any],
        stability_report: dict[str, Any],
    ) -> dict[str, Any]:
        """Return a reusable city-by-city promotion checklist plus RJTT status."""

        coverage = focus_summary.get("coverage_and_quality", {})
        current_timing = focus_summary.get("current_timing", {})
        effective_row_count = max(
            int(coverage.get("joined_rows", 0) or 0),
            int(coverage.get("regime_row_count", 0) or 0),
            int(coverage.get("walk_forward_rows", 0) or 0),
        )
        effective_unique_dates = max(
            int(coverage.get("joined_unique_target_dates", 0) or 0),
            int(coverage.get("regime_unique_dates", 0) or 0),
            int(coverage.get("walk_forward_unique_target_dates", 0) or 0),
        )
        checklist = [
            {
                "criterion": "coverage",
                "rule": "Nonzero active-source history, regime rows >= 8, unique dates >= 6.",
                "pass": bool(effective_row_count >= 8)
                and bool(effective_unique_dates >= 6),
            },
            {
                "criterion": "out_of_sample_quality",
                "rule": "Trusted regime status or walk-forward metrics within trusted guardrails.",
                "pass": str(coverage.get("trust_status")) == "trusted",
            },
            {
                "criterion": "executable_opportunity",
                "rule": (
                    "At least one executable positive-net-EV outcome appears in "
                    "current or recent snapshots."
                ),
                "pass": any(
                    item.get("average_positive_net_ev_executable_count", 0.0) > 0.0
                    for item in timing_report.get("all_history_by_snapshot_bucket", [])
                ),
            },
            {
                "criterion": "timing_profile",
                "rule": (
                    "Earlier snapshots preserve enough feasible buckets to make "
                    "monitoring/trading practical."
                ),
                "pass": bool(current_timing.get("feasible_bucket_count", 0) >= 2)
                or bool(timing_report.get("earliest_vs_latest_delta", {}).get("material_gain")),
            },
            {
                "criterion": "repeated_simulation_evidence",
                "rule": (
                    "The same outcome-direction recurs across at least two "
                    "snapshots with positive EV."
                ),
                "pass": bool(
                    stability_report.get("current_target", {}).get(
                        "stable_recurring_outcome_count", 0
                    )
                    > 0
                ),
            },
        ]
        return {
            "status": "ok",
            "focus_regime": focus_regime,
            "current_status": {
                "trust_status": coverage.get("trust_status"),
                "current_feasible_bucket_count": current_timing.get("feasible_bucket_count"),
                "current_positive_ev_executable_count": focus_summary.get(
                    "positive_ev_executable_count"
                ),
                "current_allowed_trade_count": focus_summary.get("allowed_trade_count"),
            },
            "promotion_checklist": checklist,
            "recommended_city_by_city_method": [
                "Confirm nonzero active-source coverage and enough unique target dates.",
                "Require walk-forward quality strong enough to avoid quality-limited status.",
                "Verify executable positive-net-EV outcomes on real books, not headline quotes.",
                (
                    "Measure timing viability across prior-day, early-morning, "
                    "later-morning, and midday snapshots."
                ),
                "Require repeated simulation evidence across snapshots before promotion.",
            ],
        }

    def write_json(self, payload: dict[str, Any], path: str) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def write_csv(self, frame: pd.DataFrame, path: str) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_path, index=False)

    @classmethod
    def _bucket_summary(
        cls,
        *,
        snapshots_frame: pd.DataFrame,
        opportunities_frame: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        if snapshots_frame.empty:
            return []
        opportunity_working = opportunities_frame.copy()
        if not opportunity_working.empty:
            opportunity_working["positive_net_ev"] = opportunity_working[
                "positive_net_ev"
            ].fillna(False)
            opportunity_working["positive_net_ev_executable"] = opportunity_working[
                "positive_net_ev_executable"
            ].fillna(False)
            opportunity_working["trade_allowed"] = opportunity_working["trade_allowed"].fillna(
                False
            )
        rows: list[dict[str, Any]] = []
        grouped = snapshots_frame.groupby("evaluation_snapshot_bucket", dropna=False)
        for bucket_name, bucket_frame in grouped:
            bucket_opportunities = opportunity_working.loc[
                opportunity_working["evaluation_snapshot_bucket"] == bucket_name
            ].copy()
            blocked_reasons = (
                bucket_opportunities["blocked_reason"].dropna().astype(str).value_counts()
            )
            rows.append(
                {
                    "evaluation_snapshot_bucket": str(bucket_name),
                    "snapshot_count": int(bucket_frame["run_timestamp"].nunique()),
                    "unique_target_dates": int(bucket_frame["target_date"].nunique()),
                    "average_feasible_bucket_count": float(
                        bucket_frame["feasible_bucket_count"].mean()
                    ),
                    "average_positive_net_ev_count": float(
                        bucket_frame["positive_net_ev_count"].mean()
                    ),
                    "average_positive_net_ev_executable_count": float(
                        bucket_frame["positive_net_ev_executable_count"].mean()
                    ),
                    "average_simulated_trade_count": float(
                        bucket_frame["simulated_trade_count"].mean()
                    ),
                    "blocked_reason_counts": {
                        str(reason): int(count)
                        for reason, count in blocked_reasons.head(5).items()
                    },
                }
            )
        order = {name: index for index, name in enumerate(cls.SNAPSHOT_BUCKET_ORDER)}
        rows.sort(key=lambda item: order.get(item["evaluation_snapshot_bucket"], 999))
        return rows

    def _earliest_vs_latest_delta(self, bucket_rows: list[dict[str, Any]]) -> dict[str, Any]:
        if len(bucket_rows) < 2:
            return {
                "material_gain": False,
                "reason": "insufficient_snapshot_buckets",
            }
        earliest = bucket_rows[0]
        latest = bucket_rows[-1]
        feasible_delta = (
            float(earliest["average_feasible_bucket_count"])
            - float(latest["average_feasible_bucket_count"])
        )
        positive_ev_delta = (
            float(earliest["average_positive_net_ev_executable_count"])
            - float(latest["average_positive_net_ev_executable_count"])
        )
        trade_delta = (
            float(earliest["average_simulated_trade_count"])
            - float(latest["average_simulated_trade_count"])
        )
        return {
            "earliest_bucket": earliest["evaluation_snapshot_bucket"],
            "latest_bucket": latest["evaluation_snapshot_bucket"],
            "feasible_bucket_delta": feasible_delta,
            "positive_net_ev_executable_delta": positive_ev_delta,
            "simulated_trade_delta": trade_delta,
            "material_gain": bool(
                feasible_delta >= 1.0 or positive_ev_delta >= 1.0 or trade_delta >= 1.0
            ),
        }

    @staticmethod
    def _recurring_outcomes(frame: pd.DataFrame) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        working = frame.copy()
        rows: list[dict[str, Any]] = []
        grouped = working.groupby(
            ["target_date", "outcome_label", "selected_direction"], dropna=False
        )
        for keys, group in grouped:
            target_date, outcome_label, selected_direction = keys
            snapshot_count = int(group["run_timestamp"].nunique())
            if snapshot_count <= 1:
                continue
            local_times = pd.to_datetime(group["evaluation_local_time"])
            first_seen = local_times.min()
            last_seen = local_times.max()
            persistence_minutes = float(
                (last_seen.to_pydatetime() - first_seen.to_pydatetime()).total_seconds() / 60.0
            )
            rows.append(
                {
                    "target_date": str(target_date),
                    "outcome_label": str(outcome_label),
                    "selected_direction": str(selected_direction),
                    "snapshot_count": snapshot_count,
                    "first_seen_local_time": first_seen.isoformat(),
                    "last_seen_local_time": last_seen.isoformat(),
                    "persistence_minutes": persistence_minutes,
                    "average_selected_net_ev": float(
                        pd.to_numeric(group["selected_net_ev"], errors="coerce").mean()
                    ),
                    "net_ev_std": RegimeExpansionTemplateService._float_or_none(
                        pd.to_numeric(group["selected_net_ev"], errors="coerce").std()
                    ),
                    "max_selected_net_ev": float(
                        pd.to_numeric(group["selected_net_ev"], errors="coerce").max()
                    ),
                    "trade_allowed_count": int(group["trade_allowed"].fillna(False).sum()),
                }
            )
        rows.sort(key=lambda item: (-item["snapshot_count"], -item["max_selected_net_ev"]))
        return rows

    @staticmethod
    def _per_target_date_summary(frame: pd.DataFrame) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        rows: list[dict[str, Any]] = []
        grouped = frame.groupby("target_date", dropna=False)
        for target_date, group in grouped:
            positive = group["positive_net_ev_executable"].fillna(False)
            rows.append(
                {
                    "target_date": str(target_date),
                    "snapshot_count": int(group["run_timestamp"].nunique()),
                    "positive_net_ev_executable_count": int(positive.sum()),
                    "allowed_trade_count": int(group["trade_allowed"].fillna(False).sum()),
                    "max_selected_net_ev": RegimeExpansionTemplateService._float_or_none(
                        pd.to_numeric(group["selected_net_ev"], errors="coerce").max()
                    ),
                }
            )
        rows.sort(key=lambda item: item["target_date"])
        return rows

    @staticmethod
    def _promotion_category(
        *,
        regime_trust_status: str,
        trust_limitation_class: str,
        model_confidence_flag: str,
    ) -> str:
        if regime_trust_status == "trusted":
            return "trusted_candidate"
        if trust_limitation_class == "quality_limited":
            return "quality_limited_monitor"
        if model_confidence_flag == "low":
            return "covered_low_confidence"
        return "covered_monitor_only"

    def _signal_timing_map(self, current_signals: list[MarketSignal]) -> dict[str, dict[str, Any]]:
        rows: dict[str, dict[str, Any]] = {}
        for signal in current_signals:
            regime_key = self._regime_key(signal)
            local_time = self._local_time(signal)
            total_bucket_count = len(signal.outcomes)
            eliminated_bucket_count = sum(
                1
                for outcome in signal.outcomes
                if "eliminated_by_observation" in outcome.reasons
            )
            feasible_bucket_count = max(0, total_bucket_count - eliminated_bucket_count)
            rows[regime_key] = {
                "market_group_id": signal.market_group_id,
                "evaluation_local_time": local_time.isoformat(),
                "evaluation_snapshot_bucket": self._snapshot_bucket(
                    local_date=local_time.date(),
                    target_date=signal.feature_snapshot.target_date,
                    hour=local_time.hour,
                ),
                "total_bucket_count": total_bucket_count,
                "feasible_bucket_count": feasible_bucket_count,
                "feasible_bucket_fraction": (
                    0.0 if total_bucket_count <= 0 else feasible_bucket_count / total_bucket_count
                ),
                "timing_viability": (
                    "good"
                    if feasible_bucket_count >= 5
                    else "moderate"
                    if feasible_bucket_count >= 3
                    else "late"
                ),
            }
        return rows

    @staticmethod
    def _regime_key(signal: MarketSignal) -> str:
        lead_time_hours = signal.feature_snapshot.features.get("lead_time_hours", 0.0)
        return (
            f"{signal.feature_snapshot.station_code}|"
            f"{BucketProbabilityModel.lead_time_bucket_label(lead_time_hours)}"
        )

    @staticmethod
    def _local_time(signal: MarketSignal) -> datetime:
        timezone_name = str(signal.feature_snapshot.metadata.get("station_timezone", "UTC"))
        try:
            return signal.created_at.astimezone(ZoneInfo(timezone_name))
        except Exception:
            return signal.created_at.astimezone(UTC)

    @staticmethod
    def _day_relation(*, local_date: date, target_date: date) -> str:
        if local_date < target_date:
            return "prior_day"
        if local_date == target_date:
            return "same_day"
        return "post_target"

    def _snapshot_bucket(self, *, local_date: date, target_date: date, hour: int) -> str:
        if local_date < target_date:
            return "prior_day"
        if local_date > target_date:
            return "post_target"
        if hour < 6:
            return "early_morning"
        if hour < 11:
            return "later_morning"
        if hour < 14:
            return "midday"
        return "afternoon_or_late"

    @staticmethod
    def _positive_net_ev(value: Any) -> bool:
        try:
            return value is not None and float(value) > 0.0
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _float_or_none(value: Any) -> float | None:
        if value is None or pd.isna(value):
            return None
        return float(value)
