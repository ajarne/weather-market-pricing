"""Focused timing and stability analysis for a promoted trusted regime."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from weather_polymarket_bot.domain.models import MarketSignal, WeatherMarket


class RegimeFocusAnalysisService:
    """Build a focused trusted-regime report for daily simulation review."""

    def build_report(
        self,
        *,
        run_timestamp: datetime,
        focus_regime: str,
        monitor_regimes: list[str],
        signals: list[MarketSignal],
        decisions: list[dict[str, Any]],
        live_summary: dict[str, Any],
        backtest_summary: dict[str, Any],
        monitor_report: dict[str, Any],
        market_lookup: dict[str, WeatherMarket],
        regime_context: dict[str, Any] | None,
        historical_focus_context: dict[str, Any] | None,
        timing_history_path: str,
        opportunity_history_path: str,
    ) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        decision_frame = pd.DataFrame(decisions)
        focus_frame = self._filter_regime(decision_frame, focus_regime)
        monitor_frame = self._filter_regimes(decision_frame, monitor_regimes)
        timing_frame = self._timing_frame(
            run_timestamp=run_timestamp,
            signals=signals,
            focus_regime=focus_regime,
            monitor_regimes=monitor_regimes,
        )
        timing_history = self._history_with_current(timing_frame, timing_history_path)
        opportunity_frame = self._opportunity_frame(
            run_timestamp=run_timestamp,
            frame=focus_frame,
            market_lookup=market_lookup,
        )
        opportunity_history = self._history_with_current(
            opportunity_frame,
            opportunity_history_path,
        )

        focus_summary = self._focus_summary(
            frame=focus_frame,
            timing_frame=self._filter_regime(timing_frame, focus_regime),
            regime_context=regime_context,
            historical_focus_context=(
                None
                if historical_focus_context is None
                else historical_focus_context.get(focus_regime)
            ),
        )
        monitor_summaries = [
            self._monitor_summary(
                frame=self._filter_regime(monitor_frame, regime_key),
                regime_key=regime_key,
                historical_focus_context=(
                    None
                    if historical_focus_context is None
                    else historical_focus_context.get(regime_key)
                ),
            )
            for regime_key in monitor_regimes
        ]

        report = {
            "status": "ok",
            "run_timestamp": run_timestamp.astimezone(UTC).isoformat(),
            "focus_regime": focus_regime,
            "monitor_regimes": monitor_regimes,
            "policy_state": {
                "focus_lane": "trusted",
                "monitor_lane": "monitor_only",
            },
            "focus_regime_current": focus_summary,
            "monitor_regime_current": monitor_summaries,
            "live_simulation": {
                "overall": live_summary,
                "focus_allowed_trade_count": int(
                    focus_frame["trade_allowed"].fillna(False).sum()
                )
                if not focus_frame.empty
                else 0,
                "focus_allowed_regimes": self._allowed_regimes(decision_frame),
            },
            "backtest_simulation": {
                "overall": backtest_summary,
                "focus_regime_result": self._focus_backtest_summary(
                    backtest_summary,
                    focus_regime=focus_regime,
                ),
            },
            "monitoring": monitor_report,
            "recommendation": self._recommendation(
                focus_summary=focus_summary,
                monitor_summaries=monitor_summaries,
            ),
        }
        report["focus_regime_current"]["timing_history"] = self._timing_history_summary(
            timing_history,
            focus_regime=focus_regime,
        )
        report["focus_regime_current"]["stability_history"] = self._stability_summary(
            opportunity_history
        )
        return (
            report,
            self._relevant_decisions(focus_frame, monitor_frame),
            timing_frame,
            opportunity_frame,
        )

    def write_artifacts(
        self,
        *,
        report: dict[str, Any],
        decisions_frame: pd.DataFrame,
        timing_frame: pd.DataFrame,
        opportunity_frame: pd.DataFrame,
        report_path: str,
        decisions_csv_path: str,
        timing_csv_path: str,
        timing_history_path: str,
        opportunity_history_path: str,
    ) -> None:
        report_file = Path(report_path)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        self._write_csv(decisions_frame, decisions_csv_path)
        self._write_csv(timing_frame, timing_csv_path)
        self._append_history(timing_frame, timing_history_path)
        self._append_history(opportunity_frame, opportunity_history_path)

    @staticmethod
    def _filter_regime(frame: pd.DataFrame, regime_key: str) -> pd.DataFrame:
        if frame.empty or "regime_key" not in frame.columns:
            return pd.DataFrame()
        return frame.loc[frame["regime_key"] == regime_key].copy()

    @staticmethod
    def _filter_regimes(frame: pd.DataFrame, regime_keys: list[str]) -> pd.DataFrame:
        if frame.empty or "regime_key" not in frame.columns or not regime_keys:
            return pd.DataFrame()
        return frame.loc[frame["regime_key"].isin(regime_keys)].copy()

    def _focus_summary(
        self,
        *,
        frame: pd.DataFrame,
        timing_frame: pd.DataFrame,
        regime_context: dict[str, Any] | None,
        historical_focus_context: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if frame.empty:
            return {"row_count": 0}
        positive_ev = pd.to_numeric(frame.get("selected_net_ev"), errors="coerce").fillna(0.0) > 0
        executable = frame.get("selected_side_executable", False).fillna(False)
        allowed = frame.get("trade_allowed", False).fillna(False)
        current_timing = timing_frame.iloc[0].to_dict() if not timing_frame.empty else {}
        live_coverage = self._live_coverage_context(frame)
        coverage_payload = dict(regime_context or {})
        for key, value in live_coverage.items():
            if value is not None:
                coverage_payload.setdefault(key, value)
        return {
            "station_code": str(frame["station_code"].iloc[0]),
            "city": str(frame["city"].iloc[0]),
            "target_date": str(frame["target_date"].iloc[0]),
            "row_count": len(frame),
            "positive_ev_executable_count": int((positive_ev & executable).sum()),
            "allowed_trade_count": int(allowed.sum()),
            "blocked_reason_counts": self._value_counts(frame, "blocked_reason"),
            "selected_direction_counts": self._value_counts(frame, "selected_direction"),
            "average_selected_net_ev": self._float_or_none(
                pd.to_numeric(frame["selected_net_ev"], errors="coerce").mean()
            ),
            "max_selected_net_ev": self._float_or_none(
                pd.to_numeric(frame["selected_net_ev"], errors="coerce").max()
            ),
            "current_timing": current_timing,
            "coverage_and_quality": coverage_payload,
            "historical_focus_context": historical_focus_context or {},
        }

    def _monitor_summary(
        self,
        *,
        frame: pd.DataFrame,
        regime_key: str,
        historical_focus_context: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if frame.empty:
            return {"regime_key": regime_key, "row_count": 0}
        positive_ev = pd.to_numeric(frame.get("selected_net_ev"), errors="coerce").fillna(0.0) > 0
        return {
            "regime_key": regime_key,
            "station_code": str(frame["station_code"].iloc[0]),
            "city": str(frame["city"].iloc[0]),
            "row_count": len(frame),
            "positive_ev_count": int(positive_ev.sum()),
            "allowed_trade_count": int(frame["trade_allowed"].fillna(False).sum()),
            "blocked_reason_counts": self._value_counts(frame, "blocked_reason"),
            "coverage_and_quality": self._live_coverage_context(frame),
            "historical_focus_context": historical_focus_context or {},
        }

    def _timing_frame(
        self,
        *,
        run_timestamp: datetime,
        signals: list[MarketSignal],
        focus_regime: str,
        monitor_regimes: list[str],
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        tracked = {focus_regime, *monitor_regimes}
        for signal in signals:
            regime_key = str(signal.metadata.get("regime_key") or self._signal_regime_key(signal))
            if regime_key not in tracked:
                continue
            timezone_name = str(signal.feature_snapshot.metadata.get("station_timezone", "UTC"))
            try:
                local_time = run_timestamp.astimezone(ZoneInfo(timezone_name))
            except Exception:
                local_time = run_timestamp.astimezone(UTC)
            eliminated_count = len(
                [
                    outcome
                    for outcome in signal.outcomes
                    if "eliminated_by_observation" in outcome.reasons
                ]
            )
            positive_ev_executable_count = len(
                [
                    outcome
                    for outcome in signal.outcomes
                    if outcome.selected_side_executable
                    and outcome.selected_net_ev is not None
                    and float(outcome.selected_net_ev) > 0.0
                ]
            )
            candidate_trade_count = len(
                [
                    outcome
                    for outcome in signal.outcomes
                    if outcome.action.value == "buy"
                    and outcome.selected_direction != "none"
                    and outcome.selected_net_ev is not None
                    and float(outcome.selected_net_ev) > 0.0
                ]
            )
            rows.append(
                {
                    "run_timestamp": run_timestamp.astimezone(UTC).isoformat(),
                    "market_group_id": signal.market_group_id,
                    "regime_key": regime_key,
                    "station_code": signal.feature_snapshot.station_code,
                    "city": signal.feature_snapshot.metadata.get("city"),
                    "target_date": signal.feature_snapshot.target_date.isoformat(),
                    "evaluation_local_time": local_time.isoformat(),
                    "evaluation_local_hour": float(local_time.hour),
                    "evaluation_time_band": self._time_band(local_time.hour),
                    "evaluation_day_relation": self._day_relation(
                        local_time.date(),
                        signal.feature_snapshot.target_date,
                    ),
                    "evaluation_snapshot_bucket": self._snapshot_bucket(
                        local_date=local_time.date(),
                        target_date=signal.feature_snapshot.target_date,
                        hour=local_time.hour,
                    ),
                    "total_bucket_count": len(signal.outcomes),
                    "eliminated_bucket_count": eliminated_count,
                    "feasible_bucket_count": max(0, len(signal.outcomes) - eliminated_count),
                    "positive_ev_executable_count": positive_ev_executable_count,
                    "candidate_trade_count": candidate_trade_count,
                }
            )
        return pd.DataFrame(rows)

    def _opportunity_frame(
        self,
        *,
        run_timestamp: datetime,
        frame: pd.DataFrame,
        market_lookup: dict[str, WeatherMarket],
    ) -> pd.DataFrame:
        if frame.empty:
            return frame.copy()
        output = frame.copy()
        output.insert(0, "run_timestamp", run_timestamp.astimezone(UTC).isoformat())
        output["event_id"] = output["market_group_id"].map(
            lambda key: None if key not in market_lookup else market_lookup[key].event_id
        )
        output["slug"] = output["market_group_id"].map(
            lambda key: None if key not in market_lookup else market_lookup[key].slug
        )
        output["positive_ev_executable"] = (
            pd.to_numeric(output["selected_net_ev"], errors="coerce").fillna(0.0) > 0.0
        ) & output["selected_side_executable"].fillna(False)
        columns = [
            "run_timestamp",
            "market_group_id",
            "event_id",
            "slug",
            "question",
            "regime_key",
            "station_code",
            "city",
            "target_date",
            "outcome_label",
            "selected_direction",
            "selected_net_ev",
            "selected_relative_edge",
            "selected_side_executable",
            "positive_ev_executable",
            "trade_allowed",
            "trade_allowed_reason",
            "blocked_reason",
        ]
        present = [column for column in columns if column in output.columns]
        return output[present].copy()

    @staticmethod
    def _focus_backtest_summary(
        backtest_summary: dict[str, Any],
        *,
        focus_regime: str,
    ) -> dict[str, Any]:
        simulation = backtest_summary.get("simulation_summary", {})
        by_regime = simulation.get("performance_by_regime", [])
        return next(
            (item for item in by_regime if item.get("regime_key") == focus_regime),
            {},
        )

    @staticmethod
    def _allowed_regimes(frame: pd.DataFrame) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        allowed = frame.loc[frame["trade_allowed"].fillna(False)].copy()
        if allowed.empty:
            return []
        grouped = (
            allowed.groupby(["regime_key", "station_code", "city"], dropna=False)
            .agg(
                trade_count=("outcome_label", "size"),
                average_net_ev=("selected_net_ev", "mean"),
                max_net_ev=("selected_net_ev", "max"),
            )
            .reset_index()
            .sort_values(["trade_count", "average_net_ev"], ascending=False)
        )
        return grouped.to_dict(orient="records")

    def _timing_history_summary(
        self,
        frame: pd.DataFrame,
        *,
        focus_regime: str,
    ) -> dict[str, Any]:
        focus_history = self._filter_regime(frame, focus_regime)
        if focus_history.empty:
            return {"snapshot_count": 0}
        grouped = (
            focus_history.groupby(
                ["evaluation_day_relation", "evaluation_time_band", "evaluation_snapshot_bucket"],
                dropna=False,
            )
            .agg(
                snapshot_count=("run_timestamp", "nunique"),
                average_feasible_bucket_count=("feasible_bucket_count", "mean"),
                average_positive_ev_executable_count=("positive_ev_executable_count", "mean"),
                average_candidate_trade_count=("candidate_trade_count", "mean"),
            )
            .reset_index()
            .sort_values(["evaluation_day_relation", "evaluation_time_band"])
        )
        return {
            "snapshot_count": int(focus_history["run_timestamp"].nunique()),
            "time_bands": grouped.to_dict(orient="records"),
        }

    @staticmethod
    def _stability_summary(frame: pd.DataFrame) -> dict[str, Any]:
        if frame.empty:
            return {"snapshot_count": 0}
        working = frame.copy()
        grouped = (
            working.groupby("run_timestamp", dropna=False)
            .agg(
                positive_ev_executable_count=("positive_ev_executable", "sum"),
                allowed_trade_count=("trade_allowed", "sum"),
                max_selected_net_ev=("selected_net_ev", "max"),
            )
            .reset_index()
        )
        recurring_outcomes = (
            working.loc[working["positive_ev_executable"].fillna(False), "outcome_label"]
            .astype(str)
            .value_counts()
        )
        return {
            "snapshot_count": int(grouped["run_timestamp"].nunique()),
            "average_positive_ev_executable_count": float(
                grouped["positive_ev_executable_count"].mean()
            ),
            "average_allowed_trade_count": float(grouped["allowed_trade_count"].mean()),
            "average_max_selected_net_ev": float(grouped["max_selected_net_ev"].mean()),
            "recurring_positive_ev_outcomes": [
                {"outcome_label": str(label), "count": int(count)}
                for label, count in recurring_outcomes.items()
                if int(count) > 1
            ],
        }

    def _recommendation(
        self,
        *,
        focus_summary: dict[str, Any],
        monitor_summaries: list[dict[str, Any]],
    ) -> dict[str, Any]:
        focus_allowed = int(focus_summary.get("allowed_trade_count", 0))
        focus_quality = focus_summary.get("coverage_and_quality", {})
        return {
            "focus_regime_recommendation": (
                "remain_trusted_simulated_lane"
                if focus_allowed > 0 and focus_quality.get("trust_status") == "trusted"
                else "keep_under_review"
            ),
            "monitor_regime_recommendations": {
                item.get("regime_key", "unknown"): (
                    "monitor_only"
                    if int(item.get("allowed_trade_count", 0)) == 0
                    else "review_manual_policy"
                )
                for item in monitor_summaries
            },
        }

    @staticmethod
    def _signal_regime_key(signal: MarketSignal) -> str:
        lead_bucket = str(signal.metadata.get("lead_time_bucket", "unknown"))
        if lead_bucket == "unknown":
            from weather_polymarket_bot.models.calibration.bucket_probability_model import (
                BucketProbabilityModel,
            )

            lead_hours = signal.feature_snapshot.features.get("lead_time_hours", 0.0)
            lead_bucket = BucketProbabilityModel.lead_time_bucket_label(lead_hours)
        return f"{signal.feature_snapshot.station_code}|{lead_bucket}"

    @staticmethod
    def _time_band(hour: int) -> str:
        if hour < 6:
            return "early_morning"
        if hour < 11:
            return "later_morning"
        if hour < 14:
            return "midday"
        if hour < 18:
            return "afternoon"
        return "late"

    @staticmethod
    def _day_relation(local_date: date, target_date: date) -> str:
        if local_date < target_date:
            return "prior_day"
        if local_date == target_date:
            return "same_day"
        return "post_target"

    @staticmethod
    def _snapshot_bucket(*, local_date: date, target_date: date, hour: int) -> str:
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
    def _value_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
        if frame.empty or column not in frame.columns:
            return {}
        counts = frame[column].dropna().astype(str).value_counts().sort_index()
        return {str(key): int(value) for key, value in counts.items()}

    @staticmethod
    def _history_with_current(frame: pd.DataFrame, path: str) -> pd.DataFrame:
        history_path = Path(path)
        if history_path.exists():
            try:
                history = pd.read_csv(history_path)
            except Exception:
                history = pd.DataFrame()
        else:
            history = pd.DataFrame()
        if history.empty:
            return frame.copy()
        if frame.empty:
            return history
        return pd.concat([history, frame], ignore_index=True)

    @staticmethod
    def _write_csv(frame: pd.DataFrame, path: str) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_path, index=False)

    @staticmethod
    def _append_history(frame: pd.DataFrame, path: str) -> None:
        if frame.empty:
            return
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            try:
                existing = pd.read_csv(output_path)
            except Exception:
                existing = pd.DataFrame()
            frame = pd.concat([existing, frame], ignore_index=True)
        subset = [
            column
            for column in ("run_timestamp", "market_group_id", "outcome_label")
            if column in frame.columns
        ]
        frame = frame.drop_duplicates(subset=subset, keep="last")
        frame.to_csv(output_path, index=False)

    @staticmethod
    def _relevant_decisions(
        focus_frame: pd.DataFrame,
        monitor_frame: pd.DataFrame,
    ) -> pd.DataFrame:
        if focus_frame.empty and monitor_frame.empty:
            return pd.DataFrame()
        return pd.concat([focus_frame, monitor_frame], ignore_index=True)

    @staticmethod
    def _float_or_none(value: Any) -> float | None:
        if value is None or pd.isna(value):
            return None
        return float(value)

    @classmethod
    def _live_coverage_context(cls, frame: pd.DataFrame) -> dict[str, Any]:
        if frame.empty:
            return {}
        context: dict[str, Any] = {
            "station_row_count": cls._int_or_none(frame, "station_row_count"),
            "station_unique_dates": cls._int_or_none(frame, "station_unique_dates"),
            "regime_row_count": cls._int_or_none(frame, "regime_row_count"),
            "regime_unique_dates": cls._int_or_none(frame, "regime_unique_dates"),
            "trust_status": cls._value_or_none(frame, "regime_trust_status"),
            "trust_failure_reason": cls._value_or_none(frame, "trust_failure_reason"),
            "trust_limitation_class": cls._value_or_none(frame, "trust_limitation_class"),
            "model_confidence_flag": cls._value_or_none(frame, "model_confidence_flag"),
            "station_trust_status": cls._value_or_none(frame, "station_trust_status"),
            "station_trust_failure_reason": cls._value_or_none(
                frame,
                "station_trust_failure_reason",
            ),
        }
        return {key: value for key, value in context.items() if value is not None}

    @staticmethod
    def _value_or_none(frame: pd.DataFrame, column: str) -> str | None:
        if column not in frame.columns:
            return None
        values = frame[column].dropna()
        if values.empty:
            return None
        return str(values.iloc[0])

    @staticmethod
    def _int_or_none(frame: pd.DataFrame, column: str) -> int | None:
        if column not in frame.columns:
            return None
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if values.empty:
            return None
        return int(values.max())
