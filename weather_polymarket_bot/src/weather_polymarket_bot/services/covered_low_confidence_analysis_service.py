"""Focused analysis for covered low-confidence probationary regimes."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from weather_polymarket_bot.domain.models import MarketSignal, WeatherMarket
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)


class CoveredLowConfidenceAnalysisService:
    """Compare trusted, tiered, and narrow covered-low-confidence policies."""

    def build_report(
        self,
        *,
        run_timestamp: datetime,
        signals: list[MarketSignal],
        market_lookup: dict[str, WeatherMarket],
        trusted_decisions: list[dict[str, Any]],
        current_tiered_decisions: list[dict[str, Any]],
        narrow_lane_decisions: list[dict[str, Any]],
        trusted_live_summary: dict[str, Any],
        current_tiered_live_summary: dict[str, Any],
        narrow_lane_live_summary: dict[str, Any],
        trusted_backtest_summary: dict[str, Any],
        current_tiered_backtest_summary: dict[str, Any],
        narrow_lane_backtest_summary: dict[str, Any],
        focus_regimes: list[str],
        timing_history_path: str,
    ) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        trusted_frame = self._frame(trusted_decisions)
        current_tiered_frame = self._frame(current_tiered_decisions)
        narrow_lane_frame = self._frame(narrow_lane_decisions)
        comparison_frame = self._comparison_frame(
            trusted_frame=trusted_frame,
            current_tiered_frame=current_tiered_frame,
            narrow_lane_frame=narrow_lane_frame,
        )
        focused_candidates = self._focused_candidates(
            comparison_frame=comparison_frame,
            focus_regimes=focus_regimes,
            market_lookup=market_lookup,
        )
        timing_frame, timing_summary = self._timing_analysis(
            run_timestamp=run_timestamp,
            signals=signals,
            trusted_frame=trusted_frame,
            current_tiered_frame=current_tiered_frame,
            narrow_lane_frame=narrow_lane_frame,
            focus_regimes=focus_regimes,
            timing_history_path=timing_history_path,
        )
        report = {
            "status": "ok",
            "run_timestamp": run_timestamp.astimezone(UTC).isoformat(),
            "focus_regimes": focus_regimes,
            "live_comparison": {
                "trusted_only": trusted_live_summary,
                "current_tiered": current_tiered_live_summary,
                "narrow_covered_low_confidence": narrow_lane_live_summary,
                "delta_narrow_vs_trusted": self._summary_delta(
                    trusted_live_summary,
                    narrow_lane_live_summary,
                ),
            },
            "backtest_comparison": {
                "trusted_only": trusted_backtest_summary,
                "current_tiered": current_tiered_backtest_summary,
                "narrow_covered_low_confidence": narrow_lane_backtest_summary,
                "delta_narrow_vs_trusted": self._summary_delta(
                    trusted_backtest_summary,
                    narrow_lane_backtest_summary,
                ),
            },
            "focus_regime_summary": self._focus_regime_summary(
                focused_candidates,
                focus_regimes=focus_regimes,
            ),
            "timing_analysis": timing_summary,
            "live_trade_breakdown": {
                "trusted_trade_count": int(
                    trusted_frame["trade_allowed"].sum()
                )
                if not trusted_frame.empty
                else 0,
                "current_tiered_trade_count": int(
                    current_tiered_frame["trade_allowed"].sum()
                )
                if not current_tiered_frame.empty
                else 0,
                "narrow_lane_trade_count": int(
                    narrow_lane_frame["trade_allowed"].sum()
                )
                if not narrow_lane_frame.empty
                else 0,
                "narrow_lane_focus_trade_count": int(
                    (
                        narrow_lane_frame["trade_allowed"].fillna(False)
                        & narrow_lane_frame["regime_key"].isin(focus_regimes)
                    ).sum()
                )
                if not narrow_lane_frame.empty
                else 0,
            },
            "focus_candidate_rows": focused_candidates.head(20).to_dict(orient="records"),
        }
        return report, comparison_frame, focused_candidates, timing_frame

    def write_artifacts(
        self,
        *,
        report: dict[str, Any],
        comparison_frame: pd.DataFrame,
        focused_candidates: pd.DataFrame,
        timing_frame: pd.DataFrame,
        report_path: str,
        comparison_csv_path: str,
        focused_candidates_csv_path: str,
        timing_csv_path: str,
        timing_history_path: str,
    ) -> None:
        report_file = Path(report_path)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        self._write_csv(comparison_frame, comparison_csv_path)
        self._write_csv(focused_candidates, focused_candidates_csv_path)
        self._write_csv(timing_frame, timing_csv_path)
        self._append_history(timing_frame, timing_history_path)

    @staticmethod
    def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
        return pd.DataFrame(rows)

    def _comparison_frame(
        self,
        *,
        trusted_frame: pd.DataFrame,
        current_tiered_frame: pd.DataFrame,
        narrow_lane_frame: pd.DataFrame,
    ) -> pd.DataFrame:
        merge_keys = ["market_group_id", "outcome_label", "selected_direction", "selected_token_id"]
        if trusted_frame.empty and current_tiered_frame.empty and narrow_lane_frame.empty:
            return pd.DataFrame()
        frame = trusted_frame.merge(
            current_tiered_frame,
            on=merge_keys,
            how="outer",
            suffixes=("_trusted", "_tiered"),
        )
        return frame.merge(
            narrow_lane_frame,
            on=merge_keys,
            how="outer",
            suffixes=("", "_narrow"),
        ).rename(
            columns={
                "trade_allowed": "trade_allowed_narrow",
                "trade_allowed_reason": "trade_allowed_reason_narrow",
                "blocked_reason": "blocked_reason_narrow",
                "eligibility_tier": "eligibility_tier_narrow",
                "simulation_bucket": "simulation_bucket_narrow",
                "selected_net_ev": "selected_net_ev_narrow",
                "selected_relative_edge": "selected_relative_edge_narrow",
                "selected_side_executable": "selected_side_executable_narrow",
                "covered_low_confidence_eligible": "covered_low_confidence_eligible_narrow",
                "covered_low_confidence_reason": "covered_low_confidence_reason_narrow",
                "covered_low_confidence_block_reason": (
                    "covered_low_confidence_block_reason_narrow"
                ),
            }
        )

    def _focused_candidates(
        self,
        *,
        comparison_frame: pd.DataFrame,
        focus_regimes: list[str],
        market_lookup: dict[str, WeatherMarket],
    ) -> pd.DataFrame:
        if comparison_frame.empty:
            return pd.DataFrame()
        frame = comparison_frame.copy()
        regime_column = "regime_key_trusted"
        if regime_column not in frame.columns:
            return pd.DataFrame()
        mask = frame[regime_column].isin(focus_regimes)
        frame = frame.loc[mask].copy()
        if frame.empty:
            return frame
        frame["positive_ev_trusted"] = (
            pd.to_numeric(frame.get("selected_net_ev_trusted"), errors="coerce").fillna(0.0)
            > 0.0
        )
        frame["positive_ev_current_tiered"] = (
            pd.to_numeric(frame.get("selected_net_ev_tiered"), errors="coerce").fillna(0.0)
            > 0.0
        )
        frame["positive_ev_narrow"] = (
            pd.to_numeric(frame.get("selected_net_ev_narrow"), errors="coerce").fillna(0.0)
            > 0.0
        )
        frame["event_id"] = frame["market_group_id"].map(
            lambda key: None if key not in market_lookup else market_lookup[key].event_id
        )
        frame["slug"] = frame["market_group_id"].map(
            lambda key: None if key not in market_lookup else market_lookup[key].slug
        )
        frame["question"] = frame["market_group_id"].map(
            lambda key: None if key not in market_lookup else market_lookup[key].question
        )
        columns = [
            "market_group_id",
            "event_id",
            "slug",
            "question",
            "station_code_trusted",
            "city_trusted",
            "target_date_trusted",
            "regime_key_trusted",
            "selected_direction",
            "selected_net_ev_trusted",
            "selected_relative_edge_trusted",
            "selected_side_executable_trusted",
            "blocked_reason_trusted",
            "trade_allowed_trusted",
            "station_row_count_trusted",
            "station_unique_dates_trusted",
            "regime_row_count_trusted",
            "regime_unique_dates_trusted",
            "calibration_quality_flag_trusted",
            "model_confidence_flag_trusted",
            "trust_failure_reason_trusted",
            "trust_limitation_class_trusted",
            "uncertainty_tier_trusted",
            "uncertainty_fallback_level_trusted",
            "trade_allowed_tiered",
            "blocked_reason_tiered",
            "probationary_eligible_tiered",
            "probationary_block_reason_tiered",
            "trade_allowed_narrow",
            "trade_allowed_reason_narrow",
            "blocked_reason_narrow",
            "eligibility_tier_narrow",
            "covered_low_confidence_eligible_narrow",
            "covered_low_confidence_reason_narrow",
            "covered_low_confidence_block_reason_narrow",
            "positive_ev_trusted",
        ]
        present_columns = [column for column in columns if column in frame.columns]
        frame = frame[present_columns]
        return frame.sort_values(
            ["trade_allowed_narrow", "selected_net_ev_trusted"],
            ascending=[False, False],
        )

    def _focus_regime_summary(
        self,
        focused_candidates: pd.DataFrame,
        *,
        focus_regimes: list[str],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if focused_candidates.empty:
            return rows
        for regime_key in focus_regimes:
            group = focused_candidates.loc[
                focused_candidates["regime_key_trusted"] == regime_key
            ].copy()
            if group.empty:
                rows.append({"regime_key": regime_key, "row_count": 0})
                continue
            rows.append(
                {
                    "regime_key": regime_key,
                    "station_code": group["station_code_trusted"].dropna().astype(str).iloc[0],
                    "city": group["city_trusted"].dropna().astype(str).iloc[0],
                    "row_count": len(group),
                    "positive_ev_rows": int(group["positive_ev_trusted"].sum()),
                    "trade_allowed_narrow_count": int(
                        group["trade_allowed_narrow"].fillna(False).sum()
                    ),
                    "max_selected_net_ev": float(
                        pd.to_numeric(group["selected_net_ev_trusted"], errors="coerce")
                        .fillna(0.0)
                        .max()
                    ),
                    "blocked_reason_counts": self._value_counts(group, "blocked_reason_narrow"),
                    "confidence_flags": self._value_counts(
                        group, "model_confidence_flag_trusted"
                    ),
                    "trust_failure_reasons": self._value_counts(
                        group, "trust_failure_reason_trusted"
                    ),
                    "timing_recommendation": (
                        "evaluate_earlier_same_day"
                        if regime_key.startswith("LTAC|")
                        else "evaluate_prior_day_and_morning"
                    ),
                }
            )
        return rows

    def _timing_analysis(
        self,
        *,
        run_timestamp: datetime,
        signals: list[MarketSignal],
        trusted_frame: pd.DataFrame,
        current_tiered_frame: pd.DataFrame,
        narrow_lane_frame: pd.DataFrame,
        focus_regimes: list[str],
        timing_history_path: str,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        trusted_allowed = self._allowed_counts_by_market(trusted_frame)
        current_tiered_allowed = self._allowed_counts_by_market(current_tiered_frame)
        narrow_allowed = self._allowed_counts_by_market(narrow_lane_frame)
        rows: list[dict[str, Any]] = []
        for signal in signals:
            lead_time_hours = signal.feature_snapshot.features.get("lead_time_hours", 0.0)
            regime_key = (
                f"{signal.feature_snapshot.station_code}|"
                f"{BucketProbabilityModel.lead_time_bucket_label(lead_time_hours)}"
            )
            if regime_key not in focus_regimes:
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
            positive_ev_outcomes = len(
                [
                    outcome
                    for outcome in signal.outcomes
                    if outcome.selected_side_executable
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
                    "feasible_bucket_count": len(signal.outcomes) - eliminated_count,
                    "positive_ev_outcome_count": positive_ev_outcomes,
                    "trusted_allowed_trade_count": trusted_allowed.get(signal.market_group_id, 0),
                    "current_tiered_allowed_trade_count": current_tiered_allowed.get(
                        signal.market_group_id, 0
                    ),
                    "narrow_allowed_trade_count": narrow_allowed.get(
                        signal.market_group_id, 0
                    ),
                }
            )
        frame = pd.DataFrame(rows)
        history_frame = self._history_with_current(frame, timing_history_path)
        summary = {
            "current_run_market_count": len(frame),
            "current_run_by_regime_and_time_band": self._group_averages(
                frame,
                ["regime_key", "evaluation_time_band"],
            ),
            "history_by_regime_and_time_band": self._group_averages(
                history_frame,
                ["regime_key", "evaluation_time_band"],
            ),
        }
        return frame, summary

    @staticmethod
    def _allowed_counts_by_market(frame: pd.DataFrame) -> dict[str, int]:
        if frame.empty:
            return {}
        allowed = frame.loc[frame["trade_allowed"].fillna(False)]
        counts = allowed["market_group_id"].astype(str).value_counts()
        return {str(key): int(value) for key, value in counts.items()}

    @staticmethod
    def _summary_delta(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key in ("allowed_trade_count", "decision_count", "blocked_trade_count"):
            base_value = baseline.get(key)
            candidate_value = candidate.get(key)
            if isinstance(base_value, (int, float)) and isinstance(
                candidate_value, (int, float)
            ):
                output[key] = float(candidate_value) - float(base_value)
        return output

    @staticmethod
    def _group_averages(frame: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        rows: list[dict[str, Any]] = []
        grouped = frame.groupby(columns, dropna=False)
        for keys, group in grouped:
            if not isinstance(keys, tuple):
                keys = (keys,)
            payload = {column: value for column, value in zip(columns, keys, strict=True)}
            payload.update(
                {
                    "row_count": len(group),
                    "average_feasible_bucket_count": float(
                        group["feasible_bucket_count"].mean()
                    ),
                    "average_positive_ev_outcome_count": float(
                        group["positive_ev_outcome_count"].mean()
                    ),
                    "average_narrow_allowed_trade_count": float(
                        group["narrow_allowed_trade_count"].mean()
                    ),
                }
            )
            rows.append(payload)
        return rows

    @staticmethod
    def _value_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
        if column not in frame.columns:
            return {}
        counts = frame[column].dropna().astype(str).value_counts().sort_index()
        return {str(key): int(value) for key, value in counts.items()}

    @staticmethod
    def _time_band(hour: int) -> str:
        if hour < 12:
            return "morning"
        if hour < 18:
            return "midday"
        return "afternoon"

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
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            try:
                existing = pd.read_csv(output_path)
            except Exception:
                existing = pd.DataFrame()
            frame = pd.concat([existing, frame], ignore_index=True)
        frame.to_csv(output_path, index=False)
