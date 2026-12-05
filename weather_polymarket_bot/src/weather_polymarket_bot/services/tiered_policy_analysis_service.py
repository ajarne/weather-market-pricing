"""Comparison helpers for trusted-only versus tiered probationary simulation."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar
from zoneinfo import ZoneInfo

import pandas as pd

from weather_polymarket_bot.domain.models import MarketSignal, WeatherMarket


class TieredPolicyAnalysisService:
    """Build tiered-policy comparison artifacts from live signals and backtests."""

    TRUST_BLOCK_REASONS: ClassVar[set[str]] = {
        "station_not_trusted",
        "regime_not_trusted",
        "hybrid_monitor_only",
        "probationary_monitor_only",
        "probationary_station_history_too_thin",
        "probationary_station_dates_too_thin",
        "probationary_regime_history_too_thin",
        "probationary_regime_dates_too_thin",
        "probationary_quality_limited",
        "probationary_model_confidence_low",
        "probationary_calibration_too_weak",
        "probationary_uncertainty_too_high",
        "probationary_uncertainty_too_coarse",
        "covered_low_confidence_monitor_only",
        "covered_low_confidence_zero_history",
        "covered_low_confidence_uncertainty_not_low",
        "covered_low_confidence_uncertainty_too_coarse",
        "covered_low_confidence_station_history_too_thin",
        "covered_low_confidence_station_dates_too_thin",
        "covered_low_confidence_regime_history_too_thin",
        "covered_low_confidence_regime_dates_too_thin",
        "covered_low_confidence_quality_limited",
    }

    def build_report(
        self,
        *,
        run_timestamp: datetime,
        signals: list[MarketSignal],
        market_lookup: dict[str, WeatherMarket],
        trusted_decisions: list[dict[str, Any]],
        tiered_decisions: list[dict[str, Any]],
        trusted_live_summary: dict[str, Any],
        tiered_live_summary: dict[str, Any],
        trusted_backtest_summary: dict[str, Any],
        tiered_backtest_summary: dict[str, Any],
    ) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        trusted_frame = self._frame(trusted_decisions)
        tiered_frame = self._frame(tiered_decisions)
        comparison_frame = self._comparison_frame(trusted_frame, tiered_frame)
        positive_ev_frame = self._positive_ev_trust_blocked(
            comparison_frame=comparison_frame,
            market_lookup=market_lookup,
        )
        timing_frame, timing_summary = self._timing_analysis(
            run_timestamp=run_timestamp,
            signals=signals,
            trusted_frame=trusted_frame,
            tiered_frame=tiered_frame,
        )

        report = {
            "status": "ok",
            "run_timestamp": run_timestamp.astimezone(UTC).isoformat(),
            "live_comparison": {
                "trusted_only": trusted_live_summary,
                "tiered_policy": tiered_live_summary,
                "newly_allowed_trade_count": int(
                    (
                        comparison_frame["trade_allowed_tiered"].fillna(False)
                        & ~comparison_frame["trade_allowed_trusted_only"].fillna(False)
                    ).sum()
                )
                if not comparison_frame.empty
                else 0,
                "newly_allowed_probationary_count": int(
                    (
                        comparison_frame["trade_allowed_tiered"].fillna(False)
                        & (
                            comparison_frame["eligibility_tier_tiered"]
                            == "probationary"
                        )
                    ).sum()
                )
                if not comparison_frame.empty
                else 0,
                "allowed_trade_count_by_tier": self._allowed_trade_count_by_tier(tiered_frame),
                "allowed_trade_count_by_station": self._allowed_trade_count_by_station(
                    tiered_frame
                ),
                "allowed_trade_count_by_regime": self._allowed_trade_count_by_regime(
                    tiered_frame
                ),
            },
            "positive_ev_blocked_by_trust": {
                "row_count": len(positive_ev_frame),
                "probationary_eligible_count": int(
                    positive_ev_frame["probationary_eligible_tiered"]
                    .fillna(False)
                    .sum()
                )
                if not positive_ev_frame.empty
                else 0,
                "covered_candidate_count": int(
                    (
                        pd.to_numeric(
                            positive_ev_frame.get("station_row_count_trusted_only"),
                            errors="coerce",
                        ).fillna(0)
                        > 0
                    ).sum()
                )
                if not positive_ev_frame.empty
                else 0,
                "proposed_probationary_trade_count": int(
                    positive_ev_frame["trade_allowed_tiered"].fillna(False).sum()
                )
                if not positive_ev_frame.empty
                else 0,
                "station_counts": self._counter_frame(
                    positive_ev_frame,
                    "station_code_trusted_only",
                ),
                "regime_counts": self._counter_frame(
                    positive_ev_frame,
                    "regime_key_trusted_only",
                ),
                "sample_rows": positive_ev_frame.head(10).to_dict(orient="records"),
            },
            "timing_analysis": timing_summary,
            "backtest_comparison": {
                "trusted_only": trusted_backtest_summary,
                "tiered_policy": tiered_backtest_summary,
                "delta": self._backtest_delta(
                    trusted_backtest_summary,
                    tiered_backtest_summary,
                ),
            },
            "promising_probationary_regimes": self._promising_probationary_regimes(
                positive_ev_frame
            ),
            "covered_positive_ev_candidates": self._covered_positive_ev_candidates(
                positive_ev_frame
            ),
        }
        return report, comparison_frame, positive_ev_frame, timing_frame, tiered_frame

    def write_artifacts(
        self,
        *,
        report: dict[str, Any],
        comparison_frame: pd.DataFrame,
        positive_ev_frame: pd.DataFrame,
        timing_frame: pd.DataFrame,
        tiered_decisions_frame: pd.DataFrame,
        report_path: str,
        comparison_csv_path: str,
        positive_ev_csv_path: str,
        timing_csv_path: str,
        timing_history_path: str,
        tiered_decisions_csv_path: str,
    ) -> None:
        report_file = Path(report_path)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

        self._write_csv(comparison_frame, comparison_csv_path)
        self._write_csv(positive_ev_frame, positive_ev_csv_path)
        self._write_csv(timing_frame, timing_csv_path)
        self._write_csv(tiered_decisions_frame, tiered_decisions_csv_path)
        self._append_history(timing_frame, timing_history_path)

    @staticmethod
    def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
        return pd.DataFrame(rows)

    def _comparison_frame(
        self,
        trusted_frame: pd.DataFrame,
        tiered_frame: pd.DataFrame,
    ) -> pd.DataFrame:
        if trusted_frame.empty and tiered_frame.empty:
            return pd.DataFrame()
        merge_keys = ["market_group_id", "outcome_label", "selected_direction", "selected_token_id"]
        trusted = trusted_frame.copy()
        tiered = tiered_frame.copy()
        return trusted.merge(
            tiered,
            on=merge_keys,
            how="outer",
            suffixes=("_trusted_only", "_tiered"),
        )

    def _positive_ev_trust_blocked(
        self,
        *,
        comparison_frame: pd.DataFrame,
        market_lookup: dict[str, WeatherMarket],
    ) -> pd.DataFrame:
        if comparison_frame.empty:
            return pd.DataFrame()
        frame = comparison_frame.copy()
        trust_blocked = frame["blocked_reason_trusted_only"].isin(self.TRUST_BLOCK_REASONS)
        positive_ev = pd.to_numeric(frame["selected_net_ev_trusted_only"], errors="coerce") > 0.0
        executable = frame["selected_side_executable_trusted_only"].fillna(False)
        calibrated = frame["probability_mode_trusted_only"] != "fallback_distribution"
        eligible = trust_blocked & positive_ev & executable & calibrated
        output = frame.loc[eligible].copy()
        if output.empty:
            return output
        output["event_id"] = output["market_group_id"].map(
            lambda key: None if key not in market_lookup else market_lookup[key].event_id
        )
        output["slug"] = output["market_group_id"].map(
            lambda key: None if key not in market_lookup else market_lookup[key].slug
        )
        output["question"] = output["market_group_id"].map(
            lambda key: None if key not in market_lookup else market_lookup[key].question
        )
        output["proposed_probationary_eligibility"] = output[
            "probationary_eligible_tiered"
        ].fillna(False)
        output["reason_not_fully_trusted"] = output["trust_failure_reason_trusted_only"]
        columns = [
            "market_group_id",
            "event_id",
            "slug",
            "question",
            "station_code_trusted_only",
            "city_trusted_only",
            "target_date_trusted_only",
            "regime_key_trusted_only",
            "selected_direction",
            "fair_probability_trusted_only",
            "fair_no_probability_trusted_only",
            "market_price_used_trusted_only",
            "selected_net_ev_trusted_only",
            "selected_relative_edge_trusted_only",
            "uncertainty_std_c_trusted_only",
            "uncertainty_tier_trusted_only",
            "station_trust_status_trusted_only",
            "regime_trust_status_trusted_only",
            "trust_failure_reason_trusted_only",
            "trust_limitation_class_trusted_only",
            "station_row_count_trusted_only",
            "station_unique_dates_trusted_only",
            "regime_row_count_trusted_only",
            "regime_unique_dates_trusted_only",
            "blocked_reason_trusted_only",
            "probationary_eligible_tiered",
            "probationary_subtype_tiered",
            "probationary_reason_tiered",
            "probationary_block_reason_tiered",
            "trade_allowed_tiered",
            "trade_allowed_reason_tiered",
            "proposed_probationary_eligibility",
            "reason_not_fully_trusted",
        ]
        present_columns = [column for column in columns if column in output.columns]
        return output[present_columns].sort_values(
            ["trade_allowed_tiered", "selected_net_ev_trusted_only"],
            ascending=[False, False],
        )

    def _timing_analysis(
        self,
        *,
        run_timestamp: datetime,
        signals: list[MarketSignal],
        trusted_frame: pd.DataFrame,
        tiered_frame: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        trusted_counts = self._allowed_counts_by_market(trusted_frame)
        tiered_counts = self._allowed_counts_by_market(tiered_frame)
        rows: list[dict[str, Any]] = []
        for signal in signals:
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
            total_outcomes = len(signal.outcomes)
            positive_ev_outcomes = len(
                [
                    outcome
                    for outcome in signal.outcomes
                    if outcome.selected_side_executable
                    and outcome.selected_net_ev is not None
                    and float(outcome.selected_net_ev) > 0.0
                ]
            )
            attractive_outcomes = len(
                [
                    outcome
                    for outcome in signal.outcomes
                    if outcome.attractive_direction != "none"
                    and outcome.attractive_side_executable
                ]
            )
            rows.append(
                {
                    "run_timestamp": run_timestamp.astimezone(UTC).isoformat(),
                    "market_group_id": signal.market_group_id,
                    "question": signal.question,
                    "station_code": signal.feature_snapshot.station_code,
                    "city": signal.feature_snapshot.metadata.get("city"),
                    "target_date": signal.feature_snapshot.target_date.isoformat(),
                    "station_timezone": timezone_name,
                    "evaluation_local_time": local_time.isoformat(),
                    "evaluation_local_hour": float(local_time.hour),
                    "evaluation_time_band": self._time_band(local_time.hour),
                    "same_day_local": (
                        signal.feature_snapshot.target_date == local_time.date()
                    ),
                    "total_bucket_count": total_outcomes,
                    "eliminated_bucket_count": eliminated_count,
                    "feasible_bucket_count": max(0, total_outcomes - eliminated_count),
                    "attractive_executable_outcome_count": attractive_outcomes,
                    "positive_net_ev_outcome_count": positive_ev_outcomes,
                    "trusted_allowed_trade_count": int(
                        trusted_counts.get(signal.market_group_id, 0)
                    ),
                    "tiered_allowed_trade_count": int(tiered_counts.get(signal.market_group_id, 0)),
                }
            )
        frame = pd.DataFrame(rows)
        if frame.empty:
            return frame, {"status": "no_rows"}
        by_band = self._timing_group_summary(frame)
        same_day = frame[frame["same_day_local"]].copy()
        same_day_by_band = self._timing_group_summary(same_day)
        return frame, {
            "status": "ok",
            "market_count": len(frame),
            "same_day_market_count": int(frame["same_day_local"].sum()),
            "by_time_band": by_band,
            "same_day_by_time_band": same_day_by_band,
            "overall": {
                "average_feasible_bucket_count": float(frame["feasible_bucket_count"].mean()),
                "average_positive_net_ev_outcome_count": float(
                    frame["positive_net_ev_outcome_count"].mean()
                ),
                "average_tiered_allowed_trade_count": float(
                    frame["tiered_allowed_trade_count"].mean()
                ),
            },
        }

    @staticmethod
    def _allowed_counts_by_market(frame: pd.DataFrame) -> dict[str, int]:
        if frame.empty:
            return {}
        grouped = (
            frame.loc[frame["trade_allowed"].fillna(False)]
            .groupby("market_group_id", dropna=False)
            .size()
        )
        return {str(key): int(value) for key, value in grouped.items()}

    @staticmethod
    def _time_band(hour: int) -> str:
        if hour < 10:
            return "morning"
        if hour < 14:
            return "midday"
        if hour < 18:
            return "afternoon"
        if hour < 22:
            return "evening"
        return "late"

    def _timing_group_summary(self, frame: pd.DataFrame) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        rows: list[dict[str, Any]] = []
        for band, group in frame.groupby("evaluation_time_band", dropna=False):
            rows.append(
                {
                    "evaluation_time_band": str(band),
                    "market_count": len(group),
                    "same_day_market_count": int(group["same_day_local"].sum()),
                    "average_feasible_bucket_count": float(
                        group["feasible_bucket_count"].mean()
                    ),
                    "average_eliminated_bucket_count": float(
                        group["eliminated_bucket_count"].mean()
                    ),
                    "average_positive_net_ev_outcome_count": float(
                        group["positive_net_ev_outcome_count"].mean()
                    ),
                    "average_tiered_allowed_trade_count": float(
                        group["tiered_allowed_trade_count"].mean()
                    ),
                }
            )
        return sorted(rows, key=lambda item: item["evaluation_time_band"])

    @staticmethod
    def _backtest_delta(
        trusted_summary: dict[str, Any],
        tiered_summary: dict[str, Any],
    ) -> dict[str, Any]:
        trusted_sim = trusted_summary.get("simulation_summary", {})
        tiered_sim = tiered_summary.get("simulation_summary", {})
        return {
            "allowed_trade_count_delta": int(
                (tiered_sim.get("allowed_trade_count") or 0)
                - (trusted_sim.get("allowed_trade_count") or 0)
            ),
            "turnover_delta": float(
                (tiered_summary.get("turnover") or 0.0) - (trusted_summary.get("turnover") or 0.0)
            ),
            "total_pnl_delta": float(
                (tiered_summary.get("total_pnl") or 0.0) - (trusted_summary.get("total_pnl") or 0.0)
            ),
        }

    @staticmethod
    def _allowed_trade_count_by_tier(frame: pd.DataFrame) -> dict[str, int]:
        if frame.empty:
            return {}
        allowed = frame.loc[frame["trade_allowed"].fillna(False)]
        counts = allowed["eligibility_tier"].fillna("unknown").value_counts().sort_index()
        return {str(key): int(value) for key, value in counts.items()}

    @staticmethod
    def _allowed_trade_count_by_station(frame: pd.DataFrame) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        grouped = (
            frame.loc[frame["trade_allowed"].fillna(False)]
            .groupby(["station_code", "city"], dropna=False)
            .agg(allowed_trade_count=("outcome_label", "size"))
            .reset_index()
            .sort_values("allowed_trade_count", ascending=False)
        )
        return grouped.to_dict(orient="records")

    @staticmethod
    def _allowed_trade_count_by_regime(frame: pd.DataFrame) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        grouped = (
            frame.loc[frame["trade_allowed"].fillna(False)]
            .groupby(["regime_key", "station_code", "lead_time_bucket"], dropna=False)
            .agg(
                allowed_trade_count=("outcome_label", "size"),
                eligibility_tier=("eligibility_tier", "first"),
                probationary_subtype=("probationary_subtype", "first"),
            )
            .reset_index()
            .sort_values("allowed_trade_count", ascending=False)
        )
        return grouped.to_dict(orient="records")

    @staticmethod
    def _counter_frame(frame: pd.DataFrame, column: str) -> dict[str, int]:
        if frame.empty or column not in frame.columns:
            return {}
        counts = frame[column].dropna().astype(str).value_counts().sort_index()
        return {str(key): int(value) for key, value in counts.items()}

    @staticmethod
    def _promising_probationary_regimes(frame: pd.DataFrame) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        working = frame.copy()
        working["selected_net_ev_trusted_only"] = pd.to_numeric(
            working["selected_net_ev_trusted_only"],
            errors="coerce",
        )
        grouped = (
            working.groupby(
                ["regime_key_trusted_only", "station_code_trusted_only", "city_trusted_only"],
                dropna=False,
            )
            .agg(
                opportunity_count=("selected_net_ev_trusted_only", "size"),
                mean_net_ev=("selected_net_ev_trusted_only", "mean"),
                max_net_ev=("selected_net_ev_trusted_only", "max"),
                probationary_trade_count=("trade_allowed_tiered", "sum"),
            )
            .reset_index()
            .sort_values(["probationary_trade_count", "mean_net_ev"], ascending=False)
        )
        return grouped.head(10).to_dict(orient="records")

    @staticmethod
    def _covered_positive_ev_candidates(frame: pd.DataFrame) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        working = frame.copy()
        working["station_row_count_trusted_only"] = pd.to_numeric(
            working["station_row_count_trusted_only"],
            errors="coerce",
        ).fillna(0)
        working["selected_net_ev_trusted_only"] = pd.to_numeric(
            working["selected_net_ev_trusted_only"],
            errors="coerce",
        )
        covered = working.loc[working["station_row_count_trusted_only"] > 0].copy()
        if covered.empty:
            return []
        columns = [
            "station_code_trusted_only",
            "city_trusted_only",
            "regime_key_trusted_only",
            "selected_direction",
            "selected_net_ev_trusted_only",
            "blocked_reason_trusted_only",
            "station_row_count_trusted_only",
            "regime_row_count_trusted_only",
            "uncertainty_tier_trusted_only",
        ]
        present = [column for column in columns if column in covered.columns]
        return covered.sort_values(
            ["selected_net_ev_trusted_only", "station_row_count_trusted_only"],
            ascending=[False, False],
        )[present].head(10).to_dict(orient="records")

    @staticmethod
    def _write_csv(frame: pd.DataFrame, path_str: str) -> None:
        path = Path(path_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        output = frame.copy()
        for column in output.columns:
            if output[column].apply(lambda value: isinstance(value, list)).any():
                output[column] = output[column].apply(json.dumps)
        output.to_csv(path, index=False)

    @staticmethod
    def _append_history(frame: pd.DataFrame, path_str: str) -> None:
        if frame.empty:
            return
        path = Path(path_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        output = frame.copy()
        if path.exists():
            existing = pd.read_csv(path)
            combined = pd.concat([existing, output], ignore_index=True)
        else:
            combined = output
        combined = combined.drop_duplicates(
            subset=["run_timestamp", "market_group_id"],
            keep="last",
        )
        combined.to_csv(path, index=False)
