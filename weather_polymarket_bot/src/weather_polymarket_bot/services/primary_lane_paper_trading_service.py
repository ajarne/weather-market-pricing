"""Repeated paper-trading workflow for the narrow trusted RJTT and EDDM lanes."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from weather_polymarket_bot.domain.models import HistoricalObservation, MarketSignal, WeatherMarket
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)
from weather_polymarket_bot.services.signal_simulation_service import (
    SignalSimulationService,
)
from weather_polymarket_bot.utils.temperature import observation_temperature_c


class PrimaryLanePaperTradingService:
    """Build a durable two-lane paper-trading ledger from stored signal history."""

    def __init__(
        self,
        *,
        target_regimes: list[str],
        monitor_regimes: list[str] | None = None,
    ) -> None:
        self.target_regimes = list(target_regimes)
        self.target_regime_set = set(target_regimes)
        self.monitor_regimes = list(monitor_regimes or [])

    def build_workflow(
        self,
        *,
        signals: list[MarketSignal],
        market_lookup: dict[str, WeatherMarket],
        observation_lookup: dict[tuple[str, date], HistoricalObservation],
        simulation_service: SignalSimulationService,
        lane_summary: dict[str, Any] | None,
    ) -> dict[str, Any]:
        decisions_frame = self._build_decision_frame(
            signals=signals,
            simulation_service=simulation_service,
        )
        (
            entry_frame,
            open_positions_frame,
            closed_positions_frame,
        ) = self._build_position_frames(
            decisions_frame=decisions_frame,
            market_lookup=market_lookup,
            observation_lookup=observation_lookup,
        )
        daily_activity_frame = self._build_daily_activity(
            decisions_frame=decisions_frame,
            entries_frame=entry_frame,
            closed_positions_frame=closed_positions_frame,
        )
        lane_summary_report = self._lane_summary_report(
            decisions_frame=decisions_frame,
            entries_frame=entry_frame,
            open_positions_frame=open_positions_frame,
            closed_positions_frame=closed_positions_frame,
        )
        lane_comparison_report = self._lane_comparison_report(lane_summary_report)
        blocked_reason_report = self._blocked_reason_report(decisions_frame)
        live_snapshot_report = self._live_snapshot_report(decisions_frame)
        plain_language_report = self._plain_language_report(
            lane_summary_report=lane_summary_report,
            lane_comparison_report=lane_comparison_report,
            live_snapshot_report=live_snapshot_report,
        )
        workflow_summary = {
            "status": "ok",
            "target_regimes": self.target_regimes,
            "monitor_regimes": self.monitor_regimes,
            "signal_history_count": int(len(decisions_frame["signal_timestamp"].unique()))
            if not decisions_frame.empty
            else 0,
            "decision_count": int(len(decisions_frame)),
            "entry_count": int(len(entry_frame)),
            "open_position_count": int(len(open_positions_frame)),
            "closed_position_count": int(len(closed_positions_frame)),
            "lane_summary": lane_summary_report,
            "lane_comparison": lane_comparison_report,
            "blocked_reason_summary": blocked_reason_report,
            "live_snapshot_summary": live_snapshot_report,
            "lane_status_refresh": lane_summary or {},
        }
        return {
            "workflow_summary": workflow_summary,
            "decisions_frame": decisions_frame,
            "entries_frame": entry_frame,
            "open_positions_frame": open_positions_frame,
            "closed_positions_frame": closed_positions_frame,
            "daily_activity_frame": daily_activity_frame,
            "lane_summary_report": lane_summary_report,
            "lane_comparison_report": lane_comparison_report,
            "blocked_reason_report": blocked_reason_report,
            "live_snapshot_report": live_snapshot_report,
            "plain_language_report": plain_language_report,
        }

    def write_artifacts(
        self,
        *,
        output_dir: str,
        workflow: dict[str, Any],
    ) -> dict[str, str]:
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        artifact_paths = {
            "workflow_summary": str(root / "workflow_summary.json"),
            "plain_language_report": str(root / "plain_language_report.md"),
            "decision_log": str(root / "decision_log.csv"),
            "entry_log": str(root / "entry_log.csv"),
            "open_positions": str(root / "open_positions.csv"),
            "closed_positions": str(root / "closed_positions.csv"),
            "daily_activity": str(root / "daily_activity.csv"),
            "lane_performance_summary": str(root / "lane_performance_summary.json"),
            "lane_comparison_report": str(root / "lane_comparison_report.json"),
            "blocked_reason_summary": str(root / "blocked_reason_summary.json"),
            "live_snapshot_summary": str(root / "live_snapshot_summary.json"),
        }
        self._write_json(workflow["workflow_summary"], artifact_paths["workflow_summary"])
        self._write_markdown(
            workflow["plain_language_report"],
            artifact_paths["plain_language_report"],
        )
        self._write_csv(workflow["decisions_frame"], artifact_paths["decision_log"])
        self._write_csv(workflow["entries_frame"], artifact_paths["entry_log"])
        self._write_csv(workflow["open_positions_frame"], artifact_paths["open_positions"])
        self._write_csv(workflow["closed_positions_frame"], artifact_paths["closed_positions"])
        self._write_csv(workflow["daily_activity_frame"], artifact_paths["daily_activity"])
        self._write_json(
            workflow["lane_summary_report"],
            artifact_paths["lane_performance_summary"],
        )
        self._write_json(
            workflow["lane_comparison_report"],
            artifact_paths["lane_comparison_report"],
        )
        self._write_json(
            workflow["blocked_reason_report"],
            artifact_paths["blocked_reason_summary"],
        )
        self._write_json(
            workflow["live_snapshot_report"],
            artifact_paths["live_snapshot_summary"],
        )
        return artifact_paths

    def _build_decision_frame(
        self,
        *,
        signals: list[MarketSignal],
        simulation_service: SignalSimulationService,
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        positive_ev_occurrences: Counter[str] = Counter()
        allowed_occurrences: Counter[str] = Counter()
        relevant_signals = [
            signal
            for signal in signals
            if self._signal_regime_key(signal) in self.target_regime_set
        ]
        relevant_signals.sort(key=lambda item: item.created_at)
        for signal in relevant_signals:
            regime_key = self._signal_regime_key(signal)
            signal_context = self._signal_context(signal)
            decisions = simulation_service.evaluate_signal(signal)
            for decision in decisions:
                if str(decision.get("regime_key")) != regime_key:
                    continue
                position_key = self._position_key(decision)
                positive_ev_executable = bool(
                    decision.get("selected_direction") != "none"
                    and decision.get("selected_side_executable")
                    and (decision.get("selected_net_ev") or 0.0) > 0.0
                )
                prior_positive_ev_count = int(positive_ev_occurrences[position_key])
                prior_allowed_count = int(allowed_occurrences[position_key])
                if positive_ev_executable:
                    positive_ev_occurrences[position_key] += 1
                if bool(decision.get("trade_allowed")):
                    allowed_occurrences[position_key] += 1
                selected_direction = str(decision.get("selected_direction", "none"))
                fair_probability = self._selected_fair_probability(decision)
                row = {
                    **decision,
                    **signal_context,
                    "position_key": position_key,
                    "lane_regime": regime_key,
                    "selected_side": selected_direction,
                    "selected_fair_probability": fair_probability,
                    "entry_price_probability": decision.get("market_price_used"),
                    "positive_ev_executable": positive_ev_executable,
                    "opportunity_recurred_across_snapshots": prior_positive_ev_count > 0,
                    "trade_signal_recurred_across_snapshots": prior_allowed_count > 0,
                    "prior_positive_ev_occurrence_count": prior_positive_ev_count,
                    "prior_allowed_occurrence_count": prior_allowed_count,
                }
                rows.append(row)
        frame = pd.DataFrame(rows)
        if frame.empty:
            return frame
        frame["signal_timestamp"] = frame["signal_timestamp"].astype(str)
        frame["evaluation_local_time"] = frame["evaluation_local_time"].astype(str)
        frame["signal_date"] = frame["signal_date"].astype(str)
        frame["target_date"] = frame["target_date"].astype(str)
        return frame.sort_values(["signal_timestamp", "market_group_id", "outcome_label"])

    def _build_position_frames(
        self,
        *,
        decisions_frame: pd.DataFrame,
        market_lookup: dict[str, WeatherMarket],
        observation_lookup: dict[tuple[str, date], HistoricalObservation],
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        if decisions_frame.empty:
            empty = pd.DataFrame()
            return empty, empty, empty
        allowed = decisions_frame.loc[decisions_frame["trade_allowed"].fillna(False)].copy()
        if allowed.empty:
            empty = pd.DataFrame()
            return empty, empty, empty
        allowed = allowed.sort_values("signal_timestamp")
        positions: dict[str, dict[str, Any]] = {}
        for row in allowed.to_dict(orient="records"):
            key = str(row["position_key"])
            if key not in positions:
                positions[key] = self._new_position(row)
                continue
            position = positions[key]
            position["last_seen_at"] = row["signal_timestamp"]
            position["latest_net_ev"] = self._coalesce_float(row.get("selected_net_ev"))
            position["latest_market_price_probability"] = self._coalesce_float(
                row.get("market_price_used")
            )
            position["latest_effective_ask_probability"] = self._coalesce_float(
                row.get("selected_effective_ask_probability")
            )
            position["allowed_snapshot_count"] += 1
            position["positive_ev_snapshot_count"] = max(
                position["positive_ev_snapshot_count"],
                int(row.get("prior_positive_ev_occurrence_count", 0)) + 1,
            )
            position["signal_recurred_across_snapshots"] = (
                position["allowed_snapshot_count"] > 1
                or position["positive_ev_snapshot_count"] > 1
            )
            position["max_selected_net_ev"] = self._max_float(
                position["max_selected_net_ev"],
                row.get("selected_net_ev"),
            )
        all_positions = list(positions.values())
        open_positions: list[dict[str, Any]] = []
        closed_positions: list[dict[str, Any]] = []
        for position in all_positions:
            resolved = self._resolve_position(
                position=position,
                market_lookup=market_lookup,
                observation_lookup=observation_lookup,
            )
            if resolved is None:
                open_positions.append(position)
            else:
                closed_positions.append(resolved)
        return (
            pd.DataFrame(all_positions).sort_values("entry_time"),
            pd.DataFrame(open_positions).sort_values("entry_time")
            if open_positions
            else pd.DataFrame(),
            pd.DataFrame(closed_positions).sort_values("entry_time")
            if closed_positions
            else pd.DataFrame(),
        )

    def _build_daily_activity(
        self,
        *,
        decisions_frame: pd.DataFrame,
        entries_frame: pd.DataFrame,
        closed_positions_frame: pd.DataFrame,
    ) -> pd.DataFrame:
        if decisions_frame.empty:
            return pd.DataFrame()
        grouped = (
            decisions_frame.groupby(["lane_regime", "signal_date"], dropna=False)
            .agg(
                decision_count=("outcome_label", "size"),
                positive_ev_executable_count=("positive_ev_executable", "sum"),
                allowed_snapshot_count=("trade_allowed", "sum"),
            )
            .reset_index()
        )
        if not entries_frame.empty:
            entry_counts = (
                entries_frame.groupby(["lane_regime", "entry_date"], dropna=False)
                .size()
                .reset_index(name="new_position_count")
                .rename(columns={"entry_date": "signal_date"})
            )
            grouped = grouped.merge(
                entry_counts,
                on=["lane_regime", "signal_date"],
                how="left",
            )
        if not closed_positions_frame.empty:
            closed_counts = (
                closed_positions_frame.groupby(["lane_regime", "exit_date"], dropna=False)
                .agg(
                    closed_position_count=("position_key", "size"),
                    realized_pnl=("pnl", "sum"),
                )
                .reset_index()
                .rename(columns={"exit_date": "signal_date"})
            )
            grouped = grouped.merge(
                closed_counts,
                on=["lane_regime", "signal_date"],
                how="left",
            )
        grouped = grouped.fillna(
            {
                "new_position_count": 0,
                "closed_position_count": 0,
                "realized_pnl": 0.0,
            }
        )
        return grouped.sort_values(["signal_date", "lane_regime"])

    def _lane_summary_report(
        self,
        *,
        decisions_frame: pd.DataFrame,
        entries_frame: pd.DataFrame,
        open_positions_frame: pd.DataFrame,
        closed_positions_frame: pd.DataFrame,
    ) -> dict[str, Any]:
        lanes: list[dict[str, Any]] = []
        has_lane_regime = not decisions_frame.empty and "lane_regime" in decisions_frame.columns
        for regime_key in self.target_regimes:
            lane_decisions = (
                decisions_frame.loc[decisions_frame["lane_regime"] == regime_key].copy()
                if has_lane_regime
                else pd.DataFrame()
            )
            lane_entries = (
                entries_frame.loc[entries_frame["lane_regime"] == regime_key].copy()
                if not entries_frame.empty and "lane_regime" in entries_frame.columns
                else pd.DataFrame()
            )
            lane_open = (
                open_positions_frame.loc[open_positions_frame["lane_regime"] == regime_key].copy()
                if not open_positions_frame.empty and "lane_regime" in open_positions_frame.columns
                else pd.DataFrame()
            )
            lane_closed = (
                closed_positions_frame.loc[
                    closed_positions_frame["lane_regime"] == regime_key
                ].copy()
                if not closed_positions_frame.empty and "lane_regime" in closed_positions_frame.columns
                else pd.DataFrame()
            )
            blocked_reasons = (
                lane_decisions["blocked_reason"].dropna().astype(str).value_counts().to_dict()
                if not lane_decisions.empty and "blocked_reason" in lane_decisions.columns
                else {}
            )
            recurring_positions = (
                lane_entries.loc[lane_entries["signal_recurred_across_snapshots"].fillna(False)]
                if not lane_entries.empty
                else pd.DataFrame()
            )
            timing_profile = self._timing_profile(lane_decisions)
            lanes.append(
                {
                    "regime_key": regime_key,
                    "decision_count": int(len(lane_decisions)),
                    "positive_ev_executable_count": int(
                        lane_decisions["positive_ev_executable"].fillna(False).sum()
                    )
                    if not lane_decisions.empty
                    else 0,
                    "allowed_snapshot_count": int(
                        lane_decisions["trade_allowed"].fillna(False).sum()
                    )
                    if not lane_decisions.empty
                    else 0,
                    "entry_count": int(len(lane_entries)),
                    "open_position_count": int(len(lane_open)),
                    "closed_position_count": int(len(lane_closed)),
                    "recurring_position_count": int(len(recurring_positions)),
                    "average_entry_net_ev": self._float_or_none(
                        lane_entries.get("entry_net_ev", pd.Series(dtype=float)).mean()
                        if not lane_entries.empty
                        else None
                    ),
                    "average_entry_size_usd": self._float_or_none(
                        lane_entries.get(
                            "simulated_position_size_usd",
                            pd.Series(dtype=float),
                        ).mean()
                        if not lane_entries.empty
                        else None
                    ),
                    "realized_total_pnl": self._float_or_none(
                        lane_closed.get("pnl", pd.Series(dtype=float)).sum()
                        if not lane_closed.empty
                        else 0.0
                    ),
                    "realized_average_pnl": self._float_or_none(
                        lane_closed.get("pnl", pd.Series(dtype=float)).mean()
                        if not lane_closed.empty
                        else None
                    ),
                    "realized_win_rate": self._float_or_none(
                        lane_closed.get("won_trade", pd.Series(dtype=float)).mean()
                        if not lane_closed.empty
                        else None
                    ),
                    "blocked_reason_counts": {
                        str(key): int(value) for key, value in blocked_reasons.items()
                    },
                    "timing_profile": timing_profile,
                    "recurring_outcomes": self._recurring_outcomes(lane_entries),
                }
            )
        return {
            "status": "ok",
            "target_regimes": self.target_regimes,
            "lanes": lanes,
        }

    def _lane_comparison_report(self, lane_summary_report: dict[str, Any]) -> dict[str, Any]:
        lanes = lane_summary_report.get("lanes", [])
        if not lanes:
            return {"status": "no_data", "stronger_lane": None, "lanes": []}
        sorted_lanes = sorted(
            lanes,
            key=lambda item: (
                int(item.get("entry_count", 0)),
                int(item.get("recurring_position_count", 0)),
                float(item.get("positive_ev_executable_count", 0) or 0.0),
                float(item.get("realized_total_pnl", 0.0) or 0.0),
            ),
            reverse=True,
        )
        stronger_lane = sorted_lanes[0]["regime_key"]
        return {
            "status": "ok",
            "stronger_lane": stronger_lane,
            "lanes": sorted_lanes,
            "summary": {
                "lane_count": len(sorted_lanes),
                "top_lane_entry_count": int(sorted_lanes[0].get("entry_count", 0)),
                "top_lane_recurring_position_count": int(
                    sorted_lanes[0].get("recurring_position_count", 0)
                ),
            },
        }

    def _blocked_reason_report(self, decisions_frame: pd.DataFrame) -> dict[str, Any]:
        if decisions_frame.empty:
            return {"status": "no_data", "overall": {}, "by_lane": {}}
        overall = (
            decisions_frame["blocked_reason"].dropna().astype(str).value_counts().to_dict()
            if "blocked_reason" in decisions_frame.columns
            else {}
        )
        by_lane: dict[str, dict[str, int]] = {}
        for regime_key in self.target_regimes:
            frame = decisions_frame.loc[decisions_frame["lane_regime"] == regime_key]
            by_lane[regime_key] = {
                str(key): int(value)
                for key, value in frame["blocked_reason"]
                .dropna()
                .astype(str)
                .value_counts()
                .to_dict()
                .items()
            }
        return {"status": "ok", "overall": overall, "by_lane": by_lane}

    def _live_snapshot_report(self, decisions_frame: pd.DataFrame) -> dict[str, Any]:
        if decisions_frame.empty:
            return {"status": "no_data", "lanes": []}
        latest_rows: list[dict[str, Any]] = []
        for regime_key in self.target_regimes:
            frame = decisions_frame.loc[decisions_frame["lane_regime"] == regime_key].copy()
            if frame.empty:
                latest_rows.append({"regime_key": regime_key, "decision_count": 0})
                continue
            latest_timestamp = frame["signal_timestamp"].max()
            current = frame.loc[frame["signal_timestamp"] == latest_timestamp].copy()
            latest_rows.append(
                {
                    "regime_key": regime_key,
                    "signal_timestamp": latest_timestamp,
                    "decision_count": int(len(current)),
                    "positive_ev_executable_count": int(
                        current["positive_ev_executable"].fillna(False).sum()
                    ),
                    "allowed_trade_count": int(current["trade_allowed"].fillna(False).sum()),
                    "blocked_reason_counts": {
                        str(key): int(value)
                        for key, value in current["blocked_reason"]
                        .dropna()
                        .astype(str)
                        .value_counts()
                        .to_dict()
                        .items()
                    },
                    "recurring_allowed_count": int(
                        current["trade_signal_recurred_across_snapshots"].fillna(False).sum()
                    ),
                    "timing_bands": sorted(
                        {
                            str(item)
                            for item in current["evaluation_snapshot_bucket"].dropna().tolist()
                        }
                    ),
                }
            )
        return {"status": "ok", "lanes": latest_rows}

    def _plain_language_report(
        self,
        *,
        lane_summary_report: dict[str, Any],
        lane_comparison_report: dict[str, Any],
        live_snapshot_report: dict[str, Any],
    ) -> str:
        lanes = lane_summary_report.get("lanes", [])
        if not lanes:
            return "# Primary Lanes Paper Trading\n\nNo RJTT or EDDM signal history was available."
        lines = [
            "# Primary Lanes Paper Trading",
            "",
            f"Stronger lane right now: `{lane_comparison_report.get('stronger_lane')}`.",
            "",
            "## Current View",
        ]
        for lane in live_snapshot_report.get("lanes", []):
            lines.append(
                "- "
                f"{lane.get('regime_key')}: "
                f"{lane.get('allowed_trade_count', 0)} allowed trades in the latest snapshot, "
                f"{lane.get('positive_ev_executable_count', 0)} executable positive-EV outcomes."
            )
        lines.append("")
        lines.append("## Historical Replay")
        for lane in lanes:
            lines.append(
                "- "
                f"{lane['regime_key']}: "
                f"{lane.get('entry_count', 0)} simulated entries, "
                f"{lane.get('closed_position_count', 0)} resolved positions, "
                f"{lane.get('recurring_position_count', 0)} recurring opportunities."
            )
        return "\n".join(lines) + "\n"

    def _signal_context(self, signal: MarketSignal) -> dict[str, Any]:
        timezone_name = str(signal.feature_snapshot.metadata.get("station_timezone", "UTC"))
        try:
            local_time = signal.created_at.astimezone(ZoneInfo(timezone_name))
        except Exception:
            local_time = signal.created_at.astimezone(UTC)
        eliminated_count = len(
            [
                outcome
                for outcome in signal.outcomes
                if "eliminated_by_observation" in outcome.reasons
            ]
        )
        target_date = signal.feature_snapshot.target_date
        return {
            "signal_timestamp": signal.created_at.astimezone(UTC).isoformat(),
            "signal_date": local_time.date().isoformat(),
            "evaluation_local_time": local_time.isoformat(),
            "evaluation_local_hour": int(local_time.hour),
            "evaluation_time_band": self._time_band(local_time.hour),
            "evaluation_snapshot_bucket": self._snapshot_bucket(
                local_date=local_time.date(),
                target_date=target_date,
                hour=local_time.hour,
            ),
            "feasible_bucket_count": max(0, len(signal.outcomes) - eliminated_count),
            "eliminated_bucket_count": eliminated_count,
        }

    def _new_position(self, row: dict[str, Any]) -> dict[str, Any]:
        entry_time = str(row["signal_timestamp"])
        return {
            "position_key": str(row["position_key"]),
            "lane_regime": str(row["lane_regime"]),
            "market_group_id": str(row["market_group_id"]),
            "question": str(row["question"]),
            "station_code": str(row["station_code"]),
            "city": row.get("city"),
            "target_date": str(row["target_date"]),
            "outcome_label": str(row["outcome_label"]),
            "selected_side": str(row["selected_side"]),
            "selected_model_variant": str(row["selected_model_variant"]),
            "fair_probability": self._coalesce_float(row.get("selected_fair_probability")),
            "entry_market_price_probability": self._coalesce_float(
                row.get("entry_price_probability")
            ),
            "entry_effective_ask_probability": self._coalesce_float(
                row.get("selected_effective_ask_probability")
            ),
            "entry_net_ev": self._coalesce_float(row.get("selected_net_ev")),
            "selected_relative_edge": self._coalesce_float(row.get("selected_relative_edge")),
            "simulated_position_size_usd": self._coalesce_float(
                row.get("simulated_position_size_usd")
            ),
            "simulated_kelly_fraction": self._coalesce_float(
                row.get("simulated_kelly_fraction")
            ),
            "station_trust_status": row.get("station_trust_status"),
            "regime_trust_status": row.get("regime_trust_status"),
            "trust_failure_reason": row.get("trust_failure_reason"),
            "calibration_quality_flag": row.get("calibration_quality_flag"),
            "model_confidence_flag": row.get("model_confidence_flag"),
            "trust_limitation_class": row.get("trust_limitation_class"),
            "entry_time": entry_time,
            "entry_date": entry_time[:10],
            "first_seen_at": entry_time,
            "last_seen_at": entry_time,
            "entry_snapshot_bucket": row.get("evaluation_snapshot_bucket"),
            "entry_time_band": row.get("evaluation_time_band"),
            "entry_feasible_bucket_count": int(row.get("feasible_bucket_count", 0) or 0),
            "allowed_snapshot_count": 1,
            "positive_ev_snapshot_count": int(
                row.get("prior_positive_ev_occurrence_count", 0)
            )
            + 1,
            "signal_recurred_across_snapshots": bool(
                row.get("trade_signal_recurred_across_snapshots")
                or row.get("opportunity_recurred_across_snapshots")
            ),
            "max_selected_net_ev": self._coalesce_float(row.get("selected_net_ev")),
            "latest_net_ev": self._coalesce_float(row.get("selected_net_ev")),
            "latest_market_price_probability": self._coalesce_float(
                row.get("entry_price_probability")
            ),
            "latest_effective_ask_probability": self._coalesce_float(
                row.get("selected_effective_ask_probability")
            ),
        }

    def _resolve_position(
        self,
        *,
        position: dict[str, Any],
        market_lookup: dict[str, WeatherMarket],
        observation_lookup: dict[tuple[str, date], HistoricalObservation],
    ) -> dict[str, Any] | None:
        market = market_lookup.get(str(position["market_group_id"]))
        if market is None or market.parsed_rules is None or market.target_date is None:
            return None
        station = market.parsed_rules.station
        if station is None:
            return None
        observation = observation_lookup.get((station.station_code, market.target_date))
        if observation is None:
            return None
        realized_temperature_c = observation_temperature_c(observation)
        realized_label = self._resolve_realized_label(
            market,
            realized_temperature_c=realized_temperature_c,
        )
        entry_price = float(
            position.get("entry_market_price_probability")
            or position.get("entry_effective_ask_probability")
            or 0.0
        )
        if entry_price <= 0.0:
            return None
        size_usd = float(position.get("simulated_position_size_usd") or 0.0)
        shares = 0.0 if entry_price == 0 else size_usd / entry_price
        won_trade = (
            realized_label != position["outcome_label"]
            if position["selected_side"] == "buy_no"
            else realized_label == position["outcome_label"]
        )
        payout = shares if won_trade else 0.0
        pnl = payout - size_usd
        resolved = {
            **position,
            "status": "resolved",
            "exit_time": (
                observation.retrieval_time.astimezone(UTC).isoformat()
                if observation.retrieval_time is not None
                else f"{market.target_date.isoformat()}T23:59:59+00:00"
            ),
            "exit_date": market.target_date.isoformat(),
            "realized_label": realized_label,
            "realized_temperature_c": float(realized_temperature_c),
            "won_trade": bool(won_trade),
            "pnl": float(pnl),
            "resolution_source_name": observation.source_name,
            "resolution_source_url": observation.source_url,
        }
        return resolved

    def _resolve_realized_label(
        self,
        market: WeatherMarket,
        *,
        realized_temperature_c: float,
    ) -> str:
        if market.parsed_rules is None:
            return "unknown"
        for bucket in market.parsed_rules.buckets:
            if bucket.contains(realized_temperature_c, market.parsed_rules.rounding):
                return bucket.display_label
        if market.parsed_rules.buckets:
            return market.parsed_rules.buckets[-1].display_label
        return "unknown"

    def _recurring_outcomes(self, entries_frame: pd.DataFrame) -> list[dict[str, Any]]:
        if entries_frame.empty:
            return []
        recurring = entries_frame.loc[
            entries_frame["signal_recurred_across_snapshots"].fillna(False)
        ].copy()
        if recurring.empty:
            return []
        recurring["persistence_minutes"] = recurring.apply(
            lambda row: self._minutes_between(
                row.get("first_seen_at"),
                row.get("last_seen_at"),
            ),
            axis=1,
        )
        recurring = recurring.sort_values(
            ["allowed_snapshot_count", "persistence_minutes"],
            ascending=False,
        )
        return recurring[
            [
                "outcome_label",
                "selected_side",
                "allowed_snapshot_count",
                "positive_ev_snapshot_count",
                "persistence_minutes",
            ]
        ].to_dict(orient="records")

    def _timing_profile(self, decisions_frame: pd.DataFrame) -> list[dict[str, Any]]:
        if decisions_frame.empty:
            return []
        grouped = (
            decisions_frame.groupby("evaluation_snapshot_bucket", dropna=False)
            .agg(
                decision_count=("outcome_label", "size"),
                feasible_bucket_count=("feasible_bucket_count", "mean"),
                positive_ev_executable_count=("positive_ev_executable", "sum"),
                allowed_trade_count=("trade_allowed", "sum"),
            )
            .reset_index()
            .sort_values("evaluation_snapshot_bucket")
        )
        return grouped.to_dict(orient="records")

    def _signal_regime_key(self, signal: MarketSignal) -> str:
        lead_time_hours = signal.feature_snapshot.features.get("lead_time_hours", 0.0)
        lead_time_bucket = BucketProbabilityModel.lead_time_bucket_label(lead_time_hours)
        return f"{signal.feature_snapshot.station_code}|{lead_time_bucket}"

    @staticmethod
    def _selected_fair_probability(decision: dict[str, Any]) -> float | None:
        selected_direction = str(decision.get("selected_direction", "none"))
        if selected_direction == "buy_no":
            return PrimaryLanePaperTradingService._coalesce_float(
                decision.get("fair_no_probability")
            )
        if selected_direction == "buy_yes":
            return PrimaryLanePaperTradingService._coalesce_float(
                decision.get("fair_probability")
            )
        return None

    @staticmethod
    def _position_key(decision: dict[str, Any]) -> str:
        return "::".join(
            [
                str(decision.get("market_group_id", "")),
                str(decision.get("outcome_label", "")),
                str(decision.get("selected_direction", "none")),
            ]
        )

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
    def _minutes_between(start: Any, end: Any) -> float | None:
        if not start or not end:
            return None
        try:
            start_dt = datetime.fromisoformat(str(start))
            end_dt = datetime.fromisoformat(str(end))
        except ValueError:
            return None
        delta = end_dt - start_dt
        return round(delta.total_seconds() / 60.0, 2)

    @staticmethod
    def _coalesce_float(value: Any) -> float | None:
        if value is None or value == "":
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _max_float(left: Any, right: Any) -> float | None:
        left_value = PrimaryLanePaperTradingService._coalesce_float(left)
        right_value = PrimaryLanePaperTradingService._coalesce_float(right)
        if left_value is None:
            return right_value
        if right_value is None:
            return left_value
        return max(left_value, right_value)

    @staticmethod
    def _float_or_none(value: Any) -> float | None:
        if value is None or pd.isna(value):
            return None
        return float(value)

    @staticmethod
    def _write_json(payload: dict[str, Any], path_str: str) -> None:
        path = Path(path_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @staticmethod
    def _write_markdown(payload: str, path_str: str) -> None:
        path = Path(path_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")

    @staticmethod
    def _write_csv(frame: pd.DataFrame, path_str: str) -> None:
        path = Path(path_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        if frame.empty:
            pd.DataFrame().to_csv(path, index=False)
            return
        frame.to_csv(path, index=False)
