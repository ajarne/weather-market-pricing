"""Analyze repeated dry-run maker sessions for live-readiness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


class MarketMakerValidationService:
    """Summarize repeated dry-run maker behavior for the primary lanes."""

    def __init__(
        self,
        *,
        target_regimes: list[str],
        max_live_quotes: int,
    ) -> None:
        self.target_regimes = list(target_regimes)
        self.target_regime_set = set(target_regimes)
        self.max_live_quotes = max_live_quotes

    def build_validation(
        self,
        *,
        actions_frame: pd.DataFrame,
        contexts_frame: pd.DataFrame,
        fills_frame: pd.DataFrame,
        iteration_frame: pd.DataFrame,
        market_maker_report: dict[str, Any],
    ) -> dict[str, Any]:
        actions = self._prepare_frame(actions_frame)
        contexts = self._prepare_frame(contexts_frame)
        fills = self._prepare_frame(fills_frame)
        iterations = self._prepare_frame(iteration_frame)
        validation_windows = self._validation_windows(contexts)
        trusted_contexts = self._filter_to_validation_window(contexts, validation_windows)
        trusted_actions = self._filter_to_validation_window(actions, validation_windows)
        trusted_fills = self._filter_to_validation_window(fills, validation_windows)

        repeated_summary = self._repeated_summary(
            contexts=trusted_contexts,
            actions=trusted_actions,
            iterations=iterations,
        )
        lifecycle_frame = self._quote_lifecycle_frame(actions=trusted_actions)
        quote_stability = self._quote_stability_report(
            lifecycles=lifecycle_frame,
            actions=trusted_actions,
            contexts=trusted_contexts,
        )
        lane_profiles = self._lane_profiles(
            contexts=trusted_contexts,
            actions=trusted_actions,
            fills=trusted_fills,
            lifecycles=lifecycle_frame,
            validation_windows=validation_windows,
        )
        context_persistence = self._context_persistence_report(trusted_contexts)
        fill_style = self._fill_style_report(
            contexts=trusted_contexts,
            fills=trusted_fills,
            lifecycles=lifecycle_frame,
        )
        readiness = self._live_readiness_checklist(
            lane_profiles=lane_profiles,
            context_persistence=context_persistence,
            quote_stability=quote_stability,
            market_maker_report=market_maker_report,
        )
        plain_language = self._plain_language_report(
            repeated_summary=repeated_summary,
            lane_profiles=lane_profiles,
            context_persistence=context_persistence,
            readiness=readiness,
        )
        return {
            "repeated_summary": repeated_summary,
            "snapshot_summary_frame": repeated_summary["snapshot_summary_frame"],
            "quote_stability": quote_stability,
            "lane_profiles": lane_profiles,
            "context_persistence": context_persistence,
            "context_persistence_frame": context_persistence["recurring_contexts_frame"],
            "fill_style": fill_style,
            "live_readiness": readiness,
            "plain_language_report": plain_language,
            "validation_windows": validation_windows,
        }

    def write_artifacts(
        self,
        *,
        output_dir: str,
        validation: dict[str, Any],
    ) -> dict[str, str]:
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        paths = {
            "repeated_summary": str(root / "repeated_dry_run_summary.json"),
            "snapshot_summary": str(root / "snapshot_summary.csv"),
            "quote_stability": str(root / "quote_stability_report.json"),
            "quote_lifecycles": str(root / "quote_lifecycles.csv"),
            "lane_profiles": str(root / "lane_maker_profile.json"),
            "context_persistence": str(root / "context_persistence_report.json"),
            "recurring_contexts": str(root / "recurring_contexts.csv"),
            "fill_style": str(root / "fill_style_report.json"),
            "live_readiness": str(root / "live_readiness_checklist.json"),
            "plain_language": str(root / "plain_language_report.md"),
        }
        self._write_json(
            {
                key: value
                for key, value in validation["repeated_summary"].items()
                if key != "snapshot_summary_frame"
            },
            paths["repeated_summary"],
        )
        self._write_csv(validation["snapshot_summary_frame"], paths["snapshot_summary"])
        self._write_json(
            {
                key: value
                for key, value in validation["quote_stability"].items()
                if key != "quote_lifecycles_frame"
            },
            paths["quote_stability"],
        )
        self._write_csv(
            validation["quote_stability"]["quote_lifecycles_frame"],
            paths["quote_lifecycles"],
        )
        self._write_json(validation["lane_profiles"], paths["lane_profiles"])
        self._write_json(
            {
                key: value
                for key, value in validation["context_persistence"].items()
                if key != "recurring_contexts_frame"
            },
            paths["context_persistence"],
        )
        self._write_csv(
            validation["context_persistence"]["recurring_contexts_frame"],
            paths["recurring_contexts"],
        )
        self._write_json(validation["fill_style"], paths["fill_style"])
        self._write_json(validation["live_readiness"], paths["live_readiness"])
        Path(paths["plain_language"]).write_text(
            validation["plain_language_report"],
            encoding="utf-8",
        )
        return paths

    @staticmethod
    def _prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            return frame.copy()
        prepared = frame.copy()
        if "run_timestamp" in prepared:
            prepared["run_timestamp"] = pd.to_datetime(
                prepared["run_timestamp"],
                utc=True,
                errors="coerce",
            )
        if "signal_timestamp" in prepared:
            prepared["signal_timestamp"] = pd.to_datetime(
                prepared["signal_timestamp"],
                utc=True,
                errors="coerce",
            )
        return prepared

    def _validation_windows(self, contexts: pd.DataFrame) -> dict[str, dict[str, Any]]:
        windows: dict[str, dict[str, Any]] = {}
        for regime_key in self.target_regimes:
            lane_contexts = contexts.loc[contexts["regime_key"] == regime_key].copy()
            if lane_contexts.empty:
                windows[regime_key] = {
                    "validation_start": None,
                    "latest_snapshot": None,
                    "latest_station_trust_status": None,
                    "latest_regime_trust_status": None,
                }
                continue
            trusted_rows = lane_contexts.loc[
                (lane_contexts["station_trust_status"] == "trusted")
                & (lane_contexts["regime_trust_status"] == "trusted")
            ].copy()
            validation_start = None
            if not trusted_rows.empty:
                validation_start = trusted_rows["run_timestamp"].min()
            latest_row = lane_contexts.sort_values("run_timestamp").iloc[-1]
            windows[regime_key] = {
                "validation_start": None
                if pd.isna(validation_start)
                else validation_start.isoformat(),
                "latest_snapshot": latest_row["run_timestamp"].isoformat()
                if pd.notna(latest_row["run_timestamp"])
                else None,
                "latest_station_trust_status": latest_row.get("station_trust_status"),
                "latest_regime_trust_status": latest_row.get("regime_trust_status"),
            }
        return windows

    def _filter_to_validation_window(
        self,
        frame: pd.DataFrame,
        validation_windows: dict[str, dict[str, Any]],
    ) -> pd.DataFrame:
        if frame.empty or "regime_key" not in frame:
            return frame.copy()
        kept: list[pd.DataFrame] = []
        for regime_key in self.target_regimes:
            lane_frame = frame.loc[frame["regime_key"] == regime_key].copy()
            if lane_frame.empty:
                continue
            start = validation_windows.get(regime_key, {}).get("validation_start")
            if start:
                lane_frame = lane_frame.loc[
                    lane_frame["run_timestamp"] >= pd.Timestamp(start)
                ]
            kept.append(lane_frame)
        if not kept:
            return frame.iloc[0:0].copy()
        return pd.concat(kept, ignore_index=True)

    @staticmethod
    def _subset_by_regime(frame: pd.DataFrame, regime_key: str) -> pd.DataFrame:
        if frame.empty or "regime_key" not in frame:
            return pd.DataFrame()
        return frame.loc[frame["regime_key"] == regime_key].copy()

    def _repeated_summary(
        self,
        *,
        contexts: pd.DataFrame,
        actions: pd.DataFrame,
        iterations: pd.DataFrame,
    ) -> dict[str, Any]:
        snapshot_rows: list[dict[str, Any]] = []
        if not contexts.empty:
            for (regime_key, run_timestamp), lane_contexts in contexts.groupby(
                ["regime_key", "run_timestamp"],
                dropna=False,
            ):
                if actions.empty or "regime_key" not in actions:
                    lane_actions = pd.DataFrame()
                else:
                    lane_actions = actions.loc[
                        (actions["regime_key"] == regime_key)
                        & (actions["run_timestamp"] == run_timestamp)
                    ].copy()
                snapshot_rows.append(
                    {
                        "regime_key": regime_key,
                        "run_timestamp": run_timestamp.isoformat()
                        if pd.notna(run_timestamp)
                        else None,
                        "context_count": len(lane_contexts),
                        "eligible_context_count": int(
                            lane_contexts["pair_eligible"].fillna(False).astype(bool).sum()
                        )
                        if "pair_eligible" in lane_contexts
                        else 0,
                        "two_sided_count": int((lane_contexts["quote_mode"] == "two_sided").sum())
                        if "quote_mode" in lane_contexts
                        else 0,
                        "bid_only_count": int((lane_contexts["quote_mode"] == "bid_only").sum())
                        if "quote_mode" in lane_contexts
                        else 0,
                        "ask_only_count": int((lane_contexts["quote_mode"] == "ask_only").sum())
                        if "quote_mode" in lane_contexts
                        else 0,
                        "no_quote_count": int((lane_contexts["quote_mode"] == "neither").sum())
                        if "quote_mode" in lane_contexts
                        else 0,
                        "place_count": int((lane_actions["action"] == "place").sum())
                        if not lane_actions.empty
                        else 0,
                        "update_count": int((lane_actions["action"] == "update").sum())
                        if not lane_actions.empty
                        else 0,
                        "cancel_count": int((lane_actions["action"] == "cancel").sum())
                        if not lane_actions.empty
                        else 0,
                    }
                )
        snapshot_frame = pd.DataFrame(snapshot_rows)
        return {
            "snapshot_count": len(snapshot_frame),
            "iteration_count": len(iterations),
            "eligible_context_count": int(
                contexts["pair_eligible"].fillna(False).astype(bool).sum()
            )
            if not contexts.empty and "pair_eligible" in contexts
            else 0,
            "snapshot_summary_frame": snapshot_frame.sort_values(
                ["regime_key", "run_timestamp"]
            )
            if not snapshot_frame.empty
            else snapshot_frame,
        }

    def _quote_lifecycle_frame(self, *, actions: pd.DataFrame) -> pd.DataFrame:
        if actions.empty:
            return pd.DataFrame()
        actions = actions.sort_values(["regime_key", "market_side_key", "run_timestamp"]).copy()
        lifecycles: list[dict[str, Any]] = []
        active: dict[str, dict[str, Any]] = {}
        lifecycle_counter = 0
        for row in actions.to_dict("records"):
            key = str(row.get("market_side_key"))
            action = str(row.get("action"))
            timestamp = row.get("run_timestamp")
            if action == "place":
                lifecycle_counter += 1
                active[key] = {
                    "lifecycle_id": lifecycle_counter,
                    "market_side_key": key,
                    "regime_key": row.get("regime_key"),
                    "market_group_id": row.get("market_group_id"),
                    "outcome_label": row.get("outcome_label"),
                    "token_side": row.get("token_side"),
                    "quote_mode": row.get("quote_mode"),
                    "start_time": timestamp,
                    "last_time": timestamp,
                    "update_count": 0,
                    "keep_count": 0,
                    "cancelled": False,
                }
                continue
            lifecycle = active.get(key)
            if lifecycle is None:
                continue
            lifecycle["last_time"] = timestamp
            if action == "update":
                lifecycle["update_count"] += 1
            elif action == "keep":
                lifecycle["keep_count"] += 1
            elif action == "cancel":
                lifecycle["cancelled"] = True
                lifecycles.append(self._finalize_lifecycle(lifecycle, timestamp))
                active.pop(key, None)
        for lifecycle in active.values():
            lifecycles.append(self._finalize_lifecycle(lifecycle, lifecycle["last_time"]))
        frame = pd.DataFrame(lifecycles)
        if frame.empty:
            return frame
        return frame.sort_values(["regime_key", "start_time", "market_side_key"])

    @staticmethod
    def _finalize_lifecycle(lifecycle: dict[str, Any], end_time: Any) -> dict[str, Any]:
        start_time = lifecycle.get("start_time")
        lifetime_minutes = None
        if pd.notna(start_time) and pd.notna(end_time):
            lifetime_minutes = (
                pd.Timestamp(end_time) - pd.Timestamp(start_time)
            ).total_seconds() / 60.0
        return {
            **lifecycle,
            "end_time": end_time,
            "lifetime_minutes": lifetime_minutes,
        }

    def _quote_stability_report(
        self,
        *,
        lifecycles: pd.DataFrame,
        actions: pd.DataFrame,
        contexts: pd.DataFrame,
    ) -> dict[str, Any]:
        lane_summary: dict[str, Any] = {}
        for regime_key in self.target_regimes:
            lane_lifecycles = self._subset_by_regime(lifecycles, regime_key)
            lane_actions = self._subset_by_regime(actions, regime_key)
            lane_contexts = self._subset_by_regime(contexts, regime_key)
            lane_summary[regime_key] = {
                "quote_context_count": len(lane_contexts),
                "placed_quote_count": int((lane_actions["action"] == "place").sum())
                if not lane_actions.empty
                else 0,
                "updated_quote_count": int((lane_actions["action"] == "update").sum())
                if not lane_actions.empty
                else 0,
                "cancelled_quote_count": int((lane_actions["action"] == "cancel").sum())
                if not lane_actions.empty
                else 0,
                "two_sided_count": int((lane_contexts["quote_mode"] == "two_sided").sum())
                if not lane_contexts.empty
                else 0,
                "bid_only_count": int((lane_contexts["quote_mode"] == "bid_only").sum())
                if not lane_contexts.empty
                else 0,
                "ask_only_count": int((lane_contexts["quote_mode"] == "ask_only").sum())
                if not lane_contexts.empty
                else 0,
                "no_quote_count": int((lane_contexts["quote_mode"] == "neither").sum())
                if not lane_contexts.empty
                else 0,
                "average_quote_lifetime_minutes": self._frame_average(
                    lane_lifecycles,
                    "lifetime_minutes",
                ),
                "average_requotes_per_opportunity": self._frame_average(
                    lane_lifecycles,
                    "update_count",
                ),
                "cancel_to_place_ratio": self._safe_ratio(
                    numerator=int((lane_actions["action"] == "cancel").sum())
                    if not lane_actions.empty
                    else 0,
                    denominator=int((lane_actions["action"] == "place").sum())
                    if not lane_actions.empty
                    else 0,
                ),
            }
        return {
            "lane_summary": lane_summary,
            "quote_lifecycles_frame": lifecycles,
        }

    def _lane_profiles(
        self,
        *,
        contexts: pd.DataFrame,
        actions: pd.DataFrame,
        fills: pd.DataFrame,
        lifecycles: pd.DataFrame,
        validation_windows: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        profiles: dict[str, Any] = {}
        for regime_key in self.target_regimes:
            lane_contexts = self._subset_by_regime(contexts, regime_key)
            lane_actions = self._subset_by_regime(actions, regime_key)
            lane_fills = self._subset_by_regime(fills, regime_key)
            lane_lifecycles = self._subset_by_regime(lifecycles, regime_key)
            latest_context = (
                lane_contexts.sort_values("run_timestamp").iloc[-1].to_dict()
                if not lane_contexts.empty
                else {}
            )
            profiles[regime_key] = {
                "validation_window": validation_windows.get(regime_key, {}),
                "context_count": len(lane_contexts),
                "eligible_context_count": int(
                    lane_contexts["pair_eligible"].fillna(False).astype(bool).sum()
                )
                if not lane_contexts.empty and "pair_eligible" in lane_contexts
                else 0,
                "quote_mode_counts": self._frame_value_counts(lane_contexts, "quote_mode"),
                "top_context_blockers": self._frame_value_counts(
                    lane_contexts,
                    "context_block_reason",
                ),
                "top_quote_blockers": self._frame_value_counts(
                    lane_contexts,
                    "quote_block_reason",
                ),
                "placed_quote_count": int((lane_actions["action"] == "place").sum())
                if not lane_actions.empty
                else 0,
                "update_count": int((lane_actions["action"] == "update").sum())
                if not lane_actions.empty
                else 0,
                "cancel_count": int((lane_actions["action"] == "cancel").sum())
                if not lane_actions.empty
                else 0,
                "fill_count": len(lane_fills),
                "average_quote_lifetime_minutes": self._frame_average(
                    lane_lifecycles,
                    "lifetime_minutes",
                ),
                "average_requotes_per_opportunity": self._frame_average(
                    lane_lifecycles,
                    "update_count",
                ),
                "recurring_context_count": int(
                    lane_contexts.loc[
                        lane_contexts["pair_eligible"].fillna(False).astype(bool)
                    ]
                    .groupby("market_side_key")
                    .size()
                    .loc[lambda series: series >= 2]
                    .size
                )
                if not lane_contexts.empty
                else 0,
                "latest_station_trust_status": latest_context.get("station_trust_status"),
                "latest_regime_trust_status": latest_context.get("regime_trust_status"),
                "latest_model_confidence_flag": latest_context.get("model_confidence_flag"),
                "latest_uncertainty_tier": latest_context.get("uncertainty_tier"),
            }
        return profiles

    def _context_persistence_report(self, contexts: pd.DataFrame) -> dict[str, Any]:
        if contexts.empty:
            return {
                "recurring_context_count": 0,
                "top_recurring_contexts": [],
                "recurring_contexts_frame": pd.DataFrame(),
            }
        eligible = contexts.loc[contexts["pair_eligible"].fillna(False).astype(bool)].copy()
        if eligible.empty:
            return {
                "recurring_context_count": 0,
                "top_recurring_contexts": [],
                "recurring_contexts_frame": pd.DataFrame(),
            }
        grouped = (
            eligible.groupby(["regime_key", "market_side_key", "outcome_label", "token_side"])
            .agg(
                snapshot_count=("run_timestamp", "nunique"),
                first_seen=("run_timestamp", "min"),
                last_seen=("run_timestamp", "max"),
                quote_mode_sample=("quote_mode", "first"),
            )
            .reset_index()
        )
        grouped["persistence_minutes"] = (
            grouped["last_seen"] - grouped["first_seen"]
        ).dt.total_seconds() / 60.0
        recurring = grouped.loc[grouped["snapshot_count"] >= 2].copy()
        recurring = recurring.sort_values(
            ["snapshot_count", "persistence_minutes"],
            ascending=[False, False],
        )
        top = recurring.head(10).copy()
        top_rows = []
        for row in top.to_dict("records"):
            top_rows.append(
                {
                    "regime_key": row["regime_key"],
                    "market_side_key": row["market_side_key"],
                    "outcome_label": row["outcome_label"],
                    "token_side": row["token_side"],
                    "snapshot_count": int(row["snapshot_count"]),
                    "persistence_minutes": self._round_or_none(row["persistence_minutes"]),
                    "quote_mode_sample": row.get("quote_mode_sample"),
                }
            )
        return {
            "recurring_context_count": len(recurring),
            "top_recurring_contexts": top_rows,
            "recurring_contexts_frame": recurring,
        }

    def _fill_style_report(
        self,
        *,
        contexts: pd.DataFrame,
        fills: pd.DataFrame,
        lifecycles: pd.DataFrame,
    ) -> dict[str, Any]:
        lane_summary: dict[str, Any] = {}
        for regime_key in self.target_regimes:
            lane_contexts = self._subset_by_regime(contexts, regime_key)
            lane_contexts = lane_contexts.loc[
                lane_contexts["pair_eligible"].fillna(False).astype(bool)
            ].copy()
            lane_fills = self._subset_by_regime(fills, regime_key)
            lane_lifecycles = self._subset_by_regime(lifecycles, regime_key)
            bid_top_count = 0
            ask_top_count = 0
            if not lane_contexts.empty:
                bid_top_count = int(
                    lane_contexts.loc[
                        lane_contexts["bid_enabled"].fillna(False).astype(bool)
                        & (
                            lane_contexts["best_bid"].isna()
                            | (lane_contexts["bid_quote"] >= lane_contexts["best_bid"])
                        )
                    ].shape[0]
                )
                ask_top_count = int(
                    lane_contexts.loc[
                        lane_contexts["ask_enabled"].fillna(False).astype(bool)
                        & (
                            lane_contexts["best_ask"].isna()
                            | (lane_contexts["ask_quote"] <= lane_contexts["best_ask"])
                        )
                    ].shape[0]
                )
            lane_summary[regime_key] = {
                "eligible_context_count": len(lane_contexts),
                "estimated_top_of_book_bid_contexts": bid_top_count,
                "estimated_top_of_book_ask_contexts": ask_top_count,
                "simulated_fill_count": len(lane_fills),
                "fill_per_lifecycle_ratio": self._safe_ratio(
                    numerator=len(lane_fills),
                    denominator=len(lane_lifecycles),
                ),
            }
        return {
            "methodology": (
                "Top-of-book is approximated conservatively from the replay snapshot: "
                "bid quotes at or above current best bid and ask quotes at or below current "
                "best ask count as join-or-improve. Simulated fills only occur when the next "
                "snapshot trades through the resting quote."
            ),
            "lane_summary": lane_summary,
        }

    def _live_readiness_checklist(
        self,
        *,
        lane_profiles: dict[str, Any],
        context_persistence: dict[str, Any],
        quote_stability: dict[str, Any],
        market_maker_report: dict[str, Any],
    ) -> dict[str, Any]:
        checklist: dict[str, Any] = {}
        global_recurring = context_persistence.get("recurring_context_count", 0)
        for regime_key in self.target_regimes:
            profile = lane_profiles.get(regime_key, {})
            stability = (quote_stability.get("lane_summary") or {}).get(regime_key, {})
            quote_mode_counts = profile.get("quote_mode_counts", {})
            stability_lifetime = self._round_or_none(
                stability.get("average_quote_lifetime_minutes")
            )
            stability_requotes = self._round_or_none(
                stability.get("average_requotes_per_opportunity")
            )
            latest_trusted = (
                profile.get("latest_station_trust_status") == "trusted"
                and profile.get("latest_regime_trust_status") == "trusted"
            )
            enough_opportunities = profile.get("eligible_context_count", 0) >= 20
            stable_quotes = (
                (stability.get("average_requotes_per_opportunity") or 0.0) <= 2.0
                and (stability.get("average_quote_lifetime_minutes") or 0.0) >= 20.0
            )
            recurring_contexts = profile.get("recurring_context_count", 0) >= 2
            inventory_controls = (
                market_maker_report.get("live_quote_pair_count", 0) <= self.max_live_quotes
            )
            usable_quote_modes = (
                quote_mode_counts.get("two_sided", 0)
                + quote_mode_counts.get("bid_only", 0)
                + quote_mode_counts.get("ask_only", 0)
                > 0
            )
            ready = all(
                [
                    latest_trusted,
                    enough_opportunities,
                    stable_quotes,
                    recurring_contexts,
                    inventory_controls,
                    usable_quote_modes,
                ]
            )
            checklist[regime_key] = {
                "pass": ready,
                "items": {
                    "trusted_lane_status": {
                        "pass": latest_trusted,
                        "reason": "latest snapshot lane remains trusted"
                        if latest_trusted
                        else "latest trusted lane status not stable enough",
                    },
                    "quote_opportunity_frequency": {
                        "pass": enough_opportunities,
                        "reason": f"eligible contexts={profile.get('eligible_context_count', 0)}",
                    },
                    "quote_stability": {
                        "pass": stable_quotes,
                        "reason": (
                            f"average lifetime {stability_lifetime}m, "
                            f"average requotes {stability_requotes}"
                        ),
                    },
                    "recurring_contexts": {
                        "pass": recurring_contexts,
                        "reason": f"recurring contexts={profile.get('recurring_context_count', 0)}",
                    },
                    "inventory_risk_controls": {
                        "pass": inventory_controls,
                        "reason": "live quote count stays within configured hard cap",
                    },
                    "usable_quote_modes": {
                        "pass": usable_quote_modes,
                        "reason": f"quote mode counts={quote_mode_counts}",
                    },
                },
                "global_recurring_context_count": global_recurring,
            }
        return checklist

    def _plain_language_report(
        self,
        *,
        repeated_summary: dict[str, Any],
        lane_profiles: dict[str, Any],
        context_persistence: dict[str, Any],
        readiness: dict[str, Any],
    ) -> str:
        lines = [
            "# Pre-Live Maker Validation",
            "",
            (
                "This report only evaluates the two narrow maker lanes: "
                "`RJTT|24_48h` and `EDDM|12_24h`."
            ),
            (
                "Flexible quoting is the default dry-run policy. One-sided quoting is treated "
                "as protective behavior, not as failure."
            ),
            "",
            (
                f"Repeated trusted-window snapshots analyzed: "
                f"{repeated_summary.get('snapshot_count', 0)}."
            ),
            (
                f"Recurring quoteable contexts found: "
                f"{context_persistence.get('recurring_context_count', 0)}."
            ),
            "",
            "## Lane View",
        ]
        for regime_key in self.target_regimes:
            profile = lane_profiles.get(regime_key, {})
            ready = readiness.get(regime_key, {}).get("pass", False)
            lifetime = self._round_or_none(profile.get("average_quote_lifetime_minutes"))
            requotes = self._round_or_none(profile.get("average_requotes_per_opportunity"))
            readiness_text = (
                "ready for tiny live maker pilot"
                if ready
                else "needs more dry-run validation"
            )
            lines.append(
                f"- {regime_key}: "
                f"{profile.get('eligible_context_count', 0)} eligible contexts, "
                f"quote modes {profile.get('quote_mode_counts', {})}, "
                f"avg lifetime {lifetime}m, "
                f"avg requotes {requotes}, "
                f"fills {profile.get('fill_count', 0)}, "
                f"{readiness_text}."
            )
        return "\n".join(lines) + "\n"

    @staticmethod
    def _safe_ratio(*, numerator: int, denominator: int) -> float | None:
        if denominator <= 0:
            return None
        return float(numerator / denominator)

    @staticmethod
    def _frame_average(frame: pd.DataFrame, column: str) -> float | None:
        if frame.empty or column not in frame:
            return None
        numeric = pd.to_numeric(frame[column], errors="coerce").dropna()
        if numeric.empty:
            return None
        return float(numeric.mean())

    @staticmethod
    def _frame_value_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
        if frame.empty or column not in frame:
            return {}
        values = frame.loc[frame[column].notna(), column].astype(str)
        counts = values.value_counts().sort_values(ascending=False)
        return {str(index): int(value) for index, value in counts.items()}

    @staticmethod
    def _round_or_none(value: Any) -> float | None:
        if value is None or pd.isna(value):
            return None
        return round(float(value), 3)

    @staticmethod
    def _write_json(payload: dict[str, Any], path_str: str) -> None:
        path = Path(path_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @staticmethod
    def _write_csv(frame: pd.DataFrame, path_str: str) -> None:
        path = Path(path_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        if frame.empty:
            path.write_text("", encoding="utf-8")
            return
        serializable = frame.copy()
        for column in serializable.columns:
            if pd.api.types.is_datetime64_any_dtype(serializable[column]):
                serializable[column] = serializable[column].dt.strftime(
                    "%Y-%m-%dT%H:%M:%S%z"
                )
        serializable.to_csv(path, index=False)
