"""Audit executable market-data quality for trusted weather regimes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd

from weather_polymarket_bot.domain.models import MarketSignal, OrderBookSnapshot, WeatherMarket


class MarketDataAuditService:
    """Build trusted-regime execution-data audit reports."""

    NO_EXECUTABLE_REASONS: ClassVar[set[str]] = {
        "missing_orderbook",
        "no_orderbook",
        "orderbook_disabled",
        "missing_best_ask",
        "empty_orderbook",
        "unsupported_outcome_mapping",
        "contract_inactive",
        "orderbook_fetch_error",
    }
    BOOK_QUALITY_REASONS: ClassVar[set[str]] = {
        "thin_ask_depth",
        "spread_too_wide",
        "stale_orderbook",
    }
    NO_EDGE_REASONS: ClassVar[set[str]] = {
        "edge_below_threshold",
        "relative_edge_below_threshold",
        "uncertainty_adjusted_edge_below_threshold",
        "net_ev_non_positive",
        "no_directional_edge",
    }

    def build_outcome_rows(
        self,
        *,
        market: WeatherMarket,
        signal: MarketSignal,
        orderbook_snapshot: OrderBookSnapshot,
        trusted_only: bool,
        stale_after_seconds: float,
    ) -> list[dict[str, Any]]:
        lead_time_hours = float(signal.feature_snapshot.features.get("lead_time_hours", 0.0))
        lead_time_bucket = self._lead_time_bucket(lead_time_hours)
        regime_key = f"{signal.feature_snapshot.station_code}|{lead_time_bucket}"
        station_trust_status = str(signal.metadata.get("station_trust_status", "unknown"))
        regime_trust_status = str(signal.metadata.get("regime_trust_status", "unknown"))
        rows: list[dict[str, Any]] = []
        outcome_by_label = {outcome.outcome_label: outcome for outcome in signal.outcomes}
        for contract in market.contracts:
            label = contract.bucket_label or contract.title
            if label not in outcome_by_label:
                continue
            outcome = outcome_by_label[label]
            yes_diagnostic = (
                orderbook_snapshot.yes_diagnostics or orderbook_snapshot.diagnostics
            ).get(label, {})
            no_diagnostic = orderbook_snapshot.no_diagnostics.get(label, {})
            preferred_direction = (
                outcome.selected_direction
                if outcome.selected_direction != "none"
                else outcome.attractive_direction
            )
            diagnostic = no_diagnostic if preferred_direction == "buy_no" else yes_diagnostic
            if trusted_only and regime_trust_status != "trusted":
                continue
            executable_bid = (
                outcome.selected_market_bid_probability
                if outcome.selected_market_bid_probability is not None
                else outcome.market_bid_probability
            )
            executable_ask = (
                outcome.selected_market_ask_probability
                if outcome.selected_market_ask_probability is not None
                else outcome.market_ask_probability
            )
            spread = None
            if executable_bid is not None and executable_ask is not None:
                spread = float(executable_ask) - float(executable_bid)
            snapshot_age_seconds = diagnostic.get("snapshot_age_seconds")
            stale = (
                isinstance(snapshot_age_seconds, (int, float))
                and float(snapshot_age_seconds) > stale_after_seconds
            )
            reasons = list(outcome.reasons)
            blocked_reason = reasons[0] if reasons else None
            bottleneck = self._bottleneck_category(
                blocked_reason=blocked_reason,
                attractive_direction=outcome.attractive_direction,
                attractive_side_executable=outcome.attractive_side_executable,
                executable_ask=executable_ask,
                spread=spread,
                ask_depth=diagnostic.get("ask_depth"),
                stale=stale,
                edge=float(outcome.selected_edge or outcome.edge_buy or 0.0),
            )
            rows.append(
                {
                    "market_group_id": market.market_group_id,
                    "question": market.question,
                    "city": signal.feature_snapshot.metadata.get("city"),
                    "station_code": signal.feature_snapshot.station_code,
                    "target_date": signal.feature_snapshot.target_date.isoformat(),
                    "lead_time_bucket": lead_time_bucket,
                    "regime_key": regime_key,
                    "station_trust_status": station_trust_status,
                    "regime_trust_status": regime_trust_status,
                    "selected_model_variant": signal.metadata.get("selected_model_variant"),
                    "selection_reason": signal.metadata.get("selection_reason"),
                    "outcome_label": label,
                    "token_id": outcome.selected_token_id or outcome.token_id,
                    "yes_token_id": outcome.yes_token_id,
                    "no_token_id": outcome.no_token_id,
                    "mapping_method": diagnostic.get("mapping_method"),
                    "fetch_status": diagnostic.get("fetch_status"),
                    "book_state": diagnostic.get("book_state"),
                    "yes_fetch_status": yes_diagnostic.get("fetch_status"),
                    "no_fetch_status": no_diagnostic.get("fetch_status"),
                    "yes_book_state": yes_diagnostic.get("book_state"),
                    "no_book_state": no_diagnostic.get("book_state"),
                    "http_status": diagnostic.get("http_status"),
                    "displayed_best_bid": diagnostic.get("displayed_best_bid"),
                    "displayed_best_ask": diagnostic.get("displayed_best_ask"),
                    "displayed_last_trade_price": diagnostic.get("displayed_last_trade_price"),
                    "displayed_spread": diagnostic.get("displayed_spread"),
                    "yes_executable_bid": outcome.yes_market_bid_probability,
                    "yes_executable_ask": outcome.yes_market_ask_probability,
                    "no_executable_bid": outcome.no_market_bid_probability,
                    "no_executable_ask": outcome.no_market_ask_probability,
                    "executable_bid": executable_bid,
                    "executable_ask": executable_ask,
                    "spread": spread,
                    "bid_depth": diagnostic.get("bid_depth"),
                    "ask_depth": diagnostic.get("ask_depth"),
                    "book_timestamp": diagnostic.get("book_timestamp"),
                    "snapshot_age_seconds": snapshot_age_seconds,
                    "stale_snapshot": stale,
                    "fair_probability": outcome.fair_probability,
                    "fair_no_probability": outcome.fair_no_probability,
                    "market_price_used": executable_ask,
                    "buy_yes_edge": outcome.buy_yes_edge,
                    "buy_no_edge": outcome.buy_no_edge,
                    "buy_yes_relative_edge": outcome.buy_yes_relative_edge,
                    "buy_no_relative_edge": outcome.buy_no_relative_edge,
                    "buy_yes_net_ev": outcome.buy_yes_net_ev,
                    "buy_no_net_ev": outcome.buy_no_net_ev,
                    "buy_yes_net_relative_edge": outcome.buy_yes_net_relative_edge,
                    "buy_no_net_relative_edge": outcome.buy_no_net_relative_edge,
                    "buy_yes_uncertainty_hurdle": outcome.buy_yes_uncertainty_hurdle,
                    "buy_no_uncertainty_hurdle": outcome.buy_no_uncertainty_hurdle,
                    "buy_yes_relative_hurdle": outcome.buy_yes_relative_hurdle,
                    "buy_no_relative_hurdle": outcome.buy_no_relative_hurdle,
                    "buy_yes_edge_policy_passed": outcome.buy_yes_edge_policy_passed,
                    "buy_no_edge_policy_passed": outcome.buy_no_edge_policy_passed,
                    "edge_policy_name": outcome.edge_policy_name,
                    "uncertainty_std_c": outcome.uncertainty_std_c,
                    "uncertainty_tier": outcome.uncertainty_tier,
                    "uncertainty_fallback_level": outcome.uncertainty_fallback_level,
                    "edge": outcome.selected_edge if outcome.selected_edge is not None else outcome.edge_buy,
                    "selected_relative_edge": outcome.selected_relative_edge,
                    "selected_net_ev": outcome.selected_net_ev,
                    "selected_net_relative_edge": outcome.selected_net_relative_edge,
                    "selected_uncertainty_hurdle": outcome.selected_uncertainty_hurdle,
                    "selected_relative_hurdle": outcome.selected_relative_hurdle,
                    "selected_effective_ask_probability": outcome.selected_effective_ask_probability,
                    "selected_direction": outcome.selected_direction,
                    "selected_side_executable": outcome.selected_side_executable,
                    "attractive_direction": outcome.attractive_direction,
                    "attractive_side_executable": outcome.attractive_side_executable,
                    "buy_yes_reasons": list(outcome.buy_yes_reasons),
                    "buy_no_reasons": list(outcome.buy_no_reasons),
                    "no_attractive_yes_but_attractive_no": (
                        not outcome.buy_yes_edge_attractive and outcome.buy_no_edge_attractive
                    ),
                    "no_real_edge_in_any_direction": (
                        not outcome.buy_yes_edge_attractive and not outcome.buy_no_edge_attractive
                    ),
                    "directional_edge_but_not_executable": (
                        outcome.attractive_direction != "none"
                        and not outcome.attractive_side_executable
                    ),
                    "pricing_action": outcome.action.value,
                    "pricing_reasons": reasons,
                    "blocked_reason": blocked_reason,
                    "bottleneck_category": bottleneck,
                    "tradable_candidate": not reasons
                    and outcome.action.value == "buy"
                    and outcome.size_usd > 0,
                    "size_usd": outcome.size_usd,
                }
            )
        return rows

    def build_report(
        self,
        *,
        rows: list[dict[str, Any]],
        trusted_only: bool,
        stale_after_seconds: float,
    ) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        frame = pd.DataFrame(rows)
        if frame.empty:
            report = {
                "status": "no_rows",
                "trusted_only": trusted_only,
                "stale_after_seconds": stale_after_seconds,
            }
            return report, frame, pd.DataFrame(), pd.DataFrame()
        by_market = self._group_summary(frame, ["market_group_id", "question", "city"])
        by_regime = self._group_summary(frame, ["regime_key", "station_code", "lead_time_bucket"])
        report = {
            "status": "ok",
            "trusted_only": trusted_only,
            "stale_after_seconds": stale_after_seconds,
            "overall": self._summary_stats(frame),
            "bottleneck_counts": self._counter(frame, "bottleneck_category"),
            "fetch_status_counts": self._counter(frame, "fetch_status"),
            "book_state_counts": self._counter(frame, "book_state"),
            "blocked_reason_counts": self._counter(frame, "blocked_reason"),
            "directional_summary": self._directional_summary(frame),
            "markets": by_market.to_dict(orient="records"),
            "regimes": by_regime.to_dict(orient="records"),
        }
        return report, frame, by_market, by_regime

    def write_artifacts(
        self,
        *,
        report: dict[str, Any],
        outcome_frame: pd.DataFrame,
        by_market_frame: pd.DataFrame,
        by_regime_frame: pd.DataFrame,
        report_path: str | None = None,
        summary_dir: str | None = None,
        outcomes_csv_path: str | None = None,
    ) -> None:
        if report_path is not None:
            path = Path(report_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if outcomes_csv_path is not None:
            path = Path(outcomes_csv_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            frame = outcome_frame.copy()
            if "pricing_reasons" in frame.columns:
                frame["pricing_reasons"] = frame["pricing_reasons"].apply(json.dumps)
            if "buy_yes_reasons" in frame.columns:
                frame["buy_yes_reasons"] = frame["buy_yes_reasons"].apply(json.dumps)
            if "buy_no_reasons" in frame.columns:
                frame["buy_no_reasons"] = frame["buy_no_reasons"].apply(json.dumps)
            frame.to_csv(path, index=False)
        if summary_dir is not None:
            directory = Path(summary_dir)
            directory.mkdir(parents=True, exist_ok=True)
            if not outcome_frame.empty:
                frame = outcome_frame.copy()
                if "pricing_reasons" in frame.columns:
                    frame["pricing_reasons"] = frame["pricing_reasons"].apply(json.dumps)
                if "buy_yes_reasons" in frame.columns:
                    frame["buy_yes_reasons"] = frame["buy_yes_reasons"].apply(json.dumps)
                if "buy_no_reasons" in frame.columns:
                    frame["buy_no_reasons"] = frame["buy_no_reasons"].apply(json.dumps)
                frame.to_csv(directory / "trusted_market_data_outcomes.csv", index=False)
            if not by_market_frame.empty:
                by_market_frame.to_csv(directory / "trusted_market_data_by_market.csv", index=False)
            if not by_regime_frame.empty:
                by_regime_frame.to_csv(directory / "trusted_market_data_by_regime.csv", index=False)

    def _summary_stats(self, frame: pd.DataFrame) -> dict[str, Any]:
        usable_asks = frame["executable_ask"].notna()
        partial_books = frame["book_state"].isin(
            ["missing_best_bid", "missing_best_ask", "empty_book"]
        )
        spreads = frame["spread"].dropna()
        ask_depths = frame["ask_depth"].dropna()
        return {
            "outcome_count": len(frame),
            "market_count": int(frame["market_group_id"].nunique()),
            "regime_count": int(frame["regime_key"].nunique()),
            "usable_executable_ask_count": int(usable_asks.sum()),
            "partial_book_count": int(partial_books.sum()),
            "stale_snapshot_count": int(frame["stale_snapshot"].fillna(False).sum()),
            "tradable_candidate_count": int(frame["tradable_candidate"].sum()),
            "positive_edge_with_executable_ask_count": int(
                ((frame["edge"] > 0) & usable_asks).sum()
            ),
            "no_attractive_yes_but_attractive_no_count": int(
                frame["no_attractive_yes_but_attractive_no"].fillna(False).sum()
            ),
            "no_real_edge_in_any_direction_count": int(
                frame["no_real_edge_in_any_direction"].fillna(False).sum()
            ),
            "directional_edge_but_not_executable_count": int(
                frame["directional_edge_but_not_executable"].fillna(False).sum()
            ),
            "average_spread": None if spreads.empty else float(spreads.mean()),
            "average_ask_depth": None if ask_depths.empty else float(ask_depths.mean()),
        }

    def _group_summary(self, frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for group_keys, group in frame.groupby(keys, dropna=False):
            if not isinstance(group_keys, tuple):
                group_keys = (group_keys,)
            row = dict(zip(keys, group_keys, strict=True))
            usable_asks = group["executable_ask"].notna()
            spreads = group["spread"].dropna()
            ask_depths = group["ask_depth"].dropna()
            row.update(
                {
                    "outcome_count": len(group),
                    "usable_executable_ask_count": int(usable_asks.sum()),
                    "partial_book_count": int(
                        group["book_state"].isin(
                            ["missing_best_bid", "missing_best_ask", "empty_book"]
                        ).sum()
                    ),
                    "stale_snapshot_count": int(group["stale_snapshot"].fillna(False).sum()),
                    "tradable_candidate_count": int(group["tradable_candidate"].sum()),
                    "positive_edge_with_executable_ask_count": int(
                        ((group["edge"] > 0) & usable_asks).sum()
                    ),
                    "no_attractive_yes_but_attractive_no_count": int(
                        group["no_attractive_yes_but_attractive_no"].fillna(False).sum()
                    ),
                    "no_real_edge_in_any_direction_count": int(
                        group["no_real_edge_in_any_direction"].fillna(False).sum()
                    ),
                    "directional_edge_but_not_executable_count": int(
                        group["directional_edge_but_not_executable"].fillna(False).sum()
                    ),
                    "average_spread": None if spreads.empty else float(spreads.mean()),
                    "average_ask_depth": None if ask_depths.empty else float(ask_depths.mean()),
                    "dominant_bottleneck": self._dominant(group["bottleneck_category"]),
                    "dominant_blocked_reason": self._dominant(group["blocked_reason"]),
                }
            )
            rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def _counter(frame: pd.DataFrame, column: str) -> dict[str, int]:
        if column not in frame.columns:
            return {}
        counts = (
            frame[column]
            .dropna()
            .astype(str)
            .value_counts()
            .sort_index()
        )
        return {str(key): int(value) for key, value in counts.items()}

    @staticmethod
    def _dominant(series: pd.Series) -> str | None:
        filtered = series.dropna().astype(str)
        if filtered.empty:
            return None
        return str(filtered.value_counts().idxmax())

    def _bottleneck_category(
        self,
        *,
        blocked_reason: str | None,
        attractive_direction: str,
        attractive_side_executable: bool,
        executable_ask: float | None,
        spread: float | None,
        ask_depth: Any,
        stale: bool,
        edge: float,
    ) -> str:
        if attractive_direction != "none" and not attractive_side_executable:
            return "directional_edge_not_executable"
        if blocked_reason in self.NO_EXECUTABLE_REASONS or executable_ask is None:
            return "no_executable_market"
        if blocked_reason in self.BOOK_QUALITY_REASONS:
            return "book_quality_issue"
        if stale:
            return "stale_snapshot"
        if blocked_reason in self.NO_EDGE_REASONS or blocked_reason == "no_directional_edge" or edge <= 0:
            return "no_edge"
        if blocked_reason is None:
            return "tradable_candidate"
        if spread is not None and spread > 0:
            return "book_quality_issue"
        if isinstance(ask_depth, (int, float)) and float(ask_depth) <= 0:
            return "book_quality_issue"
        return "other"

    @staticmethod
    def _directional_summary(frame: pd.DataFrame) -> dict[str, int]:
        if frame.empty:
            return {}
        return {
            "no_attractive_yes_but_attractive_no": int(
                frame["no_attractive_yes_but_attractive_no"].fillna(False).sum()
            ),
            "no_real_edge_in_any_direction": int(
                frame["no_real_edge_in_any_direction"].fillna(False).sum()
            ),
            "directional_edge_but_not_executable": int(
                frame["directional_edge_but_not_executable"].fillna(False).sum()
            ),
        }

    @staticmethod
    def _lead_time_bucket(lead_time_hours: float) -> str:
        if lead_time_hours < 6:
            return "lt_6h"
        if lead_time_hours < 12:
            return "6_12h"
        if lead_time_hours < 24:
            return "12_24h"
        if lead_time_hours < 48:
            return "24_48h"
        if lead_time_hours < 72:
            return "48_72h"
        return "72h_plus"
