"""Deep end-to-end audit helpers for executable directional edge evaluation."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from weather_polymarket_bot.domain.models import MarketSignal, OrderBookSnapshot, WeatherMarket
from weather_polymarket_bot.models.risk.limits import RiskLimits


class EdgePipelineAuditService:
    """Build detailed audit artifacts for fresh live markets."""

    def build_rows(
        self,
        *,
        market: WeatherMarket,
        signal: MarketSignal,
        orderbook_snapshot: OrderBookSnapshot,
        fresh_event: dict[str, Any] | None,
        decisions: list[dict[str, Any]],
        risk_limits: RiskLimits,
        sample_type: str,
        sample_outcomes_per_market: int | None,
        run_timestamp: datetime,
    ) -> list[dict[str, Any]]:
        outcome_by_label = {outcome.outcome_label: outcome for outcome in signal.outcomes}
        decision_by_label = {
            str(item.get("outcome_label")): item for item in decisions if item.get("outcome_label")
        }
        fresh_market_by_id = {}
        if fresh_event is not None:
            for item in fresh_event.get("markets") or []:
                market_id = item.get("id")
                if market_id is not None:
                    fresh_market_by_id[str(market_id)] = item

        evaluation_local_time = self._evaluation_local_time(signal, run_timestamp)
        total_buckets = len(signal.outcomes)
        eliminated_labels = {
            outcome.outcome_label
            for outcome in signal.outcomes
            if "eliminated_by_observation" in outcome.reasons
        }
        feasible_bucket_count = total_buckets - len(eliminated_labels)
        probability_sum = sum(float(value) for value in signal.fair_probabilities.values())
        probability_sum_ok = abs(probability_sum - 1.0) <= 1e-6
        minutes_to_resolution = self._minutes_to_resolution(market, fresh_event=fresh_event)

        contracts = market.contracts
        if sample_outcomes_per_market is not None:
            contracts = contracts[:sample_outcomes_per_market]

        rows: list[dict[str, Any]] = []
        for contract in contracts:
            label = contract.bucket_label or contract.title
            outcome = outcome_by_label.get(label)
            if outcome is None:
                continue
            decision = decision_by_label.get(label, {})
            fresh_contract = fresh_market_by_id.get(contract.market_id, {})
            yes_diag = (orderbook_snapshot.yes_diagnostics or orderbook_snapshot.diagnostics).get(
                label, {}
            )
            no_diag = orderbook_snapshot.no_diagnostics.get(label, {})
            selected_direction = outcome.selected_direction
            selected_side = (
                "yes"
                if selected_direction == "buy_yes"
                else "no"
                if selected_direction == "buy_no"
                else None
            )
            selected_diag = (
                yes_diag if selected_side == "yes" else no_diag if selected_side == "no" else {}
            )
            selected_depth = selected_diag.get("ask_depth")
            selected_fetch_status = selected_diag.get("fetch_status")
            fresh_yes_token, fresh_no_token = self._fresh_tokens(fresh_contract)
            local_yes_token = contract.token_ids.get("Yes") or contract.token_ids.get("YES")
            local_no_token = contract.token_ids.get("No") or contract.token_ids.get("NO")
            mapping_status = self._mapping_status(
                local_yes=local_yes_token,
                local_no=local_no_token,
                fresh_yes=fresh_yes_token,
                fresh_no=fresh_no_token,
                fresh_contract=fresh_contract if fresh_contract else None,
            )
            raw_yes_edge = self._edge(outcome.fair_probability, outcome.yes_market_ask_probability)
            raw_no_edge = self._edge(outcome.fair_no_probability, outcome.no_market_ask_probability)
            selected_edge_policy_passed = (
                outcome.buy_yes_edge_policy_passed
                if selected_direction == "buy_yes"
                else outcome.buy_no_edge_policy_passed
                if selected_direction == "buy_no"
                else False
            )
            rows.append(
                {
                    "sample_type": sample_type,
                    "market_group_id": market.market_group_id,
                    "event_id": market.event_id,
                    "event_title": market.question,
                    "slug": market.slug,
                    "target_date": (
                        None if market.target_date is None else market.target_date.isoformat()
                    ),
                    "market_active_local": market.active,
                    "market_closed_local": market.closed,
                    "fresh_event_active": None
                    if fresh_event is None
                    else fresh_event.get("active"),
                    "fresh_event_closed": None
                    if fresh_event is None
                    else fresh_event.get("closed"),
                    "fresh_event_enable_order_book": (
                        None if fresh_event is None else fresh_event.get("enableOrderBook")
                    ),
                    "fresh_event_end_time": None
                    if fresh_event is None
                    else fresh_event.get("endDate"),
                    "fresh_event_resolution_time": (
                        None if fresh_event is None else fresh_event.get("resolutionDate")
                    ),
                    "market_id": contract.market_id,
                    "contract_slug": contract.slug,
                    "outcome_label": label,
                    "contract_active_local": contract.active,
                    "contract_closed_local": contract.closed,
                    "contract_accepting_orders_local": contract.accepting_orders,
                    "contract_enable_order_book_local": contract.enable_order_book,
                    "contract_end_time_local": (
                        None if contract.end_time is None else contract.end_time.isoformat()
                    ),
                    "contract_resolution_time_local": (
                        None
                        if contract.resolution_time is None
                        else contract.resolution_time.isoformat()
                    ),
                    "fresh_contract_active": fresh_contract.get("active"),
                    "fresh_contract_closed": fresh_contract.get("closed"),
                    "fresh_contract_accepting_orders": fresh_contract.get("acceptingOrders"),
                    "fresh_contract_enable_order_book": fresh_contract.get("enableOrderBook"),
                    "fresh_contract_end_time": fresh_contract.get("endDate"),
                    "fresh_contract_resolution_time": fresh_contract.get("resolutionDate"),
                    "yes_token_id_local": local_yes_token,
                    "no_token_id_local": local_no_token,
                    "yes_token_id_fresh": fresh_yes_token,
                    "no_token_id_fresh": fresh_no_token,
                    "mapping_status": mapping_status,
                    "selected_model_variant": signal.metadata.get("selected_model_variant"),
                    "probability_mode": signal.metadata.get("probability_mode"),
                    "selection_reason": signal.metadata.get("selection_reason"),
                    "station_trust_status": signal.metadata.get("station_trust_status"),
                    "regime_trust_status": signal.metadata.get("regime_trust_status"),
                    "trust_failure_reason": signal.metadata.get("trust_failure_reason"),
                    "fair_probability": outcome.fair_probability,
                    "fair_no_probability": outcome.fair_no_probability,
                    "probability_sum": probability_sum,
                    "probability_sum_ok": probability_sum_ok,
                    "buy_yes_executable_bid": outcome.yes_market_bid_probability,
                    "buy_yes_executable_ask": outcome.yes_market_ask_probability,
                    "buy_no_executable_bid": outcome.no_market_bid_probability,
                    "buy_no_executable_ask": outcome.no_market_ask_probability,
                    "buy_yes_raw_edge": raw_yes_edge,
                    "buy_no_raw_edge": raw_no_edge,
                    "buy_yes_model_edge": outcome.buy_yes_edge,
                    "buy_no_model_edge": outcome.buy_no_edge,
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
                    "uncertainty_std_c": outcome.uncertainty_std_c,
                    "uncertainty_tier": outcome.uncertainty_tier,
                    "uncertainty_fallback_level": outcome.uncertainty_fallback_level,
                    "selected_direction": selected_direction,
                    "selected_token_id": outcome.selected_token_id,
                    "selected_market_bid_probability": outcome.selected_market_bid_probability,
                    "selected_market_ask_probability": outcome.selected_market_ask_probability,
                    "selected_edge": outcome.selected_edge,
                    "selected_relative_edge": outcome.selected_relative_edge,
                    "selected_net_ev": outcome.selected_net_ev,
                    "selected_net_relative_edge": outcome.selected_net_relative_edge,
                    "selected_uncertainty_hurdle": outcome.selected_uncertainty_hurdle,
                    "selected_relative_hurdle": outcome.selected_relative_hurdle,
                    "selected_effective_ask_probability": outcome.selected_effective_ask_probability,
                    "selected_side_executable": outcome.selected_side_executable,
                    "attractive_direction": outcome.attractive_direction,
                    "attractive_side_executable": outcome.attractive_side_executable,
                    "buy_yes_reasons": list(outcome.buy_yes_reasons),
                    "buy_no_reasons": list(outcome.buy_no_reasons),
                    "pricing_action": outcome.action.value,
                    "pricing_reasons": list(outcome.reasons),
                    "simulation_trade_allowed": bool(decision.get("trade_allowed", False)),
                    "simulation_trade_allowed_reason": decision.get("trade_allowed_reason"),
                    "simulation_blocked_reason": decision.get("blocked_reason"),
                    "simulation_blocked_reasons": list(decision.get("blocked_reasons", [])),
                    "simulated_position_size_usd": decision.get("simulated_position_size_usd"),
                    "yes_fetch_status": yes_diag.get("fetch_status"),
                    "yes_http_status": yes_diag.get("http_status"),
                    "yes_best_bid": yes_diag.get("best_bid"),
                    "yes_best_ask": yes_diag.get("best_ask"),
                    "yes_bid_depth": yes_diag.get("bid_depth"),
                    "yes_ask_depth": yes_diag.get("ask_depth"),
                    "yes_book_state": yes_diag.get("book_state"),
                    "yes_book_timestamp": yes_diag.get("book_timestamp"),
                    "yes_snapshot_age_seconds": yes_diag.get("snapshot_age_seconds"),
                    "no_fetch_status": no_diag.get("fetch_status"),
                    "no_http_status": no_diag.get("http_status"),
                    "no_best_bid": no_diag.get("best_bid"),
                    "no_best_ask": no_diag.get("best_ask"),
                    "no_bid_depth": no_diag.get("bid_depth"),
                    "no_ask_depth": no_diag.get("ask_depth"),
                    "no_book_state": no_diag.get("book_state"),
                    "no_book_timestamp": no_diag.get("book_timestamp"),
                    "no_snapshot_age_seconds": no_diag.get("snapshot_age_seconds"),
                    "headline_best_bid": yes_diag.get("displayed_best_bid"),
                    "headline_best_ask": yes_diag.get("displayed_best_ask"),
                    "headline_last_trade_price": yes_diag.get("displayed_last_trade_price"),
                    "headline_spread": yes_diag.get("displayed_spread"),
                    "headline_quote_exists": any(
                        value is not None
                        for value in (
                            yes_diag.get("displayed_best_bid"),
                            yes_diag.get("displayed_best_ask"),
                            yes_diag.get("displayed_last_trade_price"),
                        )
                    ),
                    "headline_used_in_trade_logic": False,
                    "market_selected": True,
                    "contract_currently_tradeable": self._bool(
                        fresh_contract.get("active", contract.active)
                    )
                    and not self._bool(fresh_contract.get("closed", contract.closed))
                    and self._bool(fresh_contract.get("acceptingOrders", contract.accepting_orders))
                    and self._bool(
                        fresh_contract.get("enableOrderBook", contract.enable_order_book),
                        default=True,
                    ),
                    "selected_side_has_book": bool(
                        selected_fetch_status == "ok"
                        and (
                            outcome.selected_market_bid_probability is not None
                            or outcome.selected_market_ask_probability is not None
                        )
                    ),
                    "selected_side_has_best_ask": outcome.selected_market_ask_probability
                    is not None,
                    "selected_side_depth": selected_depth,
                    "selected_side_depth_ok": self._depth_ok(selected_depth, risk_limits),
                    "trust_eligible": (
                        signal.metadata.get("station_trust_status") == "trusted"
                        and signal.metadata.get("regime_trust_status") == "trusted"
                    ),
                    "selected_net_ev_positive": (
                        outcome.selected_net_ev is not None and outcome.selected_net_ev > 0
                    ),
                    "selected_edge_positive": (
                        outcome.selected_edge is not None and outcome.selected_edge > 0
                    ),
                    "selected_edge_policy_passed": selected_edge_policy_passed,
                    "selected_size_positive": outcome.size_usd > 0,
                    "final_allow": bool(decision.get("trade_allowed", False)),
                    "final_blocked_reason": (
                        decision.get("blocked_reason")
                        or (outcome.reasons[0] if outcome.reasons else None)
                    ),
                    "evaluation_timestamp_utc": run_timestamp.astimezone(UTC).isoformat(),
                    "evaluation_local_time": evaluation_local_time,
                    "minutes_to_resolution": minutes_to_resolution,
                    "feasible_bucket_count": feasible_bucket_count,
                    "eliminated_bucket_count": len(eliminated_labels),
                    "likely_late_day_more_candidates": len(eliminated_labels) > 0,
                    "multi_bucket_view_note": (
                        "NO on a bucket is the complement of that bucket across the rest of the event, "
                        "not the same thing as YES on any single other bucket."
                    ),
                }
            )
        return rows

    def build_report(self, *, frame: pd.DataFrame) -> dict[str, Any]:
        if frame.empty:
            return {"status": "no_rows"}
        trusted_current = frame[
            (frame["sample_type"] == "trusted_current")
            & frame["fresh_event_closed"].fillna(False).eq(False)
        ]
        return {
            "status": "ok",
            "overall": {
                "row_count": len(frame),
                "market_count": int(frame["market_group_id"].nunique()),
                "trusted_current_market_count": int(
                    frame.loc[
                        frame["sample_type"] == "trusted_current", "market_group_id"
                    ].nunique()
                ),
                "trusted_current_open_market_count": int(
                    trusted_current["market_group_id"].nunique()
                ),
                "mapping_issue_count": int(
                    (
                        ~frame["mapping_status"].isin(
                            ["verified_yes_no_mapping", "fresh_only_mapping_available"]
                        )
                    ).sum()
                ),
                "bucket_sum_issue_count": int((~frame["probability_sum_ok"].fillna(False)).sum()),
            },
            "sample_type_counts": self._counter(frame["sample_type"]),
            "final_blocked_reason_counts": self._counter(frame["final_blocked_reason"]),
            "pricing_reason_counts": self._explode_counter(frame["pricing_reasons"]),
            "simulation_blocked_reason_counts": self._counter(frame["simulation_blocked_reason"]),
            "selected_direction_counts": self._counter(frame["selected_direction"]),
            "root_cause_counts": self._counter(frame["root_cause"]),
            "timing_summary": {
                "rows_with_eliminated_buckets": int(
                    frame["likely_late_day_more_candidates"].fillna(False).sum()
                ),
                "average_minutes_to_resolution": self._float_or_none(
                    pd.to_numeric(frame["minutes_to_resolution"], errors="coerce").mean()
                ),
            },
            "market_summaries": self._market_summaries(frame),
        }

    def enrich_root_causes(self, frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            return frame
        enriched = frame.copy()
        enriched["root_cause"] = enriched.apply(self._root_cause, axis=1)
        return enriched

    def write_artifacts(
        self,
        *,
        report: dict[str, Any],
        frame: pd.DataFrame,
        report_path: str,
        outcomes_csv_path: str,
        markdown_path: str,
        market_summary_csv_path: str,
    ) -> None:
        report_file = Path(report_path)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

        outcomes_file = Path(outcomes_csv_path)
        outcomes_file.parent.mkdir(parents=True, exist_ok=True)
        output = frame.copy()
        for column in [
            "pricing_reasons",
            "buy_yes_reasons",
            "buy_no_reasons",
            "simulation_blocked_reasons",
        ]:
            if column in output.columns:
                output[column] = output[column].apply(json.dumps)
        output.to_csv(outcomes_file, index=False)

        market_summary = self._market_summary_frame(frame)
        market_summary_file = Path(market_summary_csv_path)
        market_summary_file.parent.mkdir(parents=True, exist_ok=True)
        market_summary.to_csv(market_summary_file, index=False)

        markdown_file = Path(markdown_path)
        markdown_file.parent.mkdir(parents=True, exist_ok=True)
        markdown_file.write_text(self._markdown(frame, market_summary), encoding="utf-8")

    def _market_summary_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for (sample_type, market_group_id, event_title), group in frame.groupby(
            ["sample_type", "market_group_id", "event_title"], dropna=False
        ):
            rows.append(
                {
                    "sample_type": sample_type,
                    "market_group_id": market_group_id,
                    "event_title": event_title,
                    "row_count": len(group),
                    "probability_sum": self._float_or_none(
                        group["probability_sum"].dropna().iloc[0]
                        if not group["probability_sum"].dropna().empty
                        else None
                    ),
                    "probability_sum_ok": bool(group["probability_sum_ok"].fillna(False).all()),
                    "feasible_bucket_count": self._int_or_none(
                        group["feasible_bucket_count"].dropna().iloc[0]
                        if not group["feasible_bucket_count"].dropna().empty
                        else None
                    ),
                    "eliminated_bucket_count": self._int_or_none(
                        group["eliminated_bucket_count"].dropna().iloc[0]
                        if not group["eliminated_bucket_count"].dropna().empty
                        else None
                    ),
                    "fresh_event_closed": bool(group["fresh_event_closed"].fillna(False).all()),
                    "any_yes_books": bool(group["yes_fetch_status"].eq("ok").any()),
                    "any_no_books": bool(group["no_fetch_status"].eq("ok").any()),
                    "any_trade_allowed": bool(group["final_allow"].fillna(False).any()),
                    "dominant_root_cause": self._dominant(group["root_cause"]),
                }
            )
        return pd.DataFrame(rows)

    def _market_summaries(self, frame: pd.DataFrame) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        return self._market_summary_frame(frame).to_dict(orient="records")

    def _markdown(self, frame: pd.DataFrame, market_summary: pd.DataFrame) -> str:
        lines = ["# Edge Pipeline Audit", ""]
        if frame.empty:
            lines.append("No rows.")
            return "\n".join(lines)
        lines.extend(
            [
                "## Market Summary",
                "",
                self._markdown_table(market_summary),
                "",
                "## Outcome Trace",
                "",
            ]
        )
        columns = [
            "sample_type",
            "event_title",
            "outcome_label",
            "fresh_contract_enable_order_book",
            "fresh_contract_closed",
            "fresh_contract_accepting_orders",
            "mapping_status",
            "fair_probability",
            "buy_yes_executable_ask",
            "buy_no_executable_ask",
            "buy_yes_raw_edge",
            "buy_no_raw_edge",
            "selected_direction",
            "selected_net_ev",
            "final_blocked_reason",
            "root_cause",
        ]
        lines.append(self._markdown_table(frame.loc[:, columns]))
        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _markdown_table(frame: pd.DataFrame) -> str:
        if frame.empty:
            return "_No rows_"
        headers = [str(column) for column in frame.columns]
        rows = []
        for record in frame.to_dict(orient="records"):
            rows.append(
                [
                    ""
                    if value is None or (isinstance(value, float) and pd.isna(value))
                    else str(value)
                    for value in (record.get(column) for column in frame.columns)
                ]
            )
        widths = [
            max(len(headers[index]), *(len(row[index]) for row in rows))
            for index in range(len(headers))
        ]
        header_line = "| " + " | ".join(
            header.ljust(widths[index]) for index, header in enumerate(headers)
        ) + " |"
        separator_line = "| " + " | ".join("-" * widths[index] for index in range(len(headers))) + " |"
        body_lines = [
            "| " + " | ".join(row[index].ljust(widths[index]) for index in range(len(headers))) + " |"
            for row in rows
        ]
        return "\n".join([header_line, separator_line, *body_lines])

    @staticmethod
    def _fresh_tokens(fresh_contract: dict[str, Any]) -> tuple[str | None, str | None]:
        if not fresh_contract:
            return None, None
        outcomes = fresh_contract.get("outcomes") or []
        token_ids = fresh_contract.get("clobTokenIds") or []
        if isinstance(outcomes, str):
            outcomes = json.loads(outcomes)
        if isinstance(token_ids, str):
            token_ids = json.loads(token_ids)
        mapping = {
            str(outcomes[index]): str(token_ids[index])
            for index in range(min(len(outcomes), len(token_ids)))
        }
        return mapping.get("Yes") or mapping.get("YES"), mapping.get("No") or mapping.get("NO")

    @staticmethod
    def _mapping_status(
        *,
        local_yes: str | None,
        local_no: str | None,
        fresh_yes: str | None,
        fresh_no: str | None,
        fresh_contract: dict[str, Any] | None,
    ) -> str:
        if fresh_contract is None:
            return "fresh_contract_missing"
        if (
            local_yes == fresh_yes
            and local_no == fresh_no
            and fresh_yes is not None
            and fresh_no is not None
        ):
            return "verified_yes_no_mapping"
        if (
            local_yes is None
            and local_no is None
            and fresh_yes is not None
            and fresh_no is not None
        ):
            return "fresh_only_mapping_available"
        return "token_mismatch"

    @staticmethod
    def _evaluation_local_time(signal: MarketSignal, run_timestamp: datetime) -> str:
        timezone_name = str(signal.feature_snapshot.metadata.get("station_timezone", "UTC"))
        try:
            tz = ZoneInfo(timezone_name)
        except Exception:
            tz = ZoneInfo("UTC")
        return run_timestamp.astimezone(tz).isoformat()

    @staticmethod
    def _minutes_to_resolution(
        market: WeatherMarket,
        *,
        fresh_event: dict[str, Any] | None,
    ) -> float | None:
        candidates: list[datetime] = []
        for contract in market.contracts:
            for value in (contract.resolution_time, contract.end_time):
                if value is not None:
                    candidates.append(
                        value if value.tzinfo is not None else value.replace(tzinfo=UTC)
                    )
        if fresh_event is not None:
            for field in ("resolutionDate", "endDate"):
                raw = fresh_event.get(field)
                if raw:
                    parsed = pd.to_datetime(raw, utc=True).to_pydatetime()
                    candidates.append(parsed)
        if not candidates:
            return None
        deadline = min(candidates)
        return max((deadline - datetime.now(UTC)).total_seconds() / 60.0, 0.0)

    @staticmethod
    def _edge(fair_probability: Any, ask_probability: Any) -> float | None:
        if fair_probability is None or ask_probability is None:
            return None
        try:
            return float(fair_probability) - float(ask_probability)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _bool(value: Any, default: bool = False) -> bool:
        if value is None:
            return default
        return bool(value)

    @staticmethod
    def _depth_ok(depth: Any, risk_limits: RiskLimits) -> bool:
        try:
            return float(depth) >= risk_limits.min_orderbook_depth
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _root_cause(row: pd.Series) -> str:
        if row.get("mapping_status") not in {
            "verified_yes_no_mapping",
            "fresh_only_mapping_available",
        }:
            return "market_price_bucket_logic_bug"
        if row.get("fresh_contract_enable_order_book") is False:
            return "not_clob_tradeable"
        if bool(row.get("likely_late_day_more_candidates")) and "eliminated_by_observation" in (
            row.get("pricing_reasons") or []
        ):
            return "timing_evaluation_window"
        if row.get("final_blocked_reason") == "too_close_to_resolution":
            return "timing_evaluation_window"
        if bool(row.get("fresh_event_closed")):
            return "inactive_resolved_stale"
        if (
            bool(row.get("fresh_contract_closed"))
            or row.get("fresh_contract_accepting_orders") is False
        ):
            return "contract_inactive_within_live_event"
        if row.get("selected_direction") not in {"buy_yes", "buy_no"}:
            return "true_lack_of_edge"
        if row.get("selected_direction") in {"buy_yes", "buy_no"} and not bool(
            row.get("selected_side_has_book")
        ):
            return "edge_exists_but_no_executable_orderbook"
        if row.get("selected_net_ev_positive") and not bool(row.get("final_allow")):
            return "later_filter_chain_block"
        if not row.get("selected_net_ev_positive"):
            return "true_lack_of_edge"
        return "other"

    @staticmethod
    def _counter(series: pd.Series) -> dict[str, int]:
        if series.empty:
            return {}
        counts = series.dropna().astype(str).value_counts().sort_index()
        return {str(key): int(value) for key, value in counts.items()}

    @staticmethod
    def _explode_counter(series: pd.Series) -> dict[str, int]:
        counter: Counter[str] = Counter()
        for item in series.dropna():
            if isinstance(item, list):
                counter.update(str(value) for value in item)
        return dict(sorted(counter.items()))

    @staticmethod
    def _dominant(series: pd.Series) -> str | None:
        counts = series.dropna().astype(str).value_counts()
        if counts.empty:
            return None
        return str(counts.index[0])

    @staticmethod
    def _float_or_none(value: Any) -> float | None:
        try:
            if value is None or pd.isna(value):
                return None
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _int_or_none(value: Any) -> int | None:
        try:
            if value is None or pd.isna(value):
                return None
            return int(value)
        except (TypeError, ValueError):
            return None
