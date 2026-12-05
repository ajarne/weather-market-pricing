"""Manual verification helpers for market selection, token mapping, and execution data."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from dateutil import parser as date_parser

from weather_polymarket_bot.domain.models import MarketSignal, WeatherMarket
from weather_polymarket_bot.integrations.polymarket.clob_client import ClobClient
from weather_polymarket_bot.integrations.polymarket.orderbook import build_outcome_orderbook
from weather_polymarket_bot.utils.clock import utc_now


def _coerce_float(value: Any) -> float | None:
    if value in (None, "", "None"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith("[") and raw.endswith("]"):
            try:
                loaded = json.loads(raw)
            except json.JSONDecodeError:
                return [raw]
            return loaded if isinstance(loaded, list) else [loaded]
        return [raw]
    return [value]


def _parse_datetime(value: Any) -> datetime | None:
    if value in (None, "", "None"):
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    return date_parser.parse(str(value))


class MarketExecutionVerificationService:
    """Build human-readable verification reports for execution-data sanity checks."""

    def __init__(self, *, clob_client: ClobClient) -> None:
        self.clob_client = clob_client

    def build_rows(
        self,
        *,
        market: WeatherMarket,
        signal: MarketSignal | None,
        fresh_event: dict[str, Any] | None,
        sample_type: str,
        sample_outcomes_per_market: int | None,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        outcome_by_label = (
            {}
            if signal is None
            else {outcome.outcome_label: outcome for outcome in signal.outcomes}
        )
        snapshot_by_label = (
            {}
            if signal is None
            else {
                label: value
                for label, value in signal.metadata.get("market_data_details", {}).items()
                if isinstance(value, dict)
            }
        )
        fresh_market_by_id: dict[str, dict[str, Any]] = {}
        if fresh_event is not None:
            for item in fresh_event.get("markets") or []:
                market_id = item.get("id")
                if market_id is not None:
                    fresh_market_by_id[str(market_id)] = item
        contracts = market.contracts
        if sample_outcomes_per_market is not None:
            contracts = contracts[:sample_outcomes_per_market]
        now = utc_now()
        for contract in contracts:
            label = contract.bucket_label or contract.title
            local_yes = contract.token_ids.get("Yes") or contract.token_ids.get("YES")
            local_no = contract.token_ids.get("No") or contract.token_ids.get("NO")
            fresh_contract = fresh_market_by_id.get(contract.market_id)
            fresh_yes, fresh_no = self._fresh_token_ids(fresh_contract)
            selected_yes = local_yes or fresh_yes
            outcome = outcome_by_label.get(label)
            snapshot_detail = snapshot_by_label.get(label, {})
            yes_result = (
                self.clob_client.get_order_book_result(selected_yes)
                if selected_yes
                else None
            )
            other_token = local_no or fresh_no
            no_result = (
                self.clob_client.get_order_book_result(other_token)
                if other_token
                else None
            )
            yes_book = self._book_fields(
                result=yes_result,
                market_id=contract.market_id,
                token_id=selected_yes,
                outcome_label=label,
            )
            no_book = self._book_fields(
                result=no_result,
                market_id=contract.market_id,
                token_id=local_no or fresh_no,
                outcome_label=f"{label} [NO]",
            )
            displayed_payload = fresh_contract or contract.raw_payload
            displayed_best_bid = _coerce_float(displayed_payload.get("bestBid"))
            displayed_best_ask = _coerce_float(displayed_payload.get("bestAsk"))
            displayed_last_trade_price = _coerce_float(displayed_payload.get("lastTradePrice"))
            headline_quote_exists = any(
                value is not None
                for value in (displayed_best_bid, displayed_best_ask, displayed_last_trade_price)
            )
            fresh_event_active = None if fresh_event is None else bool(fresh_event.get("active"))
            fresh_event_closed = None if fresh_event is None else bool(fresh_event.get("closed"))
            fresh_event_end_time = None if fresh_event is None else fresh_event.get("endDate")
            fresh_contract_active = (
                None if fresh_contract is None else bool(fresh_contract.get("active"))
            )
            fresh_contract_closed = (
                None if fresh_contract is None else bool(fresh_contract.get("closed"))
            )
            fresh_contract_accepting_orders = (
                None if fresh_contract is None else bool(fresh_contract.get("acceptingOrders"))
            )
            local_execution_deadline = self._local_deadline(contract)
            local_execution_window_closed = (
                local_execution_deadline is not None and local_execution_deadline <= now
            )
            mapping_status = self._mapping_status(
                local_yes=local_yes,
                local_no=local_no,
                fresh_yes=fresh_yes,
                fresh_no=fresh_no,
                fresh_contract=fresh_contract,
            )
            executable_edge = None
            if outcome is not None and yes_book["best_ask"] is not None:
                executable_edge = float(outcome.fair_probability) - float(yes_book["best_ask"])
            headline_edge = None
            if outcome is not None and displayed_best_ask is not None:
                headline_edge = float(outcome.fair_probability) - float(displayed_best_ask)
            tradability_reason = self._tradability_reason(
                mapping_status=mapping_status,
                fresh_event_closed=fresh_event_closed,
                fresh_contract_closed=fresh_contract_closed,
                fresh_contract_accepting_orders=fresh_contract_accepting_orders,
                local_execution_window_closed=local_execution_window_closed,
                yes_fetch_status=yes_book["fetch_status"],
                yes_best_ask=yes_book["best_ask"],
                yes_ask_depth=yes_book["ask_depth"],
                yes_snapshot_age_seconds=yes_book["snapshot_age_seconds"],
                headline_quote_exists=headline_quote_exists,
                executable_edge=executable_edge,
            )
            rows.append(
                {
                    "sample_type": sample_type,
                    "market_group_id": market.market_group_id,
                    "event_id": market.event_id,
                    "slug": market.slug,
                    "question": market.question,
                    "city": None if market.parsed_rules is None else market.parsed_rules.city,
                    "station_code": (
                        None
                        if market.parsed_rules is None or market.parsed_rules.station is None
                        else market.parsed_rules.station.station_code
                    ),
                    "target_date": (
                        None if market.target_date is None else market.target_date.isoformat()
                    ),
                    "local_scope_active": market.active,
                    "local_db_closed": market.closed,
                    "local_execution_deadline": (
                        None
                        if local_execution_deadline is None
                        else local_execution_deadline.isoformat()
                    ),
                    "local_execution_window_closed": local_execution_window_closed,
                    "fresh_event_found": fresh_event is not None,
                    "fresh_event_active": fresh_event_active,
                    "fresh_event_closed": fresh_event_closed,
                    "fresh_event_end_time": fresh_event_end_time,
                    "market_id": contract.market_id,
                    "contract_slug": contract.slug,
                    "outcome_label": label,
                    "contract_question": contract.question,
                    "fresh_contract_found": fresh_contract is not None,
                    "fresh_contract_active": fresh_contract_active,
                    "fresh_contract_closed": fresh_contract_closed,
                    "fresh_contract_accepting_orders": fresh_contract_accepting_orders,
                    "fresh_contract_enable_order_book": (
                        None if fresh_contract is None else fresh_contract.get("enableOrderBook")
                    ),
                    "fresh_contract_end_time": (
                        None if fresh_contract is None else fresh_contract.get("endDate")
                    ),
                    "fresh_contract_resolution_time": (
                        None if fresh_contract is None else fresh_contract.get("resolutionDate")
                    ),
                    "headline_price_source": (
                        "gamma.events[].markets[].bestBid/bestAsk/lastTradePrice"
                    ),
                    "executable_price_source": "clob.book?token_id=<selected_outcome_token>",
                    "headline_quote_exists": headline_quote_exists,
                    "displayed_best_bid": displayed_best_bid,
                    "displayed_best_ask": displayed_best_ask,
                    "displayed_last_trade_price": displayed_last_trade_price,
                    "displayed_spread": None
                    if displayed_best_bid is None or displayed_best_ask is None
                    else displayed_best_ask - displayed_best_bid,
                    "selected_token_side": "Yes",
                    "selected_token_id": selected_yes,
                    "selected_token_mapping_method": "yes_token",
                    "local_yes_token_id": local_yes,
                    "local_no_token_id": local_no,
                    "fresh_yes_token_id": fresh_yes,
                    "fresh_no_token_id": fresh_no,
                    "mapping_status": mapping_status,
                    "yes_book_fetch_status": yes_book["fetch_status"],
                    "yes_book_http_status": yes_book["http_status"],
                    "yes_book_exists": yes_book["exists"],
                    "yes_best_bid": yes_book["best_bid"],
                    "yes_best_ask": yes_book["best_ask"],
                    "yes_bid_depth": yes_book["bid_depth"],
                    "yes_ask_depth": yes_book["ask_depth"],
                    "yes_book_timestamp": yes_book["book_timestamp"],
                    "yes_snapshot_age_seconds": yes_book["snapshot_age_seconds"],
                    "no_book_fetch_status": no_book["fetch_status"],
                    "no_book_http_status": no_book["http_status"],
                    "no_book_exists": no_book["exists"],
                    "no_best_bid": no_book["best_bid"],
                    "no_best_ask": no_book["best_ask"],
                    "no_bid_depth": no_book["bid_depth"],
                    "no_ask_depth": no_book["ask_depth"],
                    "no_book_timestamp": no_book["book_timestamp"],
                    "no_snapshot_age_seconds": no_book["snapshot_age_seconds"],
                    "fair_probability": (
                        None if outcome is None else float(outcome.fair_probability)
                    ),
                    "signal_market_bid_probability": (
                        None if outcome is None else outcome.market_bid_probability
                    ),
                    "signal_market_ask_probability": (
                        None if outcome is None else outcome.market_ask_probability
                    ),
                    "headline_edge": headline_edge,
                    "executable_edge": executable_edge,
                    "selected_model_variant": (
                        None if signal is None else signal.metadata.get("selected_model_variant")
                    ),
                    "selection_reason": (
                        None if signal is None else signal.metadata.get("selection_reason")
                    ),
                    "station_trust_status": (
                        None if signal is None else signal.metadata.get("station_trust_status")
                    ),
                    "regime_trust_status": (
                        None if signal is None else signal.metadata.get("regime_trust_status")
                    ),
                    "pricing_action": None if outcome is None else outcome.action.value,
                    "pricing_reasons": [] if outcome is None else list(outcome.reasons),
                    "signal_blocked_reason": self._first_reason(outcome),
                    "tradability_reason": tradability_reason,
                    "market_data_summary": json.dumps(snapshot_detail, sort_keys=True),
                }
            )
        return rows

    def build_report(self, *, rows: list[dict[str, Any]]) -> tuple[dict[str, Any], pd.DataFrame]:
        frame = pd.DataFrame(rows)
        if frame.empty:
            return {"status": "no_rows"}, frame
        if "decision_bottleneck" not in frame.columns:
            frame = self.enrich_decision_bottlenecks(frame)
        report = {
            "status": "ok",
            "overall": {
                "row_count": len(frame),
                "market_count": int(frame["market_group_id"].nunique()),
                "sample_types": sorted(frame["sample_type"].dropna().astype(str).unique().tolist()),
                "headline_quote_count": int(frame["headline_quote_exists"].fillna(False).sum()),
                "yes_book_exists_count": int(frame["yes_book_exists"].fillna(False).sum()),
                "no_book_exists_count": int(frame["no_book_exists"].fillna(False).sum()),
                "mapping_issue_count": int(
                    (frame["mapping_status"] != "verified_yes_no_mapping").sum()
                ),
                "stale_or_inactive_count": int(
                    frame["tradability_reason"]
                    .isin(["stale_or_closed_market", "contract_inactive"])
                    .sum()
                ),
            },
            "sample_type_counts": self._counter(frame, "sample_type"),
            "tradability_reason_counts": self._counter(frame, "tradability_reason"),
            "yes_fetch_status_counts": self._counter(frame, "yes_book_fetch_status"),
            "no_fetch_status_counts": self._counter(frame, "no_book_fetch_status"),
            "decision_bottleneck_counts": self._counter(
                frame,
                "decision_bottleneck",
            ),
            "markets": self._market_summaries(frame),
        }
        return report, frame

    def write_artifacts(
        self,
        *,
        report: dict[str, Any],
        frame: pd.DataFrame,
        report_path: str | None,
        outcomes_csv_path: str | None,
        markdown_path: str | None,
    ) -> None:
        if report_path is not None:
            path = Path(report_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if outcomes_csv_path is not None:
            path = Path(outcomes_csv_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            output = frame.copy()
            if "pricing_reasons" in output.columns:
                output["pricing_reasons"] = output["pricing_reasons"].apply(json.dumps)
            output.to_csv(path, index=False)
        if markdown_path is not None:
            path = Path(markdown_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(self._markdown_table(frame), encoding="utf-8")

    def enrich_decision_bottlenecks(self, frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            return frame
        enriched = frame.copy()
        enriched["decision_bottleneck"] = enriched.apply(self._decision_bottleneck, axis=1)
        return enriched

    def _fresh_token_ids(
        self,
        fresh_contract: dict[str, Any] | None,
    ) -> tuple[str | None, str | None]:
        if fresh_contract is None:
            return None, None
        outcomes = [str(item) for item in _coerce_list(fresh_contract.get("outcomes"))]
        token_ids = [str(item) for item in _coerce_list(fresh_contract.get("clobTokenIds"))]
        mapping = {outcomes[index]: token for index, token in enumerate(token_ids[: len(outcomes)])}
        return (
            mapping.get("Yes") or mapping.get("YES"),
            mapping.get("No") or mapping.get("NO"),
        )

    def _book_fields(
        self,
        *,
        result: dict[str, Any] | None,
        market_id: str,
        token_id: str | None,
        outcome_label: str,
    ) -> dict[str, Any]:
        if result is None:
            return {
                "fetch_status": "missing_token_id",
                "http_status": None,
                "exists": False,
                "best_bid": None,
                "best_ask": None,
                "bid_depth": None,
                "ask_depth": None,
                "book_timestamp": None,
                "snapshot_age_seconds": None,
            }
        payload = result.get("payload")
        if payload is None or token_id is None:
            return {
                "fetch_status": str(result.get("fetch_status", "unknown")),
                "http_status": result.get("http_status"),
                "exists": False,
                "best_bid": None,
                "best_ask": None,
                "bid_depth": None,
                "ask_depth": None,
                "book_timestamp": None,
                "snapshot_age_seconds": None,
            }
        book = build_outcome_orderbook(
            market_id=market_id,
            token_id=token_id,
            outcome_label=outcome_label,
            payload=payload,
        )
        snapshot_age_seconds = None
        if book.timestamp is not None:
            if book.timestamp.tzinfo is None:
                book_timestamp = book.timestamp.replace(tzinfo=UTC)
            else:
                book_timestamp = book.timestamp
            snapshot_age_seconds = max(0.0, (utc_now() - book_timestamp).total_seconds())
        return {
            "fetch_status": str(result.get("fetch_status", "unknown")),
            "http_status": result.get("http_status"),
            "exists": True,
            "best_bid": book.best_bid,
            "best_ask": book.best_ask,
            "bid_depth": book.bid_depth,
            "ask_depth": book.ask_depth,
            "book_timestamp": None if book.timestamp is None else book.timestamp.isoformat(),
            "snapshot_age_seconds": snapshot_age_seconds,
        }

    @staticmethod
    def _local_deadline(contract) -> datetime | None:
        deadline = contract.resolution_time or contract.end_time
        if deadline is None:
            return None
        return deadline if deadline.tzinfo is not None else deadline.replace(tzinfo=UTC)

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
    def _tradability_reason(
        *,
        mapping_status: str,
        fresh_event_closed: bool | None,
        fresh_contract_closed: bool | None,
        fresh_contract_accepting_orders: bool | None,
        local_execution_window_closed: bool,
        yes_fetch_status: str | None,
        yes_best_ask: float | None,
        yes_ask_depth: float | None,
        yes_snapshot_age_seconds: float | None,
        headline_quote_exists: bool,
        executable_edge: float | None,
    ) -> str:
        if mapping_status not in {"verified_yes_no_mapping", "fresh_only_mapping_available"}:
            return "wrong_mapping_or_selection"
        if fresh_event_closed or fresh_contract_closed or fresh_contract_accepting_orders is False:
            return "contract_inactive"
        if yes_fetch_status == "orderbook_disabled":
            return "orderbook_disabled"
        if local_execution_window_closed:
            return "stale_or_closed_market"
        if yes_fetch_status == "no_book":
            if executable_edge is not None and executable_edge > 0:
                return "edge_exists_but_no_executable_orderbook"
            if headline_quote_exists:
                return "headline_only_no_executable_orderbook"
            return "no_executable_orderbook"
        if yes_fetch_status in {"http_error", "request_error"}:
            return "fetch_error"
        if yes_best_ask is None:
            return "missing_best_ask"
        if yes_ask_depth is None or yes_ask_depth <= 0:
            return "insufficient_depth"
        if yes_snapshot_age_seconds is not None and yes_snapshot_age_seconds > 300.0:
            return "stale_snapshot"
        if executable_edge is None or executable_edge <= 0:
            return "model_no_edge"
        return "tradable_candidate"

    @staticmethod
    def _first_reason(outcome) -> str | None:
        if outcome is None or not outcome.reasons:
            return None
        return str(outcome.reasons[0])

    @staticmethod
    def _counter(frame: pd.DataFrame, column: str) -> dict[str, int]:
        if column not in frame.columns:
            return {}
        counts = frame[column].dropna().astype(str).value_counts().sort_index()
        return {str(key): int(value) for key, value in counts.items()}

    def _market_summaries(self, frame: pd.DataFrame) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for (sample_type, market_group_id, question), group in frame.groupby(
            ["sample_type", "market_group_id", "question"],
            dropna=False,
        ):
            rows.append(
                {
                    "sample_type": sample_type,
                    "market_group_id": market_group_id,
                    "question": question,
                    "row_count": len(group),
                    "headline_quote_count": int(group["headline_quote_exists"].fillna(False).sum()),
                    "yes_book_exists_count": int(group["yes_book_exists"].fillna(False).sum()),
                    "no_book_exists_count": int(group["no_book_exists"].fillna(False).sum()),
                    "dominant_tradability_reason": self._dominant(group["tradability_reason"]),
                    "dominant_decision_bottleneck": self._dominant(group["decision_bottleneck"]),
                }
            )
        return rows

    @staticmethod
    def _dominant(series: pd.Series) -> str | None:
        if series.empty:
            return None
        counts = series.dropna().astype(str).value_counts()
        if counts.empty:
            return None
        return str(counts.index[0])

    def _decision_bottleneck(self, row: pd.Series) -> str:
        reason = str(row.get("tradability_reason") or "")
        if reason == "wrong_mapping_or_selection":
            return "wrong_mapping_or_selection"
        if reason in {"stale_or_closed_market", "contract_inactive"}:
            return "inactive_resolved_stale"
        if reason == "orderbook_disabled":
            return "no_executable_orderbook"
        if reason in {
            "edge_exists_but_no_executable_orderbook",
            "headline_only_no_executable_orderbook",
            "no_executable_orderbook",
        }:
            headline_edge = row.get("headline_edge")
            if headline_edge is not None and float(headline_edge) > 0:
                return "edge_exists_but_no_executable_orderbook"
            return "no_executable_orderbook"
        if reason in {"missing_best_ask", "insufficient_depth", "stale_snapshot", "fetch_error"}:
            return "orderbook_exists_but_unusable"
        if reason == "model_no_edge":
            return "model_says_no_edge"
        if reason == "tradable_candidate":
            return "tradable_candidate"
        return "other"

    def _markdown_table(self, frame: pd.DataFrame) -> str:
        if frame.empty:
            return "# Market Execution Verification\n\nNo rows.\n"
        columns = [
            "sample_type",
            "question",
            "outcome_label",
            "fresh_event_closed",
            "fresh_contract_accepting_orders",
            "fresh_contract_enable_order_book",
            "mapping_status",
            "displayed_best_ask",
            "yes_book_fetch_status",
            "yes_best_ask",
            "no_book_fetch_status",
            "tradability_reason",
            "decision_bottleneck",
        ]
        table = frame.loc[:, columns].copy()
        headers = list(table.columns)
        lines = [
            "# Market Execution Verification",
            "",
            "|" + "|".join(headers) + "|",
            "|" + "|".join(["---"] * len(headers)) + "|",
        ]
        for row in table.itertuples(index=False, name=None):
            values = ["" if value is None else str(value) for value in row]
            lines.append("|" + "|".join(values) + "|")
        lines.append("")
        return "\n".join(lines)
