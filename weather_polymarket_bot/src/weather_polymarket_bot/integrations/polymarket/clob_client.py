"""CLOB API client for public order books and isolated live-trading hooks."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import httpx

from weather_polymarket_bot.config import AppSettings
from weather_polymarket_bot.domain.models import BucketContract, OrderBookSnapshot, WeatherMarket
from weather_polymarket_bot.integrations.polymarket.orderbook import build_outcome_orderbook
from weather_polymarket_bot.utils.clock import utc_now
from weather_polymarket_bot.utils.retry import retry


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
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return [value]
            return parsed if isinstance(parsed, list) else [parsed]
        return [value]
    return [value]


class ClobClient:
    """Client for public CLOB market data."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.client = httpx.Client(
            base_url=settings.clob_base_url,
            timeout=settings.request_timeout_seconds,
        )

    @retry(exceptions=(httpx.HTTPError,), attempts=4)
    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        response = self.client.get(path, params=params)
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else {}

    @retry(exceptions=(httpx.RequestError, httpx.HTTPStatusError), attempts=4)
    def _request_order_book(self, token_id: str) -> httpx.Response:
        """Fetch one raw order book response by token id."""

        response = self.client.get("/book", params={"token_id": token_id})
        if response.status_code != 404:
            response.raise_for_status()
        return response

    def get_order_book(self, token_id: str) -> dict[str, Any] | None:
        """Fetch one order book by token id."""

        response = self._request_order_book(token_id)
        if response.status_code == 404:
            return None
        data = response.json()
        return data if isinstance(data, dict) else {}

    def get_order_book_result(self, token_id: str) -> dict[str, Any]:
        """Fetch one order book and return structured diagnostics."""

        try:
            response = self._request_order_book(token_id)
        except httpx.HTTPStatusError as exc:
            status_code = None if exc.response is None else exc.response.status_code
            return {
                "fetch_status": "http_error",
                "http_status": status_code,
                "error": str(exc),
                "payload": None,
            }
        except httpx.RequestError as exc:
            return {
                "fetch_status": "request_error",
                "http_status": None,
                "error": str(exc),
                "payload": None,
            }
        if response.status_code == 404:
            return {
                "fetch_status": "no_book",
                "http_status": 404,
                "error": None,
                "payload": None,
            }
        data = response.json()
        return {
            "fetch_status": "ok",
            "http_status": response.status_code,
            "error": None,
            "payload": data if isinstance(data, dict) else {},
        }

    def build_market_snapshot(self, market: WeatherMarket) -> OrderBookSnapshot:
        """Fetch public order books for YES and NO bucket tokens in a grouped market."""

        yes_books = {}
        no_books = {}
        yes_diagnostics: dict[str, dict[str, Any]] = {}
        no_diagnostics: dict[str, dict[str, Any]] = {}
        raw_payload: dict[str, Any] = {}
        snapshot_time = utc_now()
        for contract in market.contracts:
            outcome_label = contract.bucket_label or contract.title
            yes_token_id, yes_mapping_method = self._resolve_token_id(contract, side="Yes")
            no_token_id, no_mapping_method = self._resolve_token_id(contract, side="No")
            base = self._base_diagnostic(
                contract=contract,
                outcome_label=outcome_label,
                snapshot_time=snapshot_time,
            )
            if contract.closed or not contract.accepting_orders:
                yes_diagnostics[outcome_label] = {
                    **base,
                    "token_id": yes_token_id,
                    "mapping_method": yes_mapping_method,
                    "side": "yes",
                    "fetch_status": "contract_inactive",
                }
                no_diagnostics[outcome_label] = {
                    **base,
                    "token_id": no_token_id,
                    "mapping_method": no_mapping_method,
                    "side": "no",
                    "fetch_status": "contract_inactive",
                }
                continue
            if contract.enable_order_book is False:
                yes_diagnostics[outcome_label] = {
                    **base,
                    "token_id": yes_token_id,
                    "mapping_method": yes_mapping_method,
                    "side": "yes",
                    "fetch_status": "orderbook_disabled",
                }
                no_diagnostics[outcome_label] = {
                    **base,
                    "token_id": no_token_id,
                    "mapping_method": no_mapping_method,
                    "side": "no",
                    "fetch_status": "orderbook_disabled",
                }
                continue
            yes_book, yes_detail = self._side_snapshot(
                contract=contract,
                outcome_label=outcome_label,
                token_id=yes_token_id,
                mapping_method=yes_mapping_method,
                side="yes",
                snapshot_time=snapshot_time,
                base_diagnostic=base,
            )
            no_book, no_detail = self._side_snapshot(
                contract=contract,
                outcome_label=outcome_label,
                token_id=no_token_id,
                mapping_method=no_mapping_method,
                side="no",
                snapshot_time=snapshot_time,
                base_diagnostic=base,
            )
            if yes_book is not None:
                yes_books[outcome_label] = yes_book
            if no_book is not None:
                no_books[outcome_label] = no_book
            yes_diagnostics[outcome_label] = yes_detail
            no_diagnostics[outcome_label] = no_detail
            raw_payload[outcome_label] = {
                "yes": yes_detail.get("payload"),
                "no": no_detail.get("payload"),
            }
        condition_id = next(
            (contract.condition_id for contract in market.contracts if contract.condition_id),
            None,
        )
        return OrderBookSnapshot(
            market_group_id=market.market_group_id,
            condition_id=condition_id,
            timestamp=snapshot_time,
            books=yes_books,
            diagnostics=yes_diagnostics,
            yes_books=yes_books,
            no_books=no_books,
            yes_diagnostics=yes_diagnostics,
            no_diagnostics=no_diagnostics,
            raw_payload=raw_payload,
        )

    def submit_limit_order(self, order_payload: dict[str, Any]) -> dict[str, Any]:
        """Placeholder for live execution integration via signed Polymarket SDK orders."""

        raise RuntimeError(
            "Live order submission is intentionally isolated. Integrate signed EIP-712 "
            "orders via the official Polymarket SDK before enabling live mode."
        )

    def _resolve_token_id(
        self,
        contract: BucketContract,
        *,
        side: str,
    ) -> tuple[str | None, str]:
        direct_keys = [side, side.upper()]
        for key in direct_keys:
            token_id = contract.token_ids.get(key)
            if token_id is not None:
                return token_id, f"contract_token_{key}"
        payload_mapping = self._payload_token_mapping(contract)
        payload_key = side if side in payload_mapping else side.upper()
        token_id = payload_mapping.get(payload_key)
        if token_id is not None:
            return token_id, "payload_outcome_mapping"
        if side.lower() == "yes" and contract.token_ids:
            return next(iter(contract.token_ids.values())), "fallback_first_token"
        return None, "missing_token_id"

    def _payload_token_mapping(self, contract: BucketContract) -> dict[str, str]:
        raw_payload = contract.raw_payload
        outcomes = [str(item) for item in _coerce_list(raw_payload.get("outcomes"))]
        token_ids = [str(item) for item in _coerce_list(raw_payload.get("clobTokenIds"))]
        return {
            outcomes[index]: token_id
            for index, token_id in enumerate(token_ids[: len(outcomes)])
        }

    def _base_diagnostic(
        self,
        *,
        contract: BucketContract,
        outcome_label: str,
        snapshot_time: datetime,
    ) -> dict[str, Any]:
        raw_payload = contract.raw_payload
        displayed_best_bid = _coerce_float(raw_payload.get("bestBid"))
        displayed_best_ask = _coerce_float(raw_payload.get("bestAsk"))
        displayed_spread = _coerce_float(raw_payload.get("spread"))
        if (
            displayed_spread is None
            and displayed_best_bid is not None
            and displayed_best_ask is not None
        ):
            displayed_spread = displayed_best_ask - displayed_best_bid
        return {
            "market_id": contract.market_id,
            "outcome_label": outcome_label,
            "contract_closed": contract.closed,
            "contract_accepting_orders": contract.accepting_orders,
            "contract_enable_order_book": contract.enable_order_book,
            "snapshot_time": snapshot_time.isoformat(),
            "displayed_best_bid": displayed_best_bid,
            "displayed_best_ask": displayed_best_ask,
            "displayed_last_trade_price": _coerce_float(raw_payload.get("lastTradePrice")),
            "displayed_spread": displayed_spread,
            "displayed_liquidity": _coerce_float(
                raw_payload.get("liquidityNum") or raw_payload.get("liquidity")
            ),
            "displayed_volume_1d_clob": _coerce_float(
                raw_payload.get("volume24hrClob") or raw_payload.get("volume1wkClob")
            ),
        }

    def _side_snapshot(
        self,
        *,
        contract: BucketContract,
        outcome_label: str,
        token_id: str | None,
        mapping_method: str,
        side: str,
        snapshot_time: datetime,
        base_diagnostic: dict[str, Any],
    ) -> tuple[object | None, dict[str, Any]]:
        diagnostic = {
            **base_diagnostic,
            "token_id": token_id,
            "mapping_method": mapping_method,
            "side": side,
        }
        if token_id is None:
            diagnostic["fetch_status"] = "missing_token_id"
            diagnostic["payload"] = None
            return None, diagnostic
        result = self.get_order_book_result(token_id)
        payload = result.get("payload")
        diagnostic["fetch_status"] = str(result.get("fetch_status", "unknown"))
        diagnostic["http_status"] = result.get("http_status")
        diagnostic["fetch_error"] = result.get("error")
        diagnostic["payload"] = payload
        if payload is None:
            return None, diagnostic
        book = build_outcome_orderbook(
            market_id=contract.market_id,
            token_id=token_id,
            outcome_label=f"{outcome_label} [{side.upper()}]",
            payload=payload,
        )
        return (
            book,
            {
                **diagnostic,
                **self._book_diagnostic(book=book, snapshot_time=snapshot_time),
            },
        )

    def _book_diagnostic(
        self,
        *,
        book,
        snapshot_time: datetime,
    ) -> dict[str, Any]:
        best_bid = book.best_bid
        best_ask = book.best_ask
        book_state = "two_sided"
        if best_bid is None and best_ask is None:
            book_state = "empty_book"
        elif best_ask is None:
            book_state = "missing_best_ask"
        elif best_bid is None:
            book_state = "missing_best_bid"
        snapshot_age_seconds = None
        if book.timestamp is not None:
            book_timestamp = (
                book.timestamp.replace(tzinfo=UTC)
                if book.timestamp.tzinfo is None
                else book.timestamp
            )
            snapshot_age_seconds = max(
                0.0,
                (snapshot_time - book_timestamp).total_seconds(),
            )
        return {
            "book_state": book_state,
            "best_bid": best_bid,
            "best_ask": best_ask,
            "bid_depth": book.bid_depth,
            "ask_depth": book.ask_depth,
            "book_timestamp": None if book.timestamp is None else book.timestamp.isoformat(),
            "snapshot_age_seconds": snapshot_age_seconds,
        }
