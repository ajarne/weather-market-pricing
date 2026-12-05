"""Gamma/Data API client for public Polymarket market discovery."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any

import httpx
from dateutil import parser as date_parser
from pydantic import BaseModel, ConfigDict, Field

from weather_polymarket_bot.config import AppSettings
from weather_polymarket_bot.domain.models import BucketContract, WeatherMarket
from weather_polymarket_bot.integrations.polymarket.market_parser import bucket_label_from_slug
from weather_polymarket_bot.utils.retry import retry


def _coerce_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            loaded = json.loads(value)
            return loaded if isinstance(loaded, list) else [loaded]
        except json.JSONDecodeError:
            return [part.strip() for part in value.split(",") if part.strip()]
    return [value]


class GammaMarketPayload(BaseModel):
    """Subset of Gamma market payload fields used by the bot."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    id: str | int | None = None
    event_id: str | int | None = Field(default=None, alias="eventId")
    slug: str | None = None
    title: str | None = None
    question: str | None = None
    description: str | None = None
    rules: str | None = None
    resolution_source: str | None = Field(default=None, alias="resolutionSource")
    active: bool = True
    closed: bool = False
    accepting_orders: bool = Field(default=True, alias="acceptingOrders")
    enable_order_book: bool | None = Field(default=None, alias="enableOrderBook")
    condition_id: str | None = Field(default=None, alias="conditionId")
    outcomes: list[str] | str | None = None
    clob_token_ids: list[str] | str | None = Field(default=None, alias="clobTokenIds")
    group_item_title: str | None = Field(default=None, alias="groupItemTitle")
    end_date_iso: str | None = Field(default=None, alias="endDate")
    resolution_date_iso: str | None = Field(default=None, alias="resolutionDate")

    def normalized_market_id(self) -> str:
        return str(self.id)

    def normalized_event_id(self) -> str | None:
        return None if self.event_id is None else str(self.event_id)

    def normalized_question(self) -> str:
        return self.question or self.title or ""

    def normalized_rules_text(self) -> str:
        parts = [self.description or "", self.rules or "", self.resolution_source or ""]
        return "\n".join(part.strip() for part in parts if part and part.strip())

    def normalized_outcomes(self) -> list[str]:
        return [str(item) for item in _coerce_list(self.outcomes)]

    def normalized_token_ids(self) -> dict[str, str]:
        ids = [str(item) for item in _coerce_list(self.clob_token_ids)]
        outcomes = self.normalized_outcomes()
        mapping = {outcomes[idx]: token for idx, token in enumerate(ids[: len(outcomes)])}
        if not mapping and ids:
            mapping["YES"] = ids[0]
            if len(ids) > 1:
                mapping["NO"] = ids[1]
        return mapping

    def bucket_label(self) -> str | None:
        candidates = [
            self.group_item_title,
            self.title if self.title and self.title != self.question else None,
            bucket_label_from_slug(self.slug or ""),
        ]
        for candidate in candidates:
            if candidate:
                return candidate
        return None


class GammaTagPayload(BaseModel):
    """Subset of Gamma tag payload fields used for filtering."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    id: str | int | None = None
    label: str | None = None
    slug: str | None = None


class GammaEventPayload(BaseModel):
    """Subset of Gamma event payload fields used by grouped weather discovery."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    id: str | int | None = None
    slug: str | None = None
    title: str | None = None
    description: str | None = None
    resolution_source: str | None = Field(default=None, alias="resolutionSource")
    active: bool = True
    closed: bool = False
    event_date_iso: str | None = Field(default=None, alias="eventDate")
    end_date_iso: str | None = Field(default=None, alias="endDate")
    series_slug: str | None = Field(default=None, alias="seriesSlug")
    markets: list[GammaMarketPayload] = Field(default_factory=list)
    tags: list[GammaTagPayload] = Field(default_factory=list)

    def normalized_event_id(self) -> str | None:
        return None if self.id is None else str(self.id)

    def normalized_question(self) -> str:
        return self.title or self.slug or ""

    def normalized_rules_text(self) -> str:
        parts = [self.description or "", self.resolution_source or ""]
        return "\n".join(part.strip() for part in parts if part and part.strip())


class GammaClient:
    """Public client for Gamma/Data discovery endpoints."""

    TEMPERATURE_TAG_SLUG = "temperature"
    TARGET_QUESTION_REGEX = re.compile(
        r"(?i)(?:highest|max(?:imum)?)\s+temperature\s+in\s+.+?\s+on\s+.+\??$"
    )
    EXCLUDED_QUESTION_REGEX = re.compile(r"(?i)\baverage global temperature\b|\bon record\b")

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.client = httpx.Client(
            base_url=settings.gamma_base_url,
            timeout=settings.request_timeout_seconds,
        )

    @retry(exceptions=(httpx.HTTPError,), attempts=4)
    def _get(self, path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        response = self.client.get(path, params=params)
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, list) else []

    def list_events(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        active: bool | None = True,
        closed: bool | None = False,
        tag_slug: str | None = None,
        slug: str | None = None,
        event_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch a page of events from the Gamma API."""

        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if active is not None:
            params["active"] = str(active).lower()
        if closed is not None:
            params["closed"] = str(closed).lower()
        if tag_slug:
            params["tag_slug"] = tag_slug
        if slug:
            params["slug"] = slug
        if event_date:
            params["event_date"] = event_date
        return self._get("/events", params)

    def iter_events(
        self,
        *,
        page_size: int = 100,
        max_pages: int = 20,
        active: bool | None = True,
        closed: bool | None = False,
        tag_slug: str | None = None,
        event_date: str | None = None,
    ) -> list[GammaEventPayload]:
        """Iterate paginated event payloads."""

        items: list[GammaEventPayload] = []
        offset = 0
        for _ in range(max_pages):
            page = self.list_events(
                limit=page_size,
                offset=offset,
                active=active,
                closed=closed,
                tag_slug=tag_slug,
                event_date=event_date,
            )
            if not page:
                break
            parsed_page = [GammaEventPayload.model_validate(item) for item in page]
            items.extend(parsed_page)
            offset += len(parsed_page)
            if len(parsed_page) < page_size:
                break
        return items

    def list_markets(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        active: bool | None = True,
        closed: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch a page of markets from the Gamma API."""

        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if active is not None:
            params["active"] = str(active).lower()
        if closed is not None:
            params["closed"] = str(closed).lower()
        return self._get("/markets", params)

    def iter_markets(
        self,
        *,
        page_size: int = 100,
        max_pages: int = 20,
        active: bool | None = True,
    ) -> list[GammaMarketPayload]:
        """Iterate paginated market payloads."""

        items: list[GammaMarketPayload] = []
        offset = 0
        for _ in range(max_pages):
            page = self.list_markets(limit=page_size, offset=offset, active=active)
            if not page:
                break
            parsed_page = [GammaMarketPayload.model_validate(item) for item in page]
            items.extend(parsed_page)
            offset += len(parsed_page)
            if len(parsed_page) < page_size:
                break
        return items

    def discover_weather_markets(
        self,
        *,
        page_size: int = 100,
        max_pages: int = 20,
        custom_patterns: list[str] | None = None,
        event_date: str | None = None,
    ) -> list[WeatherMarket]:
        """Fetch, filter, and group weather temperature markets."""

        regexes = [re.compile(pattern, re.IGNORECASE) for pattern in custom_patterns or []]
        events = self.iter_events(
            page_size=page_size,
            max_pages=max_pages,
            active=True,
            closed=False,
            tag_slug=self.TEMPERATURE_TAG_SLUG,
            event_date=event_date,
        )
        if not events:
            events = self.iter_events(
                page_size=page_size,
                max_pages=max_pages,
                active=True,
                closed=False,
                event_date=event_date,
            )

        discovered: dict[str, WeatherMarket] = {}
        for event in events:
            if event_date and event.event_date_iso != event_date:
                continue
            if not self._is_target_weather_event(event, regexes):
                continue
            market = self._to_weather_market(event)
            if market is not None:
                discovered[market.market_group_id] = market
        return list(discovered.values())

    def _to_weather_market(self, payload: GammaEventPayload) -> WeatherMarket | None:
        contracts = [
            self._to_contract(contract_payload)
            for contract_payload in payload.markets
            if contract_payload.bucket_label() is not None
        ]
        if not contracts:
            return None

        group_id = (
            payload.normalized_event_id() or payload.slug or payload.normalized_question().lower()
        )
        return WeatherMarket(
            market_group_id=group_id,
            event_id=payload.normalized_event_id(),
            slug=payload.slug,
            question=payload.normalized_question(),
            description=payload.description,
            rules_text=payload.normalized_rules_text(),
            active=payload.active,
            closed=payload.closed,
            contracts=contracts,
            raw_payloads=[payload.model_dump(mode="json", by_alias=True)],
        )

    def _to_contract(self, payload: GammaMarketPayload) -> BucketContract:
        title = payload.title or payload.question or payload.slug or payload.normalized_market_id()
        return BucketContract(
            market_id=payload.normalized_market_id(),
            slug=payload.slug or payload.normalized_market_id(),
            title=title,
            question=payload.normalized_question(),
            description=payload.description,
            rules_text=payload.normalized_rules_text(),
            active=payload.active,
            closed=payload.closed,
            accepting_orders=payload.accepting_orders,
            enable_order_book=payload.enable_order_book,
            condition_id=payload.condition_id,
            token_ids=payload.normalized_token_ids(),
            outcome_names=payload.normalized_outcomes(),
            bucket_label=payload.bucket_label(),
            end_time=self._parse_datetime(payload.end_date_iso),
            resolution_time=self._parse_datetime(payload.resolution_date_iso),
            raw_payload=payload.model_dump(mode="json", by_alias=True),
        )

    def _is_target_weather_contract(
        self,
        payload: GammaMarketPayload,
        custom_patterns: list[re.Pattern[str]],
    ) -> bool:
        question = payload.normalized_question().strip()
        if not question:
            return False
        if self.EXCLUDED_QUESTION_REGEX.search(question):
            return False
        if not self._matches_target_question(question, custom_patterns):
            return False
        return payload.bucket_label() is not None

    def _is_target_weather_event(
        self,
        payload: GammaEventPayload,
        custom_patterns: list[re.Pattern[str]],
    ) -> bool:
        question = payload.normalized_question().strip()
        if not question:
            return False
        if self.EXCLUDED_QUESTION_REGEX.search(question):
            return False
        if not self._matches_target_question(question, custom_patterns):
            return False
        return any(market.bucket_label() is not None for market in payload.markets)

    def _matches_target_question(
        self,
        question: str,
        custom_patterns: list[re.Pattern[str]],
    ) -> bool:
        if self.TARGET_QUESTION_REGEX.search(question):
            return True
        return any(pattern.search(question) for pattern in custom_patterns)

    @staticmethod
    def _parse_datetime(value: str | None) -> datetime | None:
        if value in (None, "", "None"):
            return None
        parsed = date_parser.parse(str(value))
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
