"""Repository layer converting ORM rows into typed domain models."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from typing import Any

import pandas as pd
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from weather_polymarket_bot.data.db import (
    FeatureSnapshotTable,
    ForecastRunTable,
    MarketTable,
    ObservationTable,
    SignalTable,
    StationTable,
    TradeAuditTable,
    TrainingExampleTable,
)
from weather_polymarket_bot.domain.models import (
    FeatureSnapshot,
    ForecastRun,
    HistoricalDataCoverage,
    HistoricalObservation,
    MarketSignal,
    Station,
    TradeAudit,
    TrainingDatasetRow,
    WeatherMarket,
)
from weather_polymarket_bot.utils.temperature import observation_temperature_c


def _lead_time_bucket(lead_time_hours: float) -> str:
    """Bucket lead times into calibration-friendly bands."""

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


class MarketRepository:
    """Persistence helpers for grouped weather markets."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert_market(self, market: WeatherMarket) -> WeatherMarket:
        row = self.session.get(MarketTable, market.market_group_id)
        payload = market.model_dump(mode="json")
        if row is None:
            row = MarketTable(
                market_group_id=market.market_group_id,
                event_id=market.event_id,
                slug=market.slug,
                question=market.question,
                description=market.description,
                rules_text=market.rules_text,
                status=market.status.value,
                active=market.active,
                closed=market.closed,
                city=market.city,
                target_date=market.target_date,
                parsed_rules=payload.get("parsed_rules"),
                contracts=payload["contracts"],
                raw_payloads=payload["raw_payloads"],
            )
            self.session.add(row)
        else:
            row.event_id = market.event_id
            row.slug = market.slug
            row.question = market.question
            row.description = market.description
            row.rules_text = market.rules_text
            row.status = market.status.value
            row.active = market.active
            row.closed = market.closed
            row.city = market.city
            row.target_date = market.target_date
            row.parsed_rules = payload.get("parsed_rules")
            row.contracts = payload["contracts"]
            row.raw_payloads = payload["raw_payloads"]
        self.session.flush()
        return self.get_market(market.market_group_id) or market

    def get_market(self, market_group_id: str) -> WeatherMarket | None:
        row = self.session.get(MarketTable, market_group_id)
        if row is None:
            return None
        return WeatherMarket.model_validate(
            {
                "market_group_id": row.market_group_id,
                "event_id": row.event_id,
                "slug": row.slug,
                "question": row.question,
                "description": row.description,
                "rules_text": row.rules_text,
                "status": row.status,
                "active": row.active,
                "closed": row.closed,
                "parsed_rules": row.parsed_rules,
                "contracts": row.contracts,
                "raw_payloads": row.raw_payloads,
            }
        )

    def list_markets(
        self,
        active_only: bool = False,
        target_date: date | None = None,
    ) -> list[WeatherMarket]:
        stmt = select(MarketTable).order_by(MarketTable.question)
        if active_only:
            stmt = stmt.where(MarketTable.active.is_(True), MarketTable.closed.is_(False))
        if target_date is not None:
            stmt = stmt.where(MarketTable.target_date == target_date)
        rows = self.session.execute(stmt).scalars().all()
        results: list[WeatherMarket] = []
        for row in rows:
            market = self.get_market(row.market_group_id)
            if market is not None:
                results.append(market)
        return results

    def list_markets_with_rules(
        self,
        *,
        active_only: bool = False,
        target_date: date | None = None,
    ) -> list[WeatherMarket]:
        stmt = (
            select(MarketTable)
            .where(MarketTable.parsed_rules.is_not(None))
            .order_by(MarketTable.target_date, MarketTable.question)
        )
        if active_only:
            stmt = stmt.where(MarketTable.active.is_(True), MarketTable.closed.is_(False))
        if target_date is not None:
            stmt = stmt.where(MarketTable.target_date == target_date)
        rows = self.session.execute(stmt).scalars().all()
        results: list[WeatherMarket] = []
        for row in rows:
            market = self.get_market(row.market_group_id)
            if market is not None:
                results.append(market)
        return results

    def mark_all_markets_inactive_except(self, market_group_ids: set[str]) -> None:
        """Deactivate rows outside the current discovery scope."""

        rows = self.session.execute(select(MarketTable)).scalars().all()
        for row in rows:
            if row.market_group_id not in market_group_ids:
                row.active = False


class StationRepository:
    """Station persistence helpers."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert_station(self, station: Station) -> Station:
        row = self.session.get(StationTable, station.station_code)
        payload = station.model_dump(mode="json")
        if row is None:
            row = StationTable(**payload)
            self.session.add(row)
        else:
            for key, value in payload.items():
                setattr(row, key, value)
        self.session.flush()
        return self.get_station(station.station_code) or station

    def get_station(self, station_code: str) -> Station | None:
        row = self.session.get(StationTable, station_code)
        if row is None:
            return None
        return Station.model_validate(
            {
                "station_code": row.station_code,
                "name": row.name,
                "lat": row.lat,
                "lon": row.lon,
                "timezone": row.timezone,
                "source_page": row.source_page,
                "unit": row.unit,
                "icao": row.icao,
                "iata": row.iata,
                "aliases": row.aliases,
            }
        )


class ForecastRepository:
    """Forecast and feature persistence helpers."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def save_forecast_run(self, run: ForecastRun) -> ForecastRun:
        payload = run.model_dump(mode="json")
        row = self.session.execute(
            select(ForecastRunTable).where(
                ForecastRunTable.market_group_id == run.market_group_id,
                ForecastRunTable.station_code == run.station_code,
                ForecastRunTable.init_time == run.init_time,
                ForecastRunTable.source_model == run.source_model,
            )
        ).scalars().first()
        if row is None:
            row = ForecastRunTable(
                market_group_id=run.market_group_id,
                station_code=run.station_code,
                init_time=run.init_time,
                source_model=run.source_model,
                source_version=run.source_version,
                grid_resolution_deg=run.grid_resolution_deg,
                lead_time_hours=run.lead_time_hours,
                valid_times=payload["valid_times"],
                forecast_points=payload["forecast_points"],
                metadata_json=payload["metadata"],
            )
            self.session.add(row)
        else:
            row.source_version = run.source_version
            row.grid_resolution_deg = run.grid_resolution_deg
            row.lead_time_hours = run.lead_time_hours
            row.valid_times = payload["valid_times"]
            row.forecast_points = payload["forecast_points"]
            row.metadata_json = payload["metadata"]
        self.session.flush()
        return run

    def list_forecasts(
        self,
        *,
        station_code: str | None = None,
        market_group_id: str | None = None,
    ) -> list[ForecastRun]:
        stmt = select(ForecastRunTable).order_by(
            ForecastRunTable.station_code,
            ForecastRunTable.init_time,
        )
        if station_code is not None:
            stmt = stmt.where(ForecastRunTable.station_code == station_code)
        if market_group_id is not None:
            stmt = stmt.where(ForecastRunTable.market_group_id == market_group_id)
        rows = self.session.execute(stmt).scalars().all()
        return [
            ForecastRun.model_validate(
                {
                    "market_group_id": row.market_group_id,
                    "station_code": row.station_code,
                    "init_time": row.init_time,
                    "valid_times": row.valid_times,
                    "source_model": row.source_model,
                    "source_version": row.source_version,
                    "grid_resolution_deg": row.grid_resolution_deg,
                    "lead_time_hours": row.lead_time_hours,
                    "forecast_points": row.forecast_points,
                    "metadata": row.metadata_json,
                }
            )
            for row in rows
        ]

    def save_feature_snapshot(self, snapshot: FeatureSnapshot) -> FeatureSnapshot:
        payload = snapshot.model_dump(mode="json")
        row = self.session.execute(
            select(FeatureSnapshotTable).where(
                FeatureSnapshotTable.market_group_id == snapshot.market_group_id,
                FeatureSnapshotTable.station_code == snapshot.station_code,
                FeatureSnapshotTable.target_date == snapshot.target_date,
                FeatureSnapshotTable.init_time == snapshot.init_time,
            )
        ).scalars().first()
        if row is None:
            row = FeatureSnapshotTable(
                market_group_id=snapshot.market_group_id,
                station_code=snapshot.station_code,
                target_date=snapshot.target_date,
                init_time=snapshot.init_time,
                features=payload["features"],
                observed_max_temperature_c=snapshot.observed_max_temperature_c,
                metadata_json=payload["metadata"],
            )
            self.session.add(row)
        else:
            row.features = payload["features"]
            row.observed_max_temperature_c = snapshot.observed_max_temperature_c
            row.metadata_json = payload["metadata"]
        self.session.flush()
        return snapshot

    def list_feature_snapshots(
        self,
        *,
        station_code: str | None = None,
        market_group_id: str | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> list[FeatureSnapshot]:
        stmt = select(FeatureSnapshotTable).order_by(
            FeatureSnapshotTable.station_code,
            FeatureSnapshotTable.target_date,
            FeatureSnapshotTable.init_time,
        )
        if station_code is not None:
            stmt = stmt.where(FeatureSnapshotTable.station_code == station_code)
        if market_group_id is not None:
            stmt = stmt.where(FeatureSnapshotTable.market_group_id == market_group_id)
        if start_date is not None:
            stmt = stmt.where(FeatureSnapshotTable.target_date >= start_date)
        if end_date is not None:
            stmt = stmt.where(FeatureSnapshotTable.target_date <= end_date)
        rows = self.session.execute(stmt).scalars().all()
        return [
            FeatureSnapshot.model_validate(
                {
                    "market_group_id": row.market_group_id,
                    "station_code": row.station_code,
                    "target_date": row.target_date,
                    "init_time": row.init_time,
                    "features": row.features,
                    "observed_max_temperature_c": row.observed_max_temperature_c,
                    "metadata": row.metadata_json,
                }
            )
            for row in rows
        ]

    def get_feature_snapshot(
        self,
        *,
        market_group_id: str,
        station_code: str,
        target_date: date,
        init_time,
    ) -> FeatureSnapshot | None:
        row = self.session.execute(
            select(FeatureSnapshotTable).where(
                FeatureSnapshotTable.market_group_id == market_group_id,
                FeatureSnapshotTable.station_code == station_code,
                FeatureSnapshotTable.target_date == target_date,
                FeatureSnapshotTable.init_time == init_time,
            )
        ).scalars().first()
        if row is None:
            return None
        return FeatureSnapshot.model_validate(
            {
                "market_group_id": row.market_group_id,
                "station_code": row.station_code,
                "target_date": row.target_date,
                "init_time": row.init_time,
                "features": row.features,
                "observed_max_temperature_c": row.observed_max_temperature_c,
                "metadata": row.metadata_json,
            }
        )

    def latest_forecast(self, market_group_id: str) -> ForecastRun | None:
        stmt = (
            select(ForecastRunTable)
            .where(ForecastRunTable.market_group_id == market_group_id)
            .order_by(
                desc(ForecastRunTable.init_time),
                desc(ForecastRunTable.created_at),
                desc(ForecastRunTable.id),
            )
            .limit(1)
        )
        row = self.session.execute(stmt).scalars().first()
        if row is None:
            return None
        return ForecastRun.model_validate(
            {
                "market_group_id": row.market_group_id,
                "station_code": row.station_code,
                "init_time": row.init_time,
                "valid_times": row.valid_times,
                "source_model": row.source_model,
                "source_version": row.source_version,
                "grid_resolution_deg": row.grid_resolution_deg,
                "lead_time_hours": row.lead_time_hours,
                "forecast_points": row.forecast_points,
                "metadata": row.metadata_json,
            }
        )

    def latest_feature_snapshot(self, market_group_id: str) -> FeatureSnapshot | None:
        stmt = (
            select(FeatureSnapshotTable)
            .where(FeatureSnapshotTable.market_group_id == market_group_id)
            .order_by(
                desc(FeatureSnapshotTable.init_time),
                desc(FeatureSnapshotTable.created_at),
                desc(FeatureSnapshotTable.id),
            )
            .limit(1)
        )
        row = self.session.execute(stmt).scalars().first()
        if row is None:
            return None
        return FeatureSnapshot.model_validate(
            {
                "market_group_id": row.market_group_id,
                "station_code": row.station_code,
                "target_date": row.target_date,
                "init_time": row.init_time,
                "features": row.features,
                "observed_max_temperature_c": row.observed_max_temperature_c,
                "metadata": row.metadata_json,
            }
        )

    def feature_frame(self, station_code: str | None = None) -> pd.DataFrame:
        rows = self.list_feature_snapshots(station_code=station_code)
        records: list[dict[str, object]] = []
        for snapshot in rows:
            metadata = snapshot.metadata
            records.append(
                {
                    "market_group_id": snapshot.market_group_id,
                    "station_code": snapshot.station_code,
                    "target_date": snapshot.target_date,
                    "init_time": snapshot.init_time,
                    "city": metadata.get("city"),
                    "station_timezone": metadata.get("station_timezone"),
                    "forecast_source": metadata.get("source_model"),
                    "forecast_source_version": metadata.get("source_version"),
                    "lead_time_hours": snapshot.features.get("lead_time_hours"),
                    "observed_max_temperature_c": snapshot.observed_max_temperature_c,
                    **snapshot.features,
                }
            )
        return pd.DataFrame.from_records(records)


class ObservationRepository:
    """Observation persistence helpers."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert_observations(
        self,
        observations: Iterable[HistoricalObservation],
    ) -> list[HistoricalObservation]:
        persisted: list[HistoricalObservation] = []
        for observation in observations:
            existing = self.session.execute(
                select(ObservationTable).where(
                    ObservationTable.station_code == observation.station_code,
                    ObservationTable.observed_date == observation.observed_date,
                )
            ).scalars().first()
            payload = observation.model_dump(mode="json")
            if existing is None:
                existing = ObservationTable(
                    station_code=observation.station_code,
                    observed_date=observation.observed_date,
                    max_temperature=observation.max_temperature,
                    unit=observation.unit.value,
                    source_name=observation.source_name,
                    source_url=observation.source_url,
                    retrieval_time=observation.retrieval_time,
                    parsing_status=observation.parsing_status,
                    confidence=observation.confidence,
                    raw_payload=payload["raw_payload"],
                )
                self.session.add(existing)
            else:
                existing.max_temperature = observation.max_temperature
                existing.unit = observation.unit.value
                existing.source_name = observation.source_name
                existing.source_url = observation.source_url
                existing.retrieval_time = observation.retrieval_time
                existing.parsing_status = observation.parsing_status
                existing.confidence = observation.confidence
                existing.raw_payload = payload["raw_payload"]
            persisted.append(observation)
        self.session.flush()
        return persisted

    def list_observations(self, station_code: str | None = None) -> list[HistoricalObservation]:
        stmt = select(ObservationTable).order_by(ObservationTable.observed_date)
        if station_code:
            stmt = stmt.where(ObservationTable.station_code == station_code)
        rows = self.session.execute(stmt).scalars().all()
        return [
            HistoricalObservation.model_validate(
                {
                    "station_code": row.station_code,
                    "observed_date": row.observed_date,
                    "max_temperature": row.max_temperature,
                    "unit": row.unit,
                    "source_name": row.source_name,
                    "source_url": row.source_url,
                    "retrieval_time": row.retrieval_time,
                    "parsing_status": row.parsing_status,
                    "confidence": row.confidence,
                    "raw_payload": row.raw_payload,
                }
            )
            for row in rows
        ]

    def get_observation(
        self,
        station_code: str,
        observed_date: date,
    ) -> HistoricalObservation | None:
        row = self.session.execute(
            select(ObservationTable).where(
                ObservationTable.station_code == station_code,
                ObservationTable.observed_date == observed_date,
            )
        ).scalars().first()
        if row is None:
            return None
        return HistoricalObservation.model_validate(
            {
                "station_code": row.station_code,
                "observed_date": row.observed_date,
                "max_temperature": row.max_temperature,
                "unit": row.unit,
                "source_name": row.source_name,
                "source_url": row.source_url,
                "retrieval_time": row.retrieval_time,
                "parsing_status": row.parsing_status,
                "confidence": row.confidence,
                "raw_payload": row.raw_payload,
            }
        )

    def observation_frame(self, station_code: str | None = None) -> pd.DataFrame:
        observations = self.list_observations(station_code)
        return pd.DataFrame.from_records(
            [
                {
                    "station_code": observation.station_code,
                    "target_date": observation.observed_date,
                    "realized_max_temperature_c": observation_temperature_c(observation),
                    "realized_source_name": observation.source_name,
                    "realized_source_url": observation.source_url,
                    "realized_retrieval_time": observation.retrieval_time,
                    "realized_parsing_status": observation.parsing_status,
                    "realized_confidence": observation.confidence,
                    "observation_unit": observation.unit.value,
                }
                for observation in observations
            ]
        )


class TrainingRepository:
    """Persistence helpers for joined training examples."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert_training_rows(self, rows: Iterable[TrainingDatasetRow]) -> list[TrainingDatasetRow]:
        persisted: list[TrainingDatasetRow] = []
        for row_model in rows:
            payload = row_model.model_dump(mode="json")
            existing = self.session.execute(
                select(TrainingExampleTable).where(
                    TrainingExampleTable.market_group_id == row_model.market_group_id,
                    TrainingExampleTable.station_code == row_model.station_code,
                    TrainingExampleTable.target_date == row_model.target_date,
                    TrainingExampleTable.forecast_init_time == row_model.forecast_init_time,
                    TrainingExampleTable.forecast_source == row_model.forecast_source,
                )
            ).scalars().first()
            if existing is None:
                existing = TrainingExampleTable(
                    market_group_id=row_model.market_group_id,
                    station_code=row_model.station_code,
                    city=row_model.city,
                    target_date=row_model.target_date,
                    station_timezone=row_model.station_timezone,
                    forecast_init_time=row_model.forecast_init_time,
                    lead_time_hours=row_model.lead_time_hours,
                    lead_time_bucket=row_model.lead_time_bucket,
                    forecast_source=row_model.forecast_source,
                    forecast_source_version=row_model.forecast_source_version,
                    forecast_features=payload["forecast_features"],
                    realized_max_temperature_c=row_model.realized_max_temperature_c,
                    realized_source_name=row_model.realized_source_name,
                    realized_source_url=row_model.realized_source_url,
                    realized_retrieval_time=row_model.realized_retrieval_time,
                    realized_parsing_status=row_model.realized_parsing_status,
                    realized_confidence=row_model.realized_confidence,
                    bucket_metadata=payload["bucket_metadata"],
                    metadata_json=payload["metadata"],
                )
                self.session.add(existing)
            else:
                existing.city = row_model.city
                existing.station_timezone = row_model.station_timezone
                existing.lead_time_hours = row_model.lead_time_hours
                existing.lead_time_bucket = row_model.lead_time_bucket
                existing.forecast_source_version = row_model.forecast_source_version
                existing.forecast_features = payload["forecast_features"]
                existing.realized_max_temperature_c = row_model.realized_max_temperature_c
                existing.realized_source_name = row_model.realized_source_name
                existing.realized_source_url = row_model.realized_source_url
                existing.realized_retrieval_time = row_model.realized_retrieval_time
                existing.realized_parsing_status = row_model.realized_parsing_status
                existing.realized_confidence = row_model.realized_confidence
                existing.bucket_metadata = payload["bucket_metadata"]
                existing.metadata_json = payload["metadata"]
            persisted.append(row_model)
        self.session.flush()
        return persisted

    def list_training_rows(
        self,
        *,
        station_code: str | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        realized_only: bool = True,
    ) -> list[TrainingDatasetRow]:
        stmt = select(TrainingExampleTable).order_by(
            TrainingExampleTable.station_code,
            TrainingExampleTable.target_date,
            TrainingExampleTable.forecast_init_time,
        )
        if station_code is not None:
            stmt = stmt.where(TrainingExampleTable.station_code == station_code)
        if start_date is not None:
            stmt = stmt.where(TrainingExampleTable.target_date >= start_date)
        if end_date is not None:
            stmt = stmt.where(TrainingExampleTable.target_date <= end_date)
        if realized_only:
            stmt = stmt.where(TrainingExampleTable.realized_max_temperature_c.is_not(None))
        rows = self.session.execute(stmt).scalars().all()
        return [
            TrainingDatasetRow.model_validate(
                {
                    "market_group_id": row.market_group_id,
                    "station_code": row.station_code,
                    "city": row.city,
                    "target_date": row.target_date,
                    "station_timezone": row.station_timezone,
                    "forecast_init_time": row.forecast_init_time,
                    "lead_time_hours": row.lead_time_hours,
                    "lead_time_bucket": row.lead_time_bucket,
                    "forecast_source": row.forecast_source,
                    "forecast_source_version": row.forecast_source_version,
                    "forecast_features": row.forecast_features,
                    "realized_max_temperature_c": row.realized_max_temperature_c,
                    "realized_source_name": row.realized_source_name,
                    "realized_source_url": row.realized_source_url,
                    "realized_retrieval_time": row.realized_retrieval_time,
                    "realized_parsing_status": row.realized_parsing_status,
                    "realized_confidence": row.realized_confidence,
                    "bucket_metadata": row.bucket_metadata,
                    "metadata": row.metadata_json,
                }
            )
            for row in rows
        ]

    def training_frame(
        self,
        *,
        station_code: str | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        realized_only: bool = True,
    ) -> pd.DataFrame:
        rows = self.list_training_rows(
            station_code=station_code,
            start_date=start_date,
            end_date=end_date,
            realized_only=realized_only,
        )
        records: list[dict[str, Any]] = []
        for row in rows:
            records.append(
                {
                    "market_group_id": row.market_group_id,
                    "station_code": row.station_code,
                    "city": row.city,
                    "target_date": row.target_date,
                    "station_timezone": row.station_timezone,
                    "forecast_init_time": row.forecast_init_time,
                    "lead_time_hours": row.lead_time_hours,
                    "lead_time_bucket": row.lead_time_bucket,
                    "forecast_source": row.forecast_source,
                    "forecast_source_version": row.forecast_source_version,
                    "realized_max_temperature_c": row.realized_max_temperature_c,
                    "realized_source_name": row.realized_source_name,
                    "realized_source_url": row.realized_source_url,
                    "realized_retrieval_time": row.realized_retrieval_time,
                    "realized_parsing_status": row.realized_parsing_status,
                    "realized_confidence": row.realized_confidence,
                    "bucket_metadata": row.bucket_metadata,
                    "rounding_metadata": row.metadata.get("rounding_metadata"),
                    "settlement_source_url": row.metadata.get("settlement_source_url"),
                    **row.forecast_features,
                }
            )
        return pd.DataFrame.from_records(records)

    @staticmethod
    def build_coverage(
        rows: list[TrainingDatasetRow],
        *,
        total_feature_rows: int,
        sample_size: int = 5,
    ) -> HistoricalDataCoverage:
        coverage_by_station: dict[str, int] = {}
        missing_realized_by_station: dict[str, int] = {}
        rows_by_lead_time_bucket: dict[str, int] = {}
        joined_rows = 0

        for row in rows:
            rows_by_lead_time_bucket[row.lead_time_bucket] = (
                rows_by_lead_time_bucket.get(row.lead_time_bucket, 0) + 1
            )
            if row.realized_max_temperature_c is None:
                missing_realized_by_station[row.station_code] = (
                    missing_realized_by_station.get(row.station_code, 0) + 1
                )
                continue
            joined_rows += 1
            coverage_by_station[row.station_code] = coverage_by_station.get(row.station_code, 0) + 1

        return HistoricalDataCoverage(
            total_feature_rows=total_feature_rows,
            joined_rows=joined_rows,
            missing_realized_rows=total_feature_rows - joined_rows,
            coverage_by_station=dict(sorted(coverage_by_station.items())),
            missing_realized_by_station=dict(sorted(missing_realized_by_station.items())),
            rows_by_lead_time_bucket=dict(sorted(rows_by_lead_time_bucket.items())),
            sample_rows=rows[:sample_size],
        )


class SignalRepository:
    """Pricing signal persistence helpers."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def save_signal(self, signal: MarketSignal) -> MarketSignal:
        payload = signal.model_dump(mode="json")
        row = SignalTable(
            market_group_id=signal.market_group_id,
            question=signal.question,
            created_at=signal.created_at,
            mode=signal.mode.value,
            fair_probabilities=payload["fair_probabilities"],
            market_probabilities=payload["market_probabilities"],
            distribution=payload["distribution"],
            feature_snapshot=payload["feature_snapshot"],
            outcomes=payload["outcomes"],
            metadata_json=payload["metadata"],
        )
        self.session.add(row)
        self.session.flush()
        return signal

    def latest_signal(self, market_group_id: str) -> MarketSignal | None:
        stmt = (
            select(SignalTable)
            .where(SignalTable.market_group_id == market_group_id)
            .order_by(desc(SignalTable.created_at))
            .limit(1)
        )
        row = self.session.execute(stmt).scalars().first()
        if row is None:
            return None
        return MarketSignal.model_validate(
            {
                "market_group_id": row.market_group_id,
                "question": row.question,
                "created_at": row.created_at,
                "mode": row.mode,
                "distribution": row.distribution,
                "fair_probabilities": row.fair_probabilities,
                "market_probabilities": row.market_probabilities,
                "feature_snapshot": row.feature_snapshot,
                "outcomes": row.outcomes,
                "metadata": row.metadata_json,
            }
        )

    def list_signals(self, limit: int = 100) -> list[MarketSignal]:
        stmt = select(SignalTable).order_by(desc(SignalTable.created_at)).limit(limit)
        rows = self.session.execute(stmt).scalars().all()
        return [
            MarketSignal.model_validate(
                {
                    "market_group_id": row.market_group_id,
                    "question": row.question,
                    "created_at": row.created_at,
                    "mode": row.mode,
                    "distribution": row.distribution,
                    "fair_probabilities": row.fair_probabilities,
                    "market_probabilities": row.market_probabilities,
                    "feature_snapshot": row.feature_snapshot,
                    "outcomes": row.outcomes,
                    "metadata": row.metadata_json,
                }
            )
            for row in rows
        ]


class TradeRepository:
    """Trade audit persistence helpers."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def save_trade(self, trade: TradeAudit) -> TradeAudit:
        payload = trade.model_dump(mode="json")
        payload["created_at"] = trade.created_at
        payload["side"] = trade.side.value
        payload["mode"] = trade.mode.value
        row = TradeAuditTable(**payload)
        self.session.add(row)
        self.session.flush()
        return trade

    def list_trades(self, limit: int = 100) -> list[TradeAudit]:
        stmt = select(TradeAuditTable).order_by(desc(TradeAuditTable.created_at)).limit(limit)
        rows = self.session.execute(stmt).scalars().all()
        return [
            TradeAudit.model_validate(
                {
                    "market_group_id": row.market_group_id,
                    "market_id": row.market_id,
                    "token_id": row.token_id,
                    "outcome_label": row.outcome_label,
                    "side": row.side,
                    "mode": row.mode,
                    "price": row.price,
                    "size_usd": row.size_usd,
                    "status": row.status,
                    "rationale": row.rationale,
                    "created_at": row.created_at,
                    "payload": row.payload,
                }
            )
            for row in rows
        ]
