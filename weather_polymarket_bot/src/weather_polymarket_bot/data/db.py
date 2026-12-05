"""Database bootstrap and SQLAlchemy ORM models."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    inspect,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from weather_polymarket_bot.config import AppSettings, get_settings


class Base(DeclarativeBase):
    """SQLAlchemy declarative base."""


class MarketTable(Base):
    """Grouped weather market persistence model."""

    __tablename__ = "markets"

    market_group_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    event_id: Mapped[str | None] = mapped_column(String(255), index=True, nullable=True)
    slug: Mapped[str | None] = mapped_column(String(255), nullable=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    rules_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    closed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    city: Mapped[str | None] = mapped_column(String(255), nullable=True)
    target_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    parsed_rules: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    contracts: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    raw_payloads: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )


class StationTable(Base):
    """Station metadata table."""

    __tablename__ = "stations"

    station_code: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    timezone: Mapped[str] = mapped_column(String(64), nullable=False)
    source_page: Mapped[str | None] = mapped_column(Text, nullable=True)
    unit: Mapped[str] = mapped_column(String(4), nullable=False)
    icao: Mapped[str | None] = mapped_column(String(8), nullable=True)
    iata: Mapped[str | None] = mapped_column(String(8), nullable=True)
    aliases: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )


class ForecastRunTable(Base):
    """Persisted forecast snapshots."""

    __tablename__ = "forecast_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    market_group_id: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    station_code: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    init_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    source_model: Mapped[str] = mapped_column(String(128), nullable=False)
    source_version: Mapped[str] = mapped_column(String(64), nullable=False)
    grid_resolution_deg: Mapped[float] = mapped_column(Float, nullable=False)
    lead_time_hours: Mapped[float] = mapped_column(Float, nullable=False)
    valid_times: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    forecast_points: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)


class FeatureSnapshotTable(Base):
    """Persisted engineered features."""

    __tablename__ = "feature_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    market_group_id: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    station_code: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    target_date: Mapped[date] = mapped_column(Date, nullable=False)
    init_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    features: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    observed_max_temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)


class ObservationTable(Base):
    """Persisted station observations."""

    __tablename__ = "observations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    station_code: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    observed_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    max_temperature: Mapped[float] = mapped_column(Float, nullable=False)
    unit: Mapped[str] = mapped_column(String(4), nullable=False)
    source_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    retrieval_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    parsing_status: Mapped[str | None] = mapped_column(String(64), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw_payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)


class TrainingExampleTable(Base):
    """Persisted joined feature/observation rows for calibration."""

    __tablename__ = "training_examples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    market_group_id: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    station_code: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    city: Mapped[str | None] = mapped_column(String(255), nullable=True)
    target_date: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    station_timezone: Mapped[str] = mapped_column(String(64), nullable=False)
    forecast_init_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    lead_time_hours: Mapped[float] = mapped_column(Float, nullable=False)
    lead_time_bucket: Mapped[str] = mapped_column(String(32), nullable=False)
    forecast_source: Mapped[str] = mapped_column(String(128), nullable=False)
    forecast_source_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    forecast_features: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    realized_max_temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    realized_source_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    realized_source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    realized_retrieval_time: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    realized_parsing_status: Mapped[str | None] = mapped_column(String(64), nullable=True)
    realized_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    bucket_metadata: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )


class SignalTable(Base):
    """Pricing signal persistence."""

    __tablename__ = "signals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    market_group_id: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    fair_probabilities: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    market_probabilities: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    distribution: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    feature_snapshot: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    outcomes: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)


class TradeAuditTable(Base):
    """Trade audit log persistence."""

    __tablename__ = "trade_audit"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    market_group_id: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    market_id: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    token_id: Mapped[str] = mapped_column(String(255), nullable=False)
    outcome_label: Mapped[str] = mapped_column(String(255), nullable=False)
    side: Mapped[str] = mapped_column(String(16), nullable=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    price: Mapped[float] = mapped_column(Float, nullable=False)
    size_usd: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(64), nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)


def build_engine(settings: AppSettings | None = None):
    """Create the SQLAlchemy engine."""

    cfg = settings or get_settings()
    return create_engine(cfg.database_url, echo=cfg.debug, future=True)


def build_session_factory(settings: AppSettings | None = None) -> sessionmaker[Session]:
    """Create the SQLAlchemy session factory."""

    return sessionmaker(bind=build_engine(settings), autoflush=False, expire_on_commit=False)


def init_db(settings: AppSettings | None = None) -> None:
    """Create tables in the configured database."""

    engine = build_engine(settings)
    Base.metadata.create_all(engine)
    _ensure_optional_columns(engine)


def _ensure_optional_columns(engine) -> None:
    """Apply lightweight additive migrations for optional columns."""

    inspector = inspect(engine)
    migrations = {
        "observations": {
            "source_name": "VARCHAR(128)",
            "retrieval_time": "DATETIME",
            "parsing_status": "VARCHAR(64)",
            "confidence": "FLOAT",
        },
        "training_examples": {
            "realized_source_name": "VARCHAR(128)",
            "realized_retrieval_time": "DATETIME",
            "realized_parsing_status": "VARCHAR(64)",
            "realized_confidence": "FLOAT",
        },
    }
    with engine.begin() as connection:
        for table_name, columns in migrations.items():
            if not inspector.has_table(table_name):
                continue
            existing = {column["name"] for column in inspector.get_columns(table_name)}
            for column_name, column_type in columns.items():
                if column_name in existing:
                    continue
                connection.exec_driver_sql(
                    f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}"
                )


@contextmanager
def session_scope(settings: AppSettings | None = None) -> Iterator[Session]:
    """Yield a managed SQLAlchemy session."""

    factory = build_session_factory(settings)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
