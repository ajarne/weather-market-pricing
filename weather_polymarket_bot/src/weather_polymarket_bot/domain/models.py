"""Pydantic domain models used across integrations, services, and APIs."""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from weather_polymarket_bot.domain.enums import (
    DistributionFamily,
    ExecutionMode,
    MarketStatus,
    OrderSide,
    SignalAction,
    TemperatureUnit,
)
from weather_polymarket_bot.domain.types import (
    FeatureDict,
    JSONDict,
    NullableProbabilityDict,
    ProbabilityDict,
)


class RoundingSpec(BaseModel):
    """How exact-temperature buckets map onto continuous temperature values."""

    mode: str = "unknown"
    step: float = 1.0
    notes: str | None = None


class TemperatureBucket(BaseModel):
    """Canonical representation of a settlement bucket."""

    model_config = ConfigDict(frozen=True)

    outcome_name: str
    display_label: str
    lower_bound: float | None = None
    upper_bound: float | None = None
    lower_inclusive: bool = True
    upper_inclusive: bool = True
    unit: TemperatureUnit = TemperatureUnit.CELSIUS
    is_exact_value: bool = False

    def effective_bounds(
        self,
        rounding: RoundingSpec | None = None,
    ) -> tuple[float | None, float | None, bool, bool]:
        """Translate exact labels into continuous ranges when rounding is known."""

        if self.is_exact_value and self.lower_bound is not None:
            if rounding and rounding.step > 0 and rounding.mode in {
                "integer_bucket",
                "nearest_integer",
                "whole_degree",
            }:
                half_step = rounding.step / 2.0
                return (
                    self.lower_bound - half_step,
                    self.lower_bound + half_step,
                    True,
                    False,
                )
        return (
            self.lower_bound,
            self.upper_bound,
            self.lower_inclusive,
            self.upper_inclusive,
        )

    def contains(self, value: float, rounding: RoundingSpec | None = None) -> bool:
        """Check whether a realized value belongs to the bucket."""

        lower, upper, lower_inc, upper_inc = self.effective_bounds(rounding)
        lower_ok = True
        upper_ok = True
        if lower is not None:
            lower_ok = value >= lower if lower_inc else value > lower
        if upper is not None:
            upper_ok = value <= upper if upper_inc else value < upper
        return lower_ok and upper_ok

    def can_still_resolve(
        self,
        observed_max_so_far: float,
        rounding: RoundingSpec | None = None,
    ) -> bool:
        """Return whether a bucket is still feasible given an observed intraday max."""

        _, upper, _, upper_inc = self.effective_bounds(rounding)
        if upper is None:
            return True
        if upper_inc:
            return observed_max_so_far <= upper
        return observed_max_so_far < upper


class Station(BaseModel):
    """Canonical settlement station metadata."""

    station_code: str
    name: str
    lat: float | None = None
    lon: float | None = None
    timezone: str = "UTC"
    source_page: str | None = None
    unit: TemperatureUnit = TemperatureUnit.CELSIUS
    icao: str | None = None
    iata: str | None = None
    aliases: list[str] = Field(default_factory=list)


class BucketContract(BaseModel):
    """Single binary Polymarket contract for a temperature bucket."""

    market_id: str
    slug: str
    title: str
    question: str
    description: str | None = None
    rules_text: str | None = None
    active: bool = True
    closed: bool = False
    accepting_orders: bool = True
    enable_order_book: bool | None = None
    condition_id: str | None = None
    token_ids: dict[str, str] = Field(default_factory=dict)
    outcome_names: list[str] = Field(default_factory=list)
    bucket_label: str | None = None
    end_time: datetime | None = None
    resolution_time: datetime | None = None
    raw_payload: JSONDict = Field(default_factory=dict)


class MarketRules(BaseModel):
    """Parsed station-centric settlement metadata."""

    city: str | None = None
    target_date: date | None = None
    station_name: str | None = None
    station: Station | None = None
    settlement_source_url: str | None = None
    unit: TemperatureUnit = TemperatureUnit.CELSIUS
    buckets: list[TemperatureBucket] = Field(default_factory=list)
    rounding: RoundingSpec = Field(default_factory=RoundingSpec)
    raw_rules_text: str = ""
    llm_fallback_payload: JSONDict = Field(default_factory=dict)


class WeatherMarket(BaseModel):
    """Grouped weather market for one city/date settlement question."""

    market_group_id: str
    event_id: str | None = None
    slug: str | None = None
    question: str
    description: str | None = None
    rules_text: str | None = None
    status: MarketStatus = MarketStatus.DISCOVERED
    active: bool = True
    closed: bool = False
    contracts: list[BucketContract] = Field(default_factory=list)
    parsed_rules: MarketRules | None = None
    raw_payloads: list[JSONDict] = Field(default_factory=list)

    @property
    def target_date(self) -> date | None:
        return None if self.parsed_rules is None else self.parsed_rules.target_date

    @property
    def city(self) -> str | None:
        return None if self.parsed_rules is None else self.parsed_rules.city


class ForecastPoint(BaseModel):
    """Station-adjacent forecast point extracted from a gridded forecast."""

    lat: float
    lon: float
    valid_time: datetime
    temperature_c: float
    neighboring_temperatures_c: list[float] = Field(default_factory=list)


class ForecastRun(BaseModel):
    """Forecast data and metadata for a market/station/day."""

    market_group_id: str
    station_code: str
    init_time: datetime
    valid_times: list[datetime]
    source_model: str
    source_version: str
    grid_resolution_deg: float
    lead_time_hours: float
    forecast_points: list[ForecastPoint]
    metadata: JSONDict = Field(default_factory=dict)


class FeatureSnapshot(BaseModel):
    """Model-ready engineered features for a station/day."""

    market_group_id: str
    station_code: str
    target_date: date
    init_time: datetime
    features: FeatureDict
    observed_max_temperature_c: float | None = None
    metadata: JSONDict = Field(default_factory=dict)

    @field_validator("features")
    @classmethod
    def _sort_keys(cls, value: FeatureDict) -> FeatureDict:
        return dict(sorted(value.items()))


class HistoricalObservation(BaseModel):
    """Observed settlement-compatible station-day maximum."""

    station_code: str
    observed_date: date
    max_temperature: float
    unit: TemperatureUnit = TemperatureUnit.CELSIUS
    source_name: str | None = None
    source_url: str | None = None
    retrieval_time: datetime | None = None
    parsing_status: str | None = None
    confidence: float | None = None
    raw_payload: JSONDict = Field(default_factory=dict)


class IntradayObservation(BaseModel):
    """Observed same-day station state used to eliminate impossible buckets."""

    station_code: str
    observed_date: date
    observed_at: datetime
    max_temperature_c: float
    source_url: str | None = None
    source_family: str | None = None
    raw_payload: JSONDict = Field(default_factory=dict)


class TrainingDatasetRow(BaseModel):
    """One persisted calibration row for a station/day/forecast init time."""

    market_group_id: str
    station_code: str
    city: str | None = None
    target_date: date
    station_timezone: str = "UTC"
    forecast_init_time: datetime
    lead_time_hours: float
    lead_time_bucket: str
    forecast_source: str
    forecast_source_version: str | None = None
    forecast_features: FeatureDict = Field(default_factory=dict)
    realized_max_temperature_c: float | None = None
    realized_source_name: str | None = None
    realized_source_url: str | None = None
    realized_retrieval_time: datetime | None = None
    realized_parsing_status: str | None = None
    realized_confidence: float | None = None
    bucket_metadata: list[JSONDict] = Field(default_factory=list)
    metadata: JSONDict = Field(default_factory=dict)


class HistoricalDataCoverage(BaseModel):
    """Coverage and debugging summary for assembled training data."""

    total_feature_rows: int
    joined_rows: int
    missing_realized_rows: int
    coverage_by_station: dict[str, int] = Field(default_factory=dict)
    missing_realized_by_station: dict[str, int] = Field(default_factory=dict)
    rows_by_lead_time_bucket: dict[str, int] = Field(default_factory=dict)
    sample_rows: list[TrainingDatasetRow] = Field(default_factory=list)


class HistoricalDataBuildResult(BaseModel):
    """Result bundle for historical-data backfills and training joins."""

    rows: list[TrainingDatasetRow] = Field(default_factory=list)
    coverage: HistoricalDataCoverage


class ForecastBackfillResult(BaseModel):
    """Structured result for resumable historical forecast backfills."""

    requested_runs: int
    completed_runs: int = 0
    fetched_runs: int = 0
    skipped_existing_runs: int = 0
    failed_runs: int = 0
    rate_limited_runs: int = 0
    rate_limit_events: int = 0
    snapshots: list[FeatureSnapshot] = Field(default_factory=list)
    stations_covered: list[str] = Field(default_factory=list)
    target_dates_covered: list[date] = Field(default_factory=list)
    failed_examples: list[JSONDict] = Field(default_factory=list)
    checkpoint_path: str | None = None
    report_path: str | None = None
    metadata: JSONDict = Field(default_factory=dict)


class ContinuousDistribution(BaseModel):
    """Continuous daily-maximum temperature distribution parameters."""

    family: DistributionFamily = DistributionFamily.NORMAL
    mean: float
    std: float
    skew: float | None = None
    residual_samples: list[float] = Field(default_factory=list)


class OrderLevel(BaseModel):
    """One order book level."""

    price: float
    size: float


class OutcomeOrderBook(BaseModel):
    """Best executable prices and full level ladders for one bucket contract."""

    market_id: str
    token_id: str
    outcome_label: str
    bids: list[OrderLevel] = Field(default_factory=list)
    asks: list[OrderLevel] = Field(default_factory=list)
    timestamp: datetime | None = None

    @property
    def best_bid(self) -> float | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0].price if self.asks else None

    @property
    def bid_depth(self) -> float:
        return sum(level.size for level in self.bids)

    @property
    def ask_depth(self) -> float:
        return sum(level.size for level in self.asks)


class OrderBookSnapshot(BaseModel):
    """Order books keyed by bucket label."""

    market_group_id: str
    condition_id: str | None = None
    timestamp: datetime
    books: dict[str, OutcomeOrderBook] = Field(default_factory=dict)
    diagnostics: dict[str, JSONDict] = Field(default_factory=dict)
    yes_books: dict[str, OutcomeOrderBook] = Field(default_factory=dict)
    no_books: dict[str, OutcomeOrderBook] = Field(default_factory=dict)
    yes_diagnostics: dict[str, JSONDict] = Field(default_factory=dict)
    no_diagnostics: dict[str, JSONDict] = Field(default_factory=dict)
    raw_payload: JSONDict = Field(default_factory=dict)


class OutcomeSignal(BaseModel):
    """Execution-sized decision for one bucket contract."""

    outcome_label: str
    market_id: str
    token_id: str
    fair_probability: float
    market_bid_probability: float | None = None
    market_ask_probability: float | None = None
    edge_buy: float = 0.0
    edge_sell: float = 0.0
    yes_token_id: str | None = None
    no_token_id: str | None = None
    yes_market_bid_probability: float | None = None
    yes_market_ask_probability: float | None = None
    no_market_bid_probability: float | None = None
    no_market_ask_probability: float | None = None
    fair_no_probability: float | None = None
    buy_yes_edge: float | None = None
    buy_no_edge: float | None = None
    buy_yes_relative_edge: float | None = None
    buy_no_relative_edge: float | None = None
    buy_yes_net_ev: float | None = None
    buy_no_net_ev: float | None = None
    buy_yes_net_relative_edge: float | None = None
    buy_no_net_relative_edge: float | None = None
    buy_yes_uncertainty_hurdle: float | None = None
    buy_no_uncertainty_hurdle: float | None = None
    buy_yes_relative_hurdle: float | None = None
    buy_no_relative_hurdle: float | None = None
    buy_yes_reasons: list[str] = Field(default_factory=list)
    buy_no_reasons: list[str] = Field(default_factory=list)
    buy_yes_edge_attractive: bool = False
    buy_no_edge_attractive: bool = False
    buy_yes_executable: bool = False
    buy_no_executable: bool = False
    buy_yes_edge_policy_passed: bool = False
    buy_no_edge_policy_passed: bool = False
    edge_policy_name: str | None = None
    uncertainty_std_c: float | None = None
    uncertainty_tier: str | None = None
    uncertainty_fallback_level: str | None = None
    selected_direction: str = "none"
    selected_token_id: str | None = None
    selected_fair_probability: float | None = None
    selected_market_bid_probability: float | None = None
    selected_market_ask_probability: float | None = None
    selected_edge: float | None = None
    selected_relative_edge: float | None = None
    selected_net_ev: float | None = None
    selected_net_relative_edge: float | None = None
    selected_uncertainty_hurdle: float | None = None
    selected_relative_hurdle: float | None = None
    selected_effective_ask_probability: float | None = None
    selected_side_executable: bool = False
    attractive_direction: str = "none"
    attractive_side_executable: bool = False
    action: SignalAction = SignalAction.SKIP
    kelly_fraction: float = 0.0
    size_usd: float = 0.0
    reasons: list[str] = Field(default_factory=list)


class MarketSignal(BaseModel):
    """Full pricing output for a grouped weather market."""

    market_group_id: str
    question: str
    created_at: datetime
    mode: ExecutionMode
    distribution: ContinuousDistribution
    fair_probabilities: ProbabilityDict
    market_probabilities: NullableProbabilityDict
    feature_snapshot: FeatureSnapshot
    outcomes: list[OutcomeSignal] = Field(default_factory=list)
    metadata: JSONDict = Field(default_factory=dict)


class TradeAudit(BaseModel):
    """Persisted trade audit log entry."""

    market_group_id: str
    market_id: str
    token_id: str
    outcome_label: str
    side: OrderSide
    mode: ExecutionMode
    price: float
    size_usd: float
    status: str
    rationale: str
    created_at: datetime
    payload: JSONDict = Field(default_factory=dict)


class HealthStatus(BaseModel):
    """Monitoring summary."""

    database_ok: bool
    forecast_source: str
    execution_mode: ExecutionMode
    markets_tracked: int
    latest_signal_at: datetime | None = None
    details: JSONDict = Field(default_factory=dict)


class BacktestResult(BaseModel):
    """High-level backtest summary."""

    total_pnl: float
    total_return: float
    max_drawdown: float
    sharpe_like: float
    turnover: float
    brier_score: float | None = None
    log_loss: float | None = None
    metadata: JSONDict = Field(default_factory=dict)
