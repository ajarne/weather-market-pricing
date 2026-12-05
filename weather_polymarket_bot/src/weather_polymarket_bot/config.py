"""Application settings and YAML runtime configuration."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from weather_polymarket_bot.domain.enums import ExecutionMode, ForecastSource, TemperatureUnit


class DiscoveryConfig(BaseModel):
    """Weather market discovery filters."""

    weather_patterns: list[str] = Field(
        default_factory=lambda: [
            "highest temperature in",
            "max temperature in",
            "maximum temperature in",
        ]
    )
    target_date: str | None = "today"
    page_size: int = 100
    max_pages: int = 20


class ForecastRuntimeConfig(BaseModel):
    """Forecast extraction and feature runtime configuration."""

    interpolation_method: str = "idw"
    lead_hours_default: int = 48
    mock_temperature_bias_c: float = 0.0
    allow_mock_fallback: bool = True
    station_buffer_degrees: float = 0.25


class RiskRuntimeConfig(BaseModel):
    """Risk and execution sizing knobs."""

    bankroll_usd: float = 10_000.0
    kelly_fraction: float = 0.10
    max_kelly_fraction: float = 0.25
    max_position_fraction: float = 0.02
    max_city_day_fraction: float = 0.05
    max_total_exposure_fraction: float = 0.20
    edge_policy: str = "hybrid"
    min_edge_threshold: float = 0.03
    min_net_ev_threshold: float = 0.0
    standard_absolute_edge_floor: float = 0.01
    cheap_tail_absolute_edge_floor: float = 0.005
    min_relative_edge_threshold: float = 0.08
    cheap_tail_min_relative_edge_threshold: float = 0.25
    cheap_tail_price_cutoff: float = 0.10
    low_uncertainty_std_c: float = 1.5
    medium_uncertainty_std_c: float = 2.5
    medium_uncertainty_multiplier: float = 1.5
    high_uncertainty_multiplier: float = 2.0
    coarse_uncertainty_multiplier: float = 1.5
    min_orderbook_depth: float = 50.0
    max_spread: float = 0.08
    max_model_std_c: float = 4.0
    min_minutes_to_resolution: int = 180
    consensus_shrink: float = 0.20
    fees_bps: float = 10.0
    slippage_bps: float = 20.0


class SimulationRuntimeConfig(BaseModel):
    """Simulation-only gating for paper trading and backtests."""

    mode: str = "trusted_only"
    hybrid_regime_mode: str = "monitor_only"
    hybrid_small_size_scale: float = 0.10
    probationary_mode: str = "monitor_only"
    probationary_small_size_scale: float = 0.02
    probationary_min_station_rows: int = 4
    probationary_min_station_unique_dates: int = 3
    probationary_min_regime_rows: int = 1
    probationary_min_regime_unique_dates: int = 1
    covered_low_confidence_mode: str = "monitor_only"
    covered_low_confidence_small_size_scale: float = 0.01
    covered_low_confidence_min_station_rows: int = 24
    covered_low_confidence_min_station_unique_dates: int = 4
    covered_low_confidence_min_regime_rows: int = 8
    covered_low_confidence_min_regime_unique_dates: int = 3
    require_calibrated_mode: bool = True
    allow_fallback_mode: bool = False
    require_trusted_station: bool = True
    require_trusted_regime: bool = True
    hybrid_regimes: list[str] = Field(
        default_factory=lambda: [
            "KORD|24_48h",
            "KATL|24_48h",
            "KAUS|24_48h",
            "KDAL|24_48h",
        ]
    )
    covered_low_confidence_regimes: list[str] = Field(
        default_factory=list
    )


class MarketMakingRuntimeConfig(BaseModel):
    """Runtime controls for the narrow fast market-making loop."""

    enabled: bool = False
    kill_switch: bool = False
    mode: str = "dry_run"
    quoting_style: str = "flexible"
    persist_signals_in_hot_loop: bool = False
    estimated_maker_rebate_bps: float = 0.0
    allowed_regimes: list[str] = Field(
        default_factory=lambda: [
            "RJTT|24_48h",
            "EDDM|12_24h",
        ]
    )
    monitor_regimes: list[str] = Field(default_factory=lambda: ["LTAC|12_24h"])
    lane_quote_preference_by_regime: dict[str, str] = Field(
        default_factory=lambda: {
            "RJTT|24_48h": "two_sided_preferred",
            "EDDM|12_24h": "one_sided_preferred",
        }
    )
    maker_safety_margin_default: float = 0.008
    maker_safety_margin_by_regime: dict[str, float] = Field(
        default_factory=lambda: {
            "RJTT|24_48h": 0.005,
            "EDDM|12_24h": 0.012,
        }
    )
    extreme_probability_low_threshold: float = 0.05
    extreme_probability_high_threshold: float = 0.95
    clean_two_sided_max_spread_default: float = 0.03
    clean_two_sided_max_spread_by_regime: dict[str, float] = Field(
        default_factory=lambda: {
            "RJTT|24_48h": 0.03,
            "EDDM|12_24h": 0.015,
        }
    )
    inventory_skew_fraction: float = 0.30
    fair_move_requote_threshold_default: float = 0.006
    fair_move_requote_threshold_by_regime: dict[str, float] = Field(
        default_factory=lambda: {
            "RJTT|24_48h": 0.006,
            "EDDM|12_24h": 0.004,
        }
    )
    buffer_move_requote_threshold_default: float = 0.003
    buffer_move_requote_threshold_by_regime: dict[str, float] = Field(
        default_factory=lambda: {
            "RJTT|24_48h": 0.003,
            "EDDM|12_24h": 0.002,
        }
    )
    forecast_refresh_interval_iterations: int = 6
    tick_size: float = 0.001
    min_quote_price: float = 0.001
    max_quote_price: float = 0.999
    max_quote_size_usd: float = 50.0
    min_quote_size_usd: float = 5.0
    quote_edge_scale: float = 0.05
    max_inventory_per_outcome_usd: float = 100.0
    max_inventory_per_lane_usd: float = 250.0
    max_total_exposure_usd: float = 400.0
    max_live_quotes: int = 24
    size_uncertainty_shrink_high: float = 0.50
    size_uncertainty_shrink_medium: float = 0.75
    size_confidence_shrink_medium: float = 0.75
    size_confidence_shrink_low: float = 0.50


class CalibrationRuntimeConfig(BaseModel):
    """Calibration and trust-diagnostics runtime configuration."""

    # Bootstrap thresholds (relaxed from 12/8/4 and 0.25).
    # The original values prevented any regime from becoming trusted with <2
    # weeks of observations, because `below_threshold_rate` counts hierarchical
    # fallbacks (not prediction error), which are structurally unavoidable when
    # per-(station, month, lead) buckets have <12 rows.
    # Tighten these back toward 12/8/4 and 0.25 before enabling live execution.
    min_station_history: int = 6
    min_station_lead_history: int = 4
    min_station_month_lead_history: int = 2
    min_lead_time_history: int = 20
    min_month_history: int = 20
    min_walk_forward_train_dates: int = 7
    walk_forward_test_dates: int = 1
    walk_forward_step_dates: int = 1
    high_confidence_std_c: float = 1.5
    medium_confidence_std_c: float = 2.5
    trusted_regime_max_below_threshold_rate: float = 0.45
    trusted_regime_max_rmse_multiplier: float = 1.25
    trusted_station_min_unique_dates: int = 8
    trusted_regime_min_unique_dates: int = 6
    trusted_station_max_rmse_c: float = 6.0
    trusted_regime_max_rmse_c: float = 3.0
    trusted_station_max_residual_std_c: float = 5.0
    trusted_regime_max_residual_std_c: float = 2.5
    trusted_station_max_bucket_log_loss: float = 1.60
    trusted_regime_max_bucket_log_loss: float = 1.45
    trusted_station_max_bucket_brier_score: float = 0.75
    trusted_regime_max_bucket_brier_score: float = 0.65


class StationOverride(BaseModel):
    """Manual station metadata override."""

    station_code: str
    name: str
    lat: float | None = None
    lon: float | None = None
    timezone: str = "UTC"
    source_page: str | None = None
    unit: TemperatureUnit = TemperatureUnit.CELSIUS
    icao: str | None = None
    iata: str | None = None


class RuntimeConfig(BaseModel):
    """YAML-based non-secret runtime configuration."""

    discovery: DiscoveryConfig = Field(default_factory=DiscoveryConfig)
    forecast: ForecastRuntimeConfig = Field(default_factory=ForecastRuntimeConfig)
    risk: RiskRuntimeConfig = Field(default_factory=RiskRuntimeConfig)
    simulation: SimulationRuntimeConfig = Field(default_factory=SimulationRuntimeConfig)
    market_making: MarketMakingRuntimeConfig = Field(default_factory=MarketMakingRuntimeConfig)
    calibration: CalibrationRuntimeConfig = Field(default_factory=CalibrationRuntimeConfig)
    station_overrides: dict[str, StationOverride] = Field(default_factory=dict)


class AppSettings(BaseSettings):
    """Environment-backed application settings."""

    model_config = SettingsConfigDict(
        env_prefix="WPB_",
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
    )

    environment: str = "development"
    debug: bool = True
    log_level: str = "INFO"
    database_url: str = "sqlite+pysqlite:///./weather_polymarket_bot.db"

    gamma_base_url: str = "https://gamma-api.polymarket.com"
    data_base_url: str = "https://data-api.polymarket.com"
    clob_base_url: str = "https://clob.polymarket.com"
    market_ws_url: str = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
    user_ws_url: str = "wss://ws-subscriptions-clob.polymarket.com/ws/user"
    request_timeout_seconds: float = 20.0
    max_retries: int = 4

    polymarket_api_key: str | None = None
    polymarket_api_secret: str | None = None
    polymarket_api_passphrase: str | None = None
    polymarket_private_key: str | None = None

    execution_mode: ExecutionMode = ExecutionMode.PAPER
    dry_run: bool = True
    paper_trading_enabled: bool = True

    forecast_source: ForecastSource = ForecastSource.GRAPHCAST_GFS
    graphcast_repo_path: str = "../graphcast"
    graphcast_dataset_path: str | None = None
    gencast_dataset_path: str | None = None
    graphcast_http_source: str | None = None
    open_meteo_base_url: str = "https://api.open-meteo.com/v1/gfs"
    open_meteo_single_runs_base_url: str = "https://single-runs-api.open-meteo.com/v1/forecast"
    open_meteo_model: str = "gfs_graphcast025"
    open_meteo_cell_selection: str = "land"
    backfill_request_delay_seconds: float = 0.25
    backfill_max_request_delay_seconds: float = 8.0
    backfill_retry_attempts: int = 5
    backfill_retry_base_delay_seconds: float = 1.0
    backfill_backoff_factor: float = 2.0

    model_artifact_dir: str = "./artifacts"
    settings_file: str = "./configs/settings.example.yaml"
    default_timezone: str = "UTC"

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    @property
    def workspace_root(self) -> Path:
        return self.project_root.parent

    @property
    def resolved_graphcast_repo_path(self) -> Path:
        path = Path(self.graphcast_repo_path)
        if path.is_absolute():
            return path
        return (self.project_root / path).resolve()

    @property
    def resolved_model_artifact_dir(self) -> Path:
        path = Path(self.model_artifact_dir)
        if path.is_absolute():
            return path
        return (self.project_root / path).resolve()


def load_runtime_config(path: str | Path | None = None) -> RuntimeConfig:
    """Load the YAML runtime configuration if present."""

    settings = get_settings()
    config_path = Path(path or settings.settings_file)
    if not config_path.is_absolute():
        config_path = (settings.project_root / config_path).resolve()
    if not config_path.exists():
        return RuntimeConfig()
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return RuntimeConfig.model_validate(data)


def dump_runtime_config(config: RuntimeConfig) -> dict[str, Any]:
    """Convert runtime config into plain data structures."""

    return config.model_dump(mode="json")


@lru_cache
def get_settings() -> AppSettings:
    """Return the process-wide settings singleton."""

    return AppSettings()
