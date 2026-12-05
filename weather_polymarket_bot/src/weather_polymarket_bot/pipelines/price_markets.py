"""Pipeline entry point for live pricing against public order books."""

from __future__ import annotations

import json
from typing import Any

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    MarketRepository,
    ObservationRepository,
    SignalRepository,
)
from weather_polymarket_bot.domain.enums import ExecutionMode
from weather_polymarket_bot.domain.models import MarketSignal
from weather_polymarket_bot.integrations.graphcast.feature_extractor import (
    GraphCastFeatureExtractor,
)
from weather_polymarket_bot.integrations.graphcast.graphcast_runner import GraphCastRunner
from weather_polymarket_bot.integrations.polymarket.clob_client import ClobClient
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)
from weather_polymarket_bot.models.calibration.guarded_hybrid_selector import (
    GuardedHybridSelector,
)
from weather_polymarket_bot.models.risk.limits import RiskLimits
from weather_polymarket_bot.services.forecast_service import ForecastService
from weather_polymarket_bot.services.market_scope import filter_markets_in_scope
from weather_polymarket_bot.services.pricing_service import PricingService
from weather_polymarket_bot.utils.logging import get_logger

logger = get_logger(__name__)


def _load_model(
    settings: AppSettings,
) -> tuple[BucketProbabilityModel | GuardedHybridSelector | None, dict[str, Any] | None]:
    hybrid_path = settings.resolved_model_artifact_dir / "guarded_hybrid_selector.pkl"
    diagnostics_path = settings.resolved_model_artifact_dir / "guarded_hybrid_selector_report.json"
    if hybrid_path.exists() and diagnostics_path.exists():
        diagnostics: dict[str, Any] | None = None
        diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        recommendation = diagnostics.get("recommendation", {})
        if bool(recommendation.get("promote_to_default")):
            return GuardedHybridSelector.load(hybrid_path), diagnostics
    path = settings.resolved_model_artifact_dir / "bucket_probability_model.pkl"
    if not path.exists():
        return None, None
    diagnostics_path = settings.resolved_model_artifact_dir / "calibration_diagnostics.json"
    diagnostics: dict[str, Any] | None = None
    if diagnostics_path.exists():
        diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    return BucketProbabilityModel.load(path), diagnostics


def run(settings: AppSettings, runtime_config: RuntimeConfig) -> list[MarketSignal]:
    init_db(settings)
    with session_scope(settings) as session:
        market_repo = MarketRepository(session)
        signal_repo = SignalRepository(session)
        forecast_service = ForecastService(
            forecast_repository=ForecastRepository(session),
            observation_repository=ObservationRepository(session),
            graphcast_runner=GraphCastRunner(settings, runtime_config),
            feature_extractor=GraphCastFeatureExtractor(),
        )
        pricing_service = PricingService(clob_client=ClobClient(settings))
        probability_model, diagnostics = _load_model(settings)
        artifact_path = (
            settings.resolved_model_artifact_dir / "guarded_hybrid_selector.pkl"
            if isinstance(probability_model, GuardedHybridSelector)
            else settings.resolved_model_artifact_dir / "bucket_probability_model.pkl"
        )
        if probability_model is None:
            logger.warning(
                "Pricing using fallback distribution",
                extra={"probability_mode": "fallback_distribution"},
            )
        else:
            walk_forward_overall = None if diagnostics is None else diagnostics.get(
                "walk_forward_overall"
            )
            logger.info(
                "Pricing using calibrated artifact",
                extra={
                    "probability_mode": probability_model.mode_name,
                    "artifact_path": str(artifact_path),
                    "training_rows": (
                        None if diagnostics is None else diagnostics.get("training_rows")
                    ),
                    "walk_forward_rows": (
                        None if walk_forward_overall is None else walk_forward_overall.get("rows")
                    ),
                    "walk_forward_rmse": (
                        None if walk_forward_overall is None else walk_forward_overall.get("rmse")
                    ),
                },
            )
        risk_limits = RiskLimits(
            bankroll_usd=runtime_config.risk.bankroll_usd,
            kelly_fraction=runtime_config.risk.kelly_fraction,
            max_kelly_fraction=runtime_config.risk.max_kelly_fraction,
            max_position_fraction=runtime_config.risk.max_position_fraction,
            max_city_day_fraction=runtime_config.risk.max_city_day_fraction,
            max_total_exposure_fraction=runtime_config.risk.max_total_exposure_fraction,
            edge_policy=runtime_config.risk.edge_policy,
            min_edge_threshold=runtime_config.risk.min_edge_threshold,
            min_net_ev_threshold=runtime_config.risk.min_net_ev_threshold,
            standard_absolute_edge_floor=runtime_config.risk.standard_absolute_edge_floor,
            cheap_tail_absolute_edge_floor=runtime_config.risk.cheap_tail_absolute_edge_floor,
            min_relative_edge_threshold=runtime_config.risk.min_relative_edge_threshold,
            cheap_tail_min_relative_edge_threshold=(
                runtime_config.risk.cheap_tail_min_relative_edge_threshold
            ),
            cheap_tail_price_cutoff=runtime_config.risk.cheap_tail_price_cutoff,
            low_uncertainty_std_c=runtime_config.risk.low_uncertainty_std_c,
            medium_uncertainty_std_c=runtime_config.risk.medium_uncertainty_std_c,
            medium_uncertainty_multiplier=runtime_config.risk.medium_uncertainty_multiplier,
            high_uncertainty_multiplier=runtime_config.risk.high_uncertainty_multiplier,
            coarse_uncertainty_multiplier=runtime_config.risk.coarse_uncertainty_multiplier,
            min_orderbook_depth=runtime_config.risk.min_orderbook_depth,
            max_spread=runtime_config.risk.max_spread,
            max_model_std_c=runtime_config.risk.max_model_std_c,
            min_minutes_to_resolution=runtime_config.risk.min_minutes_to_resolution,
        )
        signals: list[MarketSignal] = []
        markets = filter_markets_in_scope(
            market_repo.list_markets_with_rules(active_only=False),
            runtime_config.discovery.target_date,
            settings.default_timezone,
        )
        for market in markets:
            feature_snapshot = forecast_service.compute_features(market)
            signal = pricing_service.price_market(
                market=market,
                feature_snapshot=feature_snapshot,
                probability_model=probability_model,
                risk_limits=risk_limits,
                consensus_shrink=runtime_config.risk.consensus_shrink,
                fee_bps=runtime_config.risk.fees_bps,
                slippage_bps=runtime_config.risk.slippage_bps,
                execution_mode=(
                    ExecutionMode.PAPER
                    if settings.paper_trading_enabled
                    else settings.execution_mode
                ),
            )
            signal.metadata["probability_mode"] = pricing_service.probability_mode_name(
                probability_model
            )
            if probability_model is not None:
                signal.metadata["calibration_artifact_path"] = str(artifact_path)
                if diagnostics is not None and diagnostics.get("walk_forward_overall") is not None:
                    signal.metadata["walk_forward_rows"] = diagnostics["walk_forward_overall"].get(
                        "rows"
                    )
            signals.append(signal_repo.save_signal(signal))
        return signals
