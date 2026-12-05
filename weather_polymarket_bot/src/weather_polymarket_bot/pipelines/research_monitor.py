"""Daily research/monitoring mode for fair probabilities versus headline and executable prices."""

from __future__ import annotations

from datetime import UTC, datetime

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    MarketRepository,
    ObservationRepository,
    StationRepository,
)
from weather_polymarket_bot.integrations.graphcast.feature_extractor import (
    GraphCastFeatureExtractor,
)
from weather_polymarket_bot.integrations.graphcast.graphcast_runner import GraphCastRunner
from weather_polymarket_bot.integrations.polymarket.clob_client import ClobClient
from weather_polymarket_bot.integrations.polymarket.gamma_client import GammaClient
from weather_polymarket_bot.models.risk.limits import RiskLimits
from weather_polymarket_bot.pipelines.price_markets import _load_model
from weather_polymarket_bot.services.forecast_service import ForecastService
from weather_polymarket_bot.services.market_data_audit_service import MarketDataAuditService
from weather_polymarket_bot.services.market_scope import filter_markets_in_scope
from weather_polymarket_bot.services.market_service import MarketService
from weather_polymarket_bot.services.pricing_service import PricingService
from weather_polymarket_bot.services.research_monitor_service import ResearchMonitorService


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    report_path: str,
    latest_outcomes_path: str,
    history_path: str,
    history_summary_path: str,
    refresh_markets: bool = True,
) -> dict[str, object]:
    init_db(settings)
    with session_scope(settings) as session:
        gamma_client = GammaClient(settings)
        market_repo = MarketRepository(session)
        market_service = MarketService(
            gamma_client=gamma_client,
            market_repository=market_repo,
            station_repository=StationRepository(session),
            settings=settings,
            runtime_config=runtime_config,
        )
        if refresh_markets:
            discovered = market_service.discover_markets()
            market_service.parse_market_rules(discovered)
        forecast_service = ForecastService(
            forecast_repository=ForecastRepository(session),
            observation_repository=ObservationRepository(session),
            graphcast_runner=GraphCastRunner(settings, runtime_config),
            feature_extractor=GraphCastFeatureExtractor(),
        )
        pricing_service = PricingService(clob_client=ClobClient(settings))
        probability_model, _ = _load_model(settings)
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
        audit_service = MarketDataAuditService()
        rows: list[dict[str, object]] = []
        markets = filter_markets_in_scope(
            market_repo.list_markets_with_rules(active_only=False),
            runtime_config.discovery.target_date,
            settings.default_timezone,
        )
        for market in markets:
            feature_snapshot = forecast_service.compute_features(market)
            snapshot = pricing_service.clob_client.build_market_snapshot(market)
            signal = pricing_service.price_with_snapshot(
                market=market,
                feature_snapshot=feature_snapshot,
                orderbook_snapshot=snapshot,
                probability_model=probability_model,
                risk_limits=risk_limits,
                consensus_shrink=runtime_config.risk.consensus_shrink,
                fee_bps=runtime_config.risk.fees_bps,
                slippage_bps=runtime_config.risk.slippage_bps,
                execution_mode=settings.execution_mode,
            )
            rows.extend(
                audit_service.build_outcome_rows(
                    market=market,
                    signal=signal,
                    orderbook_snapshot=snapshot,
                    trusted_only=False,
                    stale_after_seconds=300.0,
                )
            )
        service = ResearchMonitorService()
        frame = service.build_monitor_frame(
            rows=rows,
            run_timestamp=datetime.now(UTC),
            interesting_edge_threshold=runtime_config.risk.min_edge_threshold,
            hybrid_regimes=runtime_config.simulation.hybrid_regimes,
        )
        return service.write_artifacts(
            frame=frame,
            report_path=report_path,
            latest_outcomes_path=latest_outcomes_path,
            history_path=history_path,
            history_summary_path=history_summary_path,
        )
