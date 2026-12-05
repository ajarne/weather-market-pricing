"""Deep end-to-end audit of executable directional edge on fresh live markets."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    MarketRepository,
    ObservationRepository,
    StationRepository,
)
from weather_polymarket_bot.domain.models import WeatherMarket
from weather_polymarket_bot.integrations.graphcast.feature_extractor import (
    GraphCastFeatureExtractor,
)
from weather_polymarket_bot.integrations.graphcast.graphcast_runner import GraphCastRunner
from weather_polymarket_bot.integrations.polymarket.clob_client import ClobClient
from weather_polymarket_bot.integrations.polymarket.gamma_client import GammaClient
from weather_polymarket_bot.models.risk.limits import RiskLimits
from weather_polymarket_bot.pipelines.price_markets import _load_model
from weather_polymarket_bot.services.edge_pipeline_audit_service import (
    EdgePipelineAuditService,
)
from weather_polymarket_bot.services.forecast_service import ForecastService
from weather_polymarket_bot.services.market_scope import filter_markets_in_scope
from weather_polymarket_bot.services.market_service import MarketService
from weather_polymarket_bot.services.pricing_service import PricingService
from weather_polymarket_bot.services.signal_simulation_service import (
    SignalSimulationService,
)


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    report_path: str,
    outcomes_csv_path: str,
    markdown_path: str,
    market_summary_csv_path: str,
    sample_market_limit: int = 5,
    sample_outcomes_per_market: int = 4,
    refresh_markets: bool = True,
) -> dict[str, Any]:
    init_db(settings)
    with session_scope(settings) as session:
        gamma_client = GammaClient(settings)
        clob_client = ClobClient(settings)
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
        pricing_service = PricingService(clob_client=clob_client)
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
        simulation_service = SignalSimulationService(
            hybrid_regimes=runtime_config.simulation.hybrid_regimes,
            hybrid_regime_mode=runtime_config.simulation.hybrid_regime_mode,
            hybrid_small_size_scale=runtime_config.simulation.hybrid_small_size_scale,
            require_calibrated_mode=runtime_config.simulation.require_calibrated_mode,
            allow_fallback_mode=runtime_config.simulation.allow_fallback_mode,
            require_trusted_station=runtime_config.simulation.require_trusted_station,
            require_trusted_regime=runtime_config.simulation.require_trusted_regime,
        )

        current_markets = filter_markets_in_scope(
            market_repo.list_markets_with_rules(active_only=False),
            runtime_config.discovery.target_date,
            settings.default_timezone,
        )
        priced: list[tuple[WeatherMarket, Any, Any, list[dict[str, Any]]]] = []
        for market in current_markets:
            feature_snapshot = forecast_service.compute_features(market)
            snapshot = clob_client.build_market_snapshot(market)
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
            decisions = simulation_service.evaluate_signal(signal)
            priced.append((market, signal, snapshot, decisions))

        trusted = [
            item for item in priced if item[1].metadata.get("regime_trust_status") == "trusted"
        ]
        other = [item for item in priced if item not in trusted]
        sampled = trusted[:sample_market_limit]
        if len(sampled) < sample_market_limit:
            sampled.extend(other[: sample_market_limit - len(sampled)])

        audit_service = EdgePipelineAuditService()
        rows: list[dict[str, Any]] = []
        run_timestamp = datetime.now(UTC)
        for market, signal, snapshot, decisions in sampled:
            fresh_event = _fresh_event_by_slug(gamma_client=gamma_client, slug=market.slug)
            sample_type = (
                "trusted_current"
                if signal.metadata.get("regime_trust_status") == "trusted"
                else "current_open_reference"
            )
            rows.extend(
                audit_service.build_rows(
                    market=market,
                    signal=signal,
                    orderbook_snapshot=snapshot,
                    fresh_event=fresh_event,
                    decisions=decisions,
                    risk_limits=risk_limits,
                    sample_type=sample_type,
                    sample_outcomes_per_market=sample_outcomes_per_market,
                    run_timestamp=run_timestamp,
                )
            )

        import pandas as pd

        frame = audit_service.enrich_root_causes(pd.DataFrame(rows))
        report = audit_service.build_report(frame=frame)
        report["current_scope"] = {
            "market_count": len(current_markets),
            "trusted_market_count": len(trusted),
            "sampled_market_count": len(sampled),
            "sampled_markets": [
                {
                    "market_group_id": market.market_group_id,
                    "question": market.question,
                    "station_trust_status": signal.metadata.get("station_trust_status"),
                    "regime_trust_status": signal.metadata.get("regime_trust_status"),
                    "trust_failure_reason": signal.metadata.get("trust_failure_reason"),
                }
                for market, signal, _, _ in sampled
            ],
        }
        audit_service.write_artifacts(
            report=report,
            frame=frame,
            report_path=report_path,
            outcomes_csv_path=outcomes_csv_path,
            markdown_path=markdown_path,
            market_summary_csv_path=market_summary_csv_path,
        )
        return report


def _fresh_event_by_slug(
    *,
    gamma_client: GammaClient,
    slug: str | None,
) -> dict[str, Any] | None:
    if not slug:
        return None
    events = gamma_client.list_events(
        limit=5,
        offset=0,
        active=None,
        closed=None,
        slug=slug,
    )
    if not events:
        return None
    return events[0]
