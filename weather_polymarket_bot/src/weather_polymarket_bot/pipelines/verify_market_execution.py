"""Focused manual verification of market selection, token mapping, and executable books."""

from __future__ import annotations

from typing import Any

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    MarketRepository,
    ObservationRepository,
    StationRepository,
)
from weather_polymarket_bot.domain.models import MarketSignal, WeatherMarket
from weather_polymarket_bot.integrations.graphcast.feature_extractor import (
    GraphCastFeatureExtractor,
)
from weather_polymarket_bot.integrations.graphcast.graphcast_runner import GraphCastRunner
from weather_polymarket_bot.integrations.polymarket.clob_client import ClobClient
from weather_polymarket_bot.integrations.polymarket.gamma_client import GammaClient
from weather_polymarket_bot.models.risk.limits import RiskLimits
from weather_polymarket_bot.pipelines.price_markets import _load_model
from weather_polymarket_bot.services.forecast_service import ForecastService
from weather_polymarket_bot.services.market_execution_verification_service import (
    MarketExecutionVerificationService,
)
from weather_polymarket_bot.services.market_scope import (
    discovery_date_candidates,
    filter_markets_in_scope,
)
from weather_polymarket_bot.services.market_service import MarketService
from weather_polymarket_bot.services.pricing_service import PricingService


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    report_path: str,
    outcomes_csv_path: str,
    markdown_path: str,
    trusted_market_limit: int = 1,
    reference_open_market_limit: int = 2,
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
        probability_model, _ = _load_model(settings)
        pricing_service = PricingService(clob_client=clob_client)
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
        local_markets = market_repo.list_markets_with_rules(active_only=False)
        local_market_by_group_id = {market.market_group_id: market for market in local_markets}
        local_scope_markets = filter_markets_in_scope(
            local_markets,
            runtime_config.discovery.target_date,
            settings.default_timezone,
        )
        signal_by_group_id: dict[str, MarketSignal] = {}
        for market in local_scope_markets:
            feature_snapshot = forecast_service.compute_features(market)
            signal_by_group_id[market.market_group_id] = pricing_service.price_market(
                market=market,
                feature_snapshot=feature_snapshot,
                probability_model=probability_model,
                risk_limits=risk_limits,
                consensus_shrink=runtime_config.risk.consensus_shrink,
                fee_bps=runtime_config.risk.fees_bps,
                slippage_bps=runtime_config.risk.slippage_bps,
                execution_mode=settings.execution_mode,
            )

        selected_markets: list[tuple[str, WeatherMarket]] = []
        trusted_scope = [
            market
            for market in local_scope_markets
            if signal_by_group_id.get(market.market_group_id) is not None
            and signal_by_group_id[market.market_group_id].metadata.get("regime_trust_status")
            == "trusted"
        ]
        selected_markets.extend(
            ("trusted_scope", market) for market in trusted_scope[: max(0, trusted_market_limit)]
        )

        fresh_open_markets = _fresh_open_reference_markets(
            settings=settings,
            runtime_config=runtime_config,
            gamma_client=gamma_client,
        )
        trusted_ids = {market.market_group_id for market in trusted_scope}
        for market in fresh_open_markets:
            if market.market_group_id in trusted_ids:
                continue
            local_market = local_market_by_group_id.get(market.market_group_id)
            if local_market is None or local_market.parsed_rules is None:
                continue
            selected_markets.append(("open_reference", local_market))
            if len([item for item in selected_markets if item[0] == "open_reference"]) >= max(
                0,
                reference_open_market_limit,
            ):
                break

        verification_service = MarketExecutionVerificationService(clob_client=clob_client)
        rows: list[dict[str, Any]] = []
        for sample_type, market in selected_markets:
            fresh_event = _fresh_event_by_slug(gamma_client=gamma_client, slug=market.slug)
            signal = signal_by_group_id.get(market.market_group_id)
            if signal is None:
                feature_snapshot = forecast_service.compute_features(market)
                signal = pricing_service.price_market(
                    market=market,
                    feature_snapshot=feature_snapshot,
                    probability_model=probability_model,
                    risk_limits=risk_limits,
                    consensus_shrink=runtime_config.risk.consensus_shrink,
                    fee_bps=runtime_config.risk.fees_bps,
                    slippage_bps=runtime_config.risk.slippage_bps,
                    execution_mode=settings.execution_mode,
                )
            rows.extend(
                verification_service.build_rows(
                    market=market,
                    signal=signal,
                    fresh_event=fresh_event,
                    sample_type=sample_type,
                    sample_outcomes_per_market=sample_outcomes_per_market,
                )
            )
        report, frame = verification_service.build_report(rows=rows)
        frame = verification_service.enrich_decision_bottlenecks(frame)
        report, frame = verification_service.build_report(rows=frame.to_dict(orient="records"))
        verification_service.write_artifacts(
            report=report,
            frame=frame,
            report_path=report_path,
            outcomes_csv_path=outcomes_csv_path,
            markdown_path=markdown_path,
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


def _fresh_open_reference_markets(
    *,
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    gamma_client: GammaClient,
) -> list[WeatherMarket]:
    date_candidates = discovery_date_candidates(
        runtime_config.discovery.target_date,
        settings.default_timezone,
    )
    discovered: dict[str, WeatherMarket] = {}
    if date_candidates is None:
        markets = gamma_client.discover_weather_markets(
            page_size=runtime_config.discovery.page_size,
            max_pages=runtime_config.discovery.max_pages,
            custom_patterns=runtime_config.discovery.weather_patterns,
            event_date=None,
        )
        discovered = {market.market_group_id: market for market in markets}
    else:
        for candidate_date in date_candidates:
            markets = gamma_client.discover_weather_markets(
                page_size=runtime_config.discovery.page_size,
                max_pages=runtime_config.discovery.max_pages,
                custom_patterns=runtime_config.discovery.weather_patterns,
                event_date=candidate_date.isoformat(),
            )
            for market in markets:
                discovered[market.market_group_id] = market
    return sorted(discovered.values(), key=lambda item: (item.target_date or "", item.question))
