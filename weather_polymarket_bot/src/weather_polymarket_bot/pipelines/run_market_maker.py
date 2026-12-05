"""Run the narrow fast market-making loop for RJTT and EDDM."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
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
from weather_polymarket_bot.domain.models import MarketSignal, WeatherMarket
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
from weather_polymarket_bot.pipelines import discover_markets, parse_rules, price_markets
from weather_polymarket_bot.services.forecast_service import ForecastService
from weather_polymarket_bot.services.market_making_service import MarketMakingService
from weather_polymarket_bot.services.market_scope import filter_markets_in_scope
from weather_polymarket_bot.services.pricing_service import PricingService


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    output_dir: str = "artifacts/market_maker",
    refresh_markets: bool = True,
    iterations: int = 1,
    sleep_seconds: float = 0.0,
    mode: str | None = None,
    history_signal_limit: int = 0,
) -> dict[str, Any]:
    init_db(settings)
    market_making = runtime_config.market_making
    resolved_mode = str(mode or market_making.mode or "dry_run")
    if resolved_mode != "dry_run":
        raise RuntimeError(
            "Live market making is intentionally disabled until signed order submission "
            "is integrated into the dedicated market-making path."
        )
    if refresh_markets:
        discover_markets.run(settings, runtime_config)
        parse_rules.run(settings, runtime_config)

    probability_model, diagnostics = price_markets._load_model(settings)
    graphcast_runner = GraphCastRunner(settings, runtime_config)
    clob_client = ClobClient(settings)
    pricing_service = PricingService(clob_client=clob_client)
    market_maker = _build_market_maker(
        market_making=market_making,
        runtime_config=runtime_config,
        quoting_style=market_making.quoting_style,
    )
    strict_market_maker = _build_market_maker(
        market_making=market_making,
        runtime_config=runtime_config,
        quoting_style="strict_two_sided",
    )
    iteration_summaries: list[dict[str, Any]] = []
    strict_iteration_summaries: list[dict[str, Any]] = []
    historical_replay_signal_count = 0
    with session_scope(settings) as session:
        market_repo = MarketRepository(session)
        signal_repo = SignalRepository(session)
        forecast_service = ForecastService(
            forecast_repository=ForecastRepository(session),
            observation_repository=ObservationRepository(session),
            graphcast_runner=graphcast_runner,
            feature_extractor=GraphCastFeatureExtractor(),
        )
        target_markets = _load_target_markets(
            market_repo=market_repo,
            runtime_config=runtime_config,
            settings=settings,
            allowed_regimes=market_making.allowed_regimes,
        )
        for iteration in range(iterations):
            force_forecast_refresh = _should_refresh_forecasts(
                iteration=iteration,
                refresh_interval=market_making.forecast_refresh_interval_iterations,
            )
            iteration_timestamp = datetime.now(UTC)
            signals = _price_target_regimes(
                settings=settings,
                runtime_config=runtime_config,
                forecast_service=forecast_service,
                signal_repo=signal_repo,
                pricing_service=pricing_service,
                probability_model=probability_model,
                diagnostics=diagnostics,
                allowed_regimes=market_making.allowed_regimes,
                target_markets=target_markets,
                force_forecast_refresh=force_forecast_refresh,
                persist_signals=market_making.persist_signals_in_hot_loop,
            )
            iteration_summaries.append(
                market_maker.process_iteration(
                    signals=signals,
                    iteration=iteration,
                    run_timestamp=iteration_timestamp,
                    kill_switch=market_making.kill_switch,
                )
            )
            strict_iteration_summaries.append(
                strict_market_maker.process_iteration(
                    signals=signals,
                    iteration=iteration,
                    run_timestamp=iteration_timestamp,
                    kill_switch=market_making.kill_switch,
                )
            )
            if iteration < iterations - 1 and sleep_seconds > 0:
                time.sleep(sleep_seconds)

        if history_signal_limit > 0:
            historical_signals = _load_historical_target_signals(
                signal_repo=signal_repo,
                allowed_regimes=market_making.allowed_regimes,
                limit=history_signal_limit,
            )
            historical_replay_signal_count = len(historical_signals)
            for offset, signal in enumerate(historical_signals, start=iterations):
                iteration_summaries.append(
                    market_maker.process_iteration(
                        signals=[signal],
                        iteration=offset,
                        run_timestamp=signal.created_at,
                        kill_switch=market_making.kill_switch,
                    )
                )
                strict_iteration_summaries.append(
                    strict_market_maker.process_iteration(
                        signals=[signal],
                        iteration=offset,
                        run_timestamp=signal.created_at,
                        kill_switch=market_making.kill_switch,
                    )
                )
    artifact_paths = market_maker.write_artifacts(output_dir=output_dir)
    strict_output_dir = str(Path(output_dir) / "strict_two_sided")
    strict_artifact_paths = strict_market_maker.write_artifacts(output_dir=strict_output_dir)
    comparison = _build_quote_mode_comparison(
        flexible_report=market_maker.build_report(),
        strict_report=strict_market_maker.build_report(),
    )
    summary = {
        "status": "ok",
        "mode": resolved_mode,
        "quoting_style": market_making.quoting_style,
        "iterations": iterations,
        "history_signal_limit": history_signal_limit,
        "historical_replay_signal_count": historical_replay_signal_count,
        "sleep_seconds": sleep_seconds,
        "allowed_regimes": market_making.allowed_regimes,
        "kill_switch": market_making.kill_switch,
        "artifact_paths": artifact_paths,
        "strict_artifact_paths": strict_artifact_paths,
        "last_iteration": iteration_summaries[-1] if iteration_summaries else {},
        "last_iteration_strict_two_sided": (
            strict_iteration_summaries[-1] if strict_iteration_summaries else {}
        ),
        "market_maker_report": market_maker.build_report(),
        "strict_two_sided_report": strict_market_maker.build_report(),
        "quote_mode_comparison": comparison,
    }
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "daily_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    (output_path / "quote_mode_comparison.json").write_text(
        json.dumps(comparison, indent=2),
        encoding="utf-8",
    )
    return summary


def _build_market_maker(
    *,
    market_making: Any,
    runtime_config: RuntimeConfig,
    quoting_style: str,
) -> MarketMakingService:
    return MarketMakingService(
        allowed_regimes=market_making.allowed_regimes,
        quoting_style=quoting_style,
        lane_quote_preference_by_regime=market_making.lane_quote_preference_by_regime,
        maker_safety_margin_default=market_making.maker_safety_margin_default,
        maker_safety_margin_by_regime=market_making.maker_safety_margin_by_regime,
        extreme_probability_low_threshold=market_making.extreme_probability_low_threshold,
        extreme_probability_high_threshold=market_making.extreme_probability_high_threshold,
        clean_two_sided_max_spread_default=market_making.clean_two_sided_max_spread_default,
        clean_two_sided_max_spread_by_regime=(
            market_making.clean_two_sided_max_spread_by_regime
        ),
        inventory_skew_fraction=market_making.inventory_skew_fraction,
        fair_move_requote_threshold_default=market_making.fair_move_requote_threshold_default,
        fair_move_requote_threshold_by_regime=market_making.fair_move_requote_threshold_by_regime,
        buffer_move_requote_threshold_default=market_making.buffer_move_requote_threshold_default,
        buffer_move_requote_threshold_by_regime=market_making.buffer_move_requote_threshold_by_regime,
        tick_size=market_making.tick_size,
        min_quote_price=market_making.min_quote_price,
        max_quote_price=market_making.max_quote_price,
        max_quote_size_usd=market_making.max_quote_size_usd,
        min_quote_size_usd=market_making.min_quote_size_usd,
        quote_edge_scale=market_making.quote_edge_scale,
        estimated_maker_rebate_bps=market_making.estimated_maker_rebate_bps,
        max_inventory_per_outcome_usd=market_making.max_inventory_per_outcome_usd,
        max_inventory_per_lane_usd=market_making.max_inventory_per_lane_usd,
        max_total_exposure_usd=market_making.max_total_exposure_usd,
        max_live_quotes=market_making.max_live_quotes,
        size_uncertainty_shrink_high=market_making.size_uncertainty_shrink_high,
        size_uncertainty_shrink_medium=market_making.size_uncertainty_shrink_medium,
        size_confidence_shrink_medium=market_making.size_confidence_shrink_medium,
        size_confidence_shrink_low=market_making.size_confidence_shrink_low,
        max_spread=runtime_config.risk.max_spread,
    )


def _build_quote_mode_comparison(
    *,
    flexible_report: dict[str, Any],
    strict_report: dict[str, Any],
) -> dict[str, Any]:
    lane_keys = sorted(
        set((flexible_report.get("lane_summary") or {}).keys())
        | set((strict_report.get("lane_summary") or {}).keys())
    )
    comparison = {
        "flexible": {
            "context_count": flexible_report.get("context_count", 0),
            "eligible_context_count": flexible_report.get("eligible_context_count", 0),
            "live_quote_pair_count": flexible_report.get("live_quote_pair_count", 0),
            "quote_mode_counts": flexible_report.get("quote_mode_counts", {}),
            "quote_block_reason_counts": flexible_report.get("quote_block_reason_counts", {}),
            "context_block_reason_counts": flexible_report.get("context_block_reason_counts", {}),
        },
        "strict_two_sided": {
            "context_count": strict_report.get("context_count", 0),
            "eligible_context_count": strict_report.get("eligible_context_count", 0),
            "live_quote_pair_count": strict_report.get("live_quote_pair_count", 0),
            "quote_mode_counts": strict_report.get("quote_mode_counts", {}),
            "quote_block_reason_counts": strict_report.get("quote_block_reason_counts", {}),
            "context_block_reason_counts": strict_report.get("context_block_reason_counts", {}),
        },
        "lane_summary": {},
    }
    for lane_key in lane_keys:
        flexible_lane = (flexible_report.get("lane_summary") or {}).get(lane_key, {})
        strict_lane = (strict_report.get("lane_summary") or {}).get(lane_key, {})
        comparison["lane_summary"][lane_key] = {
            "flexible": {
                "eligible_context_count": flexible_lane.get("eligible_context_count", 0),
                "placed_pair_count": flexible_lane.get("placed_pair_count", 0),
                "updated_pair_count": flexible_lane.get("updated_pair_count", 0),
                "quote_mode_counts": flexible_lane.get("quote_mode_counts", {}),
                "quote_block_reason_counts": flexible_lane.get("quote_block_reason_counts", {}),
                "context_block_reason_counts": flexible_lane.get(
                    "context_block_reason_counts",
                    {},
                ),
            },
            "strict_two_sided": {
                "eligible_context_count": strict_lane.get("eligible_context_count", 0),
                "placed_pair_count": strict_lane.get("placed_pair_count", 0),
                "updated_pair_count": strict_lane.get("updated_pair_count", 0),
                "quote_mode_counts": strict_lane.get("quote_mode_counts", {}),
                "quote_block_reason_counts": strict_lane.get("quote_block_reason_counts", {}),
                "context_block_reason_counts": strict_lane.get(
                    "context_block_reason_counts",
                    {},
                ),
            },
        }
    return comparison


def _price_target_regimes(
    *,
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    forecast_service: ForecastService,
    signal_repo: SignalRepository,
    pricing_service: PricingService,
    probability_model: BucketProbabilityModel | GuardedHybridSelector | None,
    diagnostics: dict[str, Any] | None,
    allowed_regimes: list[str],
    target_markets: list[WeatherMarket],
    force_forecast_refresh: bool,
    persist_signals: bool,
) -> list[MarketSignal]:
    artifact_path = (
        settings.resolved_model_artifact_dir / "guarded_hybrid_selector.pkl"
        if isinstance(probability_model, GuardedHybridSelector)
        else settings.resolved_model_artifact_dir / "bucket_probability_model.pkl"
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
    for market in target_markets:
        if force_forecast_refresh:
            forecast_service.fetch_forecast(market)
        feature_snapshot = forecast_service.compute_features(market)
        signal = pricing_service.price_market(
            market=market,
            feature_snapshot=feature_snapshot,
            probability_model=probability_model,
            risk_limits=risk_limits,
            consensus_shrink=runtime_config.risk.consensus_shrink,
            fee_bps=runtime_config.risk.fees_bps,
            slippage_bps=runtime_config.risk.slippage_bps,
            execution_mode=ExecutionMode.PAPER,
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
        lead_time_hours = signal.feature_snapshot.features.get("lead_time_hours", 0.0)
        regime_key = (
            f"{signal.feature_snapshot.station_code}|"
            f"{BucketProbabilityModel.lead_time_bucket_label(lead_time_hours)}"
        )
        if regime_key not in allowed_regimes:
            continue
        if persist_signals:
            signals.append(signal_repo.save_signal(signal))
        else:
            signals.append(signal)
    return signals


def _load_target_markets(
    *,
    market_repo: MarketRepository,
    runtime_config: RuntimeConfig,
    settings: AppSettings,
    allowed_regimes: list[str],
) -> list[WeatherMarket]:
    allowed_station_codes = {item.split("|", 1)[0] for item in allowed_regimes}
    markets = filter_markets_in_scope(
        market_repo.list_markets_with_rules(active_only=False),
        runtime_config.discovery.target_date,
        settings.default_timezone,
    )
    return [
        market
        for market in markets
        if market.parsed_rules is not None
        and market.parsed_rules.station is not None
        and market.parsed_rules.station.station_code in allowed_station_codes
    ]


def _load_historical_target_signals(
    *,
    signal_repo: SignalRepository,
    allowed_regimes: list[str],
    limit: int,
) -> list[MarketSignal]:
    filtered = [
        signal
        for signal in signal_repo.list_signals(limit=limit)
        if _signal_regime_key(signal) in set(allowed_regimes)
    ]
    return list(sorted(filtered, key=lambda item: item.created_at))


def _signal_regime_key(signal: MarketSignal) -> str:
    lead_time_hours = signal.feature_snapshot.features.get("lead_time_hours", 0.0)
    return (
        f"{signal.feature_snapshot.station_code}|"
        f"{BucketProbabilityModel.lead_time_bucket_label(lead_time_hours)}"
    )


def _should_refresh_forecasts(*, iteration: int, refresh_interval: int) -> bool:
    return refresh_interval > 0 and iteration % refresh_interval == 0
