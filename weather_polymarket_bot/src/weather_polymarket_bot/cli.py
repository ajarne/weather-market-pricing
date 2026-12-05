"""Typer CLI for discovery, training, pricing, paper trading, settlement, and backtests."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import typer

from weather_polymarket_bot.backtesting.simulator import BacktestScenario, BacktestSimulator
from weather_polymarket_bot.config import get_settings, load_runtime_config
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    MarketRepository,
    ObservationRepository,
    SignalRepository,
)
from weather_polymarket_bot.domain.enums import TemperatureUnit
from weather_polymarket_bot.domain.models import OrderBookSnapshot, OrderLevel, OutcomeOrderBook
from weather_polymarket_bot.integrations.polymarket.clob_client import ClobClient
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)
from weather_polymarket_bot.models.risk.limits import RiskLimits
from weather_polymarket_bot.pipelines import (
    audit_edge_pipeline,
    audit_market_data,
    backfill_forecast_history,
    build_training_data,
    compare_calibration_models,
    compare_edge_filters,
    coverage_audit,
    discover_markets,
    evaluate_calibration,
    evaluate_covered_low_confidence_lane,
    evaluate_hybrid_selector,
    evaluate_regime_focus,
    evaluate_tiered_policy,
    execute_trades,
    fetch_forecasts,
    fit_calibration,
    ingest_realized_obs,
    parse_rules,
    plan_bulk_backfill,
    price_markets,
    regime_coverage_audit,
    research_monitor,
    run_market_maker,
    run_primary_lanes_daily,
    run_primary_paper_trading,
    run_rjtt_daily,
    settle_markets,
    sweep_simulation_filters,
    targeted_backfill,
    trust_dashboard,
    validate_market_maker,
    verify_market_execution,
    weak_regime_diagnosis,
)
from weather_polymarket_bot.pipelines.price_markets import _load_model as load_probability_model
from weather_polymarket_bot.services.backtest_service import BacktestService
from weather_polymarket_bot.services.pricing_service import PricingService
from weather_polymarket_bot.services.signal_simulation_service import (
    SignalSimulationService,
)
from weather_polymarket_bot.utils.logging import configure_logging
from weather_polymarket_bot.utils.temperature import observation_temperature_c

app = typer.Typer(no_args_is_help=True, add_completion=False)


def _settings():
    settings = get_settings()
    runtime_config = load_runtime_config()
    configure_logging(settings.log_level)
    init_db(settings)
    return settings, runtime_config


def _parse_iso_date(value: str | None) -> date | None:
    return None if value is None else date.fromisoformat(value)


def _parse_init_hours(value: str) -> list[int]:
    return sorted(
        {
            int(item.strip())
            for item in value.split(",")
            if item.strip()
        }
    )


def _parse_csv_values(value: str | None) -> list[str] | None:
    if value is None:
        return None
    values = [item.strip() for item in value.split(",") if item.strip()]
    return values or None


def _build_risk_limits(runtime_config) -> RiskLimits:
    return RiskLimits(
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


def _build_simulation_service(runtime_config) -> SignalSimulationService:
    return SignalSimulationService(
        hybrid_regimes=runtime_config.simulation.hybrid_regimes,
        hybrid_regime_mode=runtime_config.simulation.hybrid_regime_mode,
        hybrid_small_size_scale=runtime_config.simulation.hybrid_small_size_scale,
        probationary_mode=runtime_config.simulation.probationary_mode,
        probationary_small_size_scale=runtime_config.simulation.probationary_small_size_scale,
        probationary_min_station_rows=runtime_config.simulation.probationary_min_station_rows,
        probationary_min_station_unique_dates=(
            runtime_config.simulation.probationary_min_station_unique_dates
        ),
        probationary_min_regime_rows=runtime_config.simulation.probationary_min_regime_rows,
        probationary_min_regime_unique_dates=(
            runtime_config.simulation.probationary_min_regime_unique_dates
        ),
        covered_low_confidence_regimes=(
            runtime_config.simulation.covered_low_confidence_regimes
        ),
        covered_low_confidence_mode=runtime_config.simulation.covered_low_confidence_mode,
        covered_low_confidence_small_size_scale=(
            runtime_config.simulation.covered_low_confidence_small_size_scale
        ),
        covered_low_confidence_min_station_rows=(
            runtime_config.simulation.covered_low_confidence_min_station_rows
        ),
        covered_low_confidence_min_station_unique_dates=(
            runtime_config.simulation.covered_low_confidence_min_station_unique_dates
        ),
        covered_low_confidence_min_regime_rows=(
            runtime_config.simulation.covered_low_confidence_min_regime_rows
        ),
        covered_low_confidence_min_regime_unique_dates=(
            runtime_config.simulation.covered_low_confidence_min_regime_unique_dates
        ),
        require_calibrated_mode=runtime_config.simulation.require_calibrated_mode,
        allow_fallback_mode=runtime_config.simulation.allow_fallback_mode,
        require_trusted_station=runtime_config.simulation.require_trusted_station,
        require_trusted_regime=runtime_config.simulation.require_trusted_regime,
    )


def _load_backtest_scenarios(settings) -> list[BacktestScenario]:
    scenarios: list[BacktestScenario] = []
    with session_scope(settings) as session:
        market_repo = MarketRepository(session)
        forecast_repo = ForecastRepository(session)
        observation_repo = ObservationRepository(session)
        signal_repo = SignalRepository(session)
        for market in market_repo.list_markets_with_rules():
            if (
                market.parsed_rules is None
                or market.parsed_rules.station is None
                or market.target_date is None
            ):
                continue
            feature_snapshot = forecast_repo.latest_feature_snapshot(market.market_group_id)
            signal = signal_repo.latest_signal(market.market_group_id)
            observation = next(
                (
                    item
                    for item in observation_repo.list_observations(
                        market.parsed_rules.station.station_code
                    )
                    if item.observed_date == market.target_date
                ),
                None,
            )
            if feature_snapshot is None or signal is None or observation is None:
                continue
            books = {}
            for outcome in signal.outcomes:
                ask = outcome.market_ask_probability
                bid = outcome.market_bid_probability
                if ask is None and bid is None:
                    continue
                books[outcome.outcome_label] = OutcomeOrderBook(
                    market_id=outcome.market_id,
                    token_id=outcome.token_id,
                    outcome_label=outcome.outcome_label,
                    asks=[] if ask is None else [OrderLevel(price=ask, size=1_000.0)],
                    bids=[] if bid is None else [OrderLevel(price=bid, size=1_000.0)],
                    timestamp=signal.created_at,
                )
            scenarios.append(
                BacktestScenario(
                    market=market,
                    feature_snapshot=feature_snapshot,
                    orderbook_snapshot=OrderBookSnapshot(
                        market_group_id=market.market_group_id,
                        timestamp=signal.created_at,
                        books=books,
                    ),
                    realized_temperature_c=observation_temperature_c(observation),
                )
            )
    return scenarios


@app.command("discover-markets")
def discover_markets_command() -> None:
    settings, runtime_config = _settings()
    markets = discover_markets.run(settings, runtime_config)
    typer.echo(f"Discovered {len(markets)} grouped weather markets")


@app.command("parse-rules")
def parse_rules_command() -> None:
    settings, runtime_config = _settings()
    markets = parse_rules.run(settings, runtime_config)
    typer.echo(f"Parsed rules for {len(markets)} markets")


@app.command("fetch-forecasts")
def fetch_forecasts_command() -> None:
    settings, runtime_config = _settings()
    forecasts = fetch_forecasts.run(settings, runtime_config)
    typer.echo(f"Fetched {len(forecasts)} forecasts")


@app.command("backfill-forecast-history")
def backfill_forecast_history_command(
    start_date: str | None = typer.Option(None, help="First market date to backfill (YYYY-MM-DD)"),
    end_date: str | None = typer.Option(None, help="Last market date to backfill (YYYY-MM-DD)"),
    lookback_days: int = typer.Option(2, min=0, help="How many UTC days of run history to include"),
    init_hours: str = typer.Option("0,6,12,18", help="Comma-separated UTC model cycle hours"),
    station_codes: str | None = typer.Option(
        None,
        help="Optional comma-separated station code filter",
    ),
    force: bool = typer.Option(
        False,
        help="Refetch snapshots even when an active-source snapshot already exists",
    ),
    resume: bool = typer.Option(
        True,
        "--resume/--no-resume",
        help="Update a checkpoint artifact while backfilling",
    ),
    checkpoint_path: str | None = typer.Option(
        None,
        help="Optional checkpoint JSON path",
    ),
    report_path: str | None = typer.Option(
        None,
        help="Optional backfill report JSON path",
    ),
    progress_every: int = typer.Option(
        25,
        min=1,
        help="Emit progress logs every N requested runs",
    ),
) -> None:
    settings, runtime_config = _settings()
    result = backfill_forecast_history.run(
        settings,
        runtime_config,
        start_date=_parse_iso_date(start_date),
        end_date=_parse_iso_date(end_date),
        lookback_days=lookback_days,
        init_hours=_parse_init_hours(init_hours),
        station_codes=_parse_csv_values(station_codes),
        force=force,
        resume=resume,
        checkpoint_path=checkpoint_path,
        report_path=report_path,
        progress_every=progress_every,
    )
    typer.echo(
        "Backfill summary: "
        f"requested={result.requested_runs} "
        f"fetched={result.fetched_runs} "
        f"skipped_existing={result.skipped_existing_runs} "
        f"failed={result.failed_runs} "
        f"rate_limited_runs={result.rate_limited_runs}"
    )
    typer.echo(f"Stations covered: {result.stations_covered}")
    typer.echo(
        "Target dates covered: "
        f"{[item.isoformat() for item in result.target_dates_covered]}"
    )
    typer.echo(f"Checkpoint: {result.checkpoint_path}")
    typer.echo(f"Report: {result.report_path}")


@app.command("ingest-realized-obs")
def ingest_realized_obs_command(
    start_date: str | None = typer.Option(None, help="First market date to ingest (YYYY-MM-DD)"),
    end_date: str | None = typer.Option(None, help="Last market date to ingest (YYYY-MM-DD)"),
    station_codes: str | None = typer.Option(
        None,
        help="Optional comma-separated station code filter",
    ),
    csv_path: str | None = typer.Option(
        None,
        help="Optional CSV path for manual observation import",
    ),
    station_code: str | None = typer.Option(None, help="Override station_code for CSV imports"),
    timezone_name: str = typer.Option("UTC", help="Station timezone for timestamped CSV imports"),
    unit: str = typer.Option("C", help="Observation unit for CSV imports (C or F)"),
    station_code_column: str = typer.Option("station_code"),
    date_column: str = typer.Option("observed_date"),
    value_column: str = typer.Option("max_temperature"),
    timestamp_column: str | None = typer.Option(
        None,
        help="Timestamp column for raw observation CSVs",
    ),
    timezone_column: str | None = typer.Option(
        None,
        help="Optional timezone column for timestamped CSVs",
    ),
    unit_column: str | None = typer.Option(
        None,
        help="Optional per-row unit column for CSV imports",
    ),
    source_name: str | None = typer.Option(
        "manual_csv",
        help="Default source_name to attach to imported rows",
    ),
    source_name_column: str | None = typer.Option(
        None,
        help="Optional source_name column for CSV imports",
    ),
    source_url: str | None = typer.Option(
        None,
        help="Optional source URL to attach to imported rows",
    ),
    source_url_column: str | None = typer.Option(
        None,
        help="Optional source URL column for CSV imports",
    ),
    confidence: float | None = typer.Option(
        1.0,
        help="Default confidence value for imported rows",
    ),
    confidence_column: str | None = typer.Option(
        None,
        help="Optional confidence column for CSV imports",
    ),
    parsing_status: str | None = typer.Option(
        "manual_import",
        help="Default parsing status for imported rows",
    ),
    parsing_status_column: str | None = typer.Option(
        None,
        help="Optional parsing status column for CSV imports",
    ),
) -> None:
    settings, runtime_config = _settings()
    observations = ingest_realized_obs.run(
        settings,
        runtime_config,
        start_date=_parse_iso_date(start_date),
        end_date=_parse_iso_date(end_date),
        station_codes=_parse_csv_values(station_codes),
        csv_path=csv_path,
        station_code=station_code,
        timezone_name=timezone_name,
        unit=TemperatureUnit(unit.upper()),
        station_code_column=station_code_column,
        date_column=date_column,
        value_column=value_column,
        timestamp_column=timestamp_column,
        timezone_column=timezone_column,
        unit_column=unit_column,
        source_name=source_name,
        source_name_column=source_name_column,
        source_url=source_url,
        source_url_column=source_url_column,
        confidence=confidence,
        confidence_column=confidence_column,
        parsing_status=parsing_status,
        parsing_status_column=parsing_status_column,
    )
    typer.echo(f"Persisted {len(observations)} realized observations")


@app.command("import-realized-obs")
def import_realized_obs_command(
    csv_path: str = typer.Option(..., help="CSV path for bulk realized-observation import"),
    station_code: str | None = typer.Option(None, help="Override station_code for CSV imports"),
    timezone_name: str = typer.Option("UTC", help="Station timezone for timestamped CSV imports"),
    unit: str = typer.Option("C", help="Default observation unit for CSV imports (C or F)"),
    station_code_column: str = typer.Option("station_code"),
    date_column: str = typer.Option("observed_date"),
    value_column: str = typer.Option("max_temperature"),
    timestamp_column: str | None = typer.Option(None),
    timezone_column: str | None = typer.Option(None),
    unit_column: str | None = typer.Option(None),
    source_name: str | None = typer.Option("manual_csv"),
    source_name_column: str | None = typer.Option(None),
    source_url: str | None = typer.Option(None),
    source_url_column: str | None = typer.Option(None),
    confidence: float | None = typer.Option(1.0),
    confidence_column: str | None = typer.Option(None),
    parsing_status: str | None = typer.Option("manual_import"),
    parsing_status_column: str | None = typer.Option(None),
) -> None:
    ingest_realized_obs_command(
        csv_path=csv_path,
        station_code=station_code,
        timezone_name=timezone_name,
        unit=unit,
        station_code_column=station_code_column,
        date_column=date_column,
        value_column=value_column,
        timestamp_column=timestamp_column,
        timezone_column=timezone_column,
        unit_column=unit_column,
        source_name=source_name,
        source_name_column=source_name_column,
        source_url=source_url,
        source_url_column=source_url_column,
        confidence=confidence,
        confidence_column=confidence_column,
        parsing_status=parsing_status,
        parsing_status_column=parsing_status_column,
    )


@app.command("build-training-data")
def build_training_data_command(
    output_path: str = typer.Option("artifacts/training_data.csv", help="CSV output path"),
    include_missing_realized: bool = typer.Option(
        False,
        help="Include rows without finalized realized observations in the CSV output",
    ),
) -> None:
    settings, runtime_config = _settings()
    frame, coverage = build_training_data.run(settings, runtime_config)
    if not include_missing_realized and "realized_max_temperature_c" in frame.columns:
        frame = frame[frame["realized_max_temperature_c"].notna()].copy()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    typer.echo(
        f"Wrote {len(frame)} training rows to {path} "
        f"(joined={coverage['joined_rows']} total_feature_rows={coverage['total_feature_rows']})"
    )
    typer.echo(f"Coverage by station: {coverage['coverage_by_station']}")
    typer.echo(f"Missing realized by station: {coverage['missing_realized_by_station']}")
    typer.echo(f"Rows by lead-time bucket: {coverage['rows_by_lead_time_bucket']}")
    typer.echo(f"Sample rows: {coverage['sample_rows']}")


@app.command("fit-calibration")
def fit_calibration_command(
    artifact_path: str = typer.Option(
        "artifacts/bucket_probability_model.pkl",
        help="Model output path",
    ),
    diagnostics_path: str = typer.Option(
        "artifacts/calibration_diagnostics.json",
        help="Diagnostics JSON output path",
    ),
    model_variant: str = typer.Option(
        BucketProbabilityModel.BASELINE_VARIANT,
        help="Calibration model variant",
    ),
) -> None:
    settings, runtime_config = _settings()
    model, diagnostics = fit_calibration.run(
        settings,
        runtime_config,
        artifact_path=artifact_path,
        diagnostics_path=diagnostics_path,
        model_variant=model_variant,
    )
    if model is None:
        typer.echo("No training data available")
        return
    typer.echo(f"Calibration model saved to {artifact_path}")
    typer.echo(f"Diagnostics saved to {diagnostics_path}")
    typer.echo(f"Model variant: {diagnostics.get('model_variant')}")
    typer.echo(f"Overall diagnostics: {diagnostics.get('overall')}")
    typer.echo(f"Walk-forward overall: {diagnostics.get('walk_forward_overall')}")
    typer.echo(f"By lead-time bucket: {diagnostics.get('by_lead_time_bucket')}")
    typer.echo(
        "Bucket metrics: "
        f"{diagnostics.get('bucket_probability_metrics', {}).get('brier_score')}, "
        f"{diagnostics.get('bucket_probability_metrics', {}).get('log_loss')}"
    )


@app.command("evaluate-calibration")
def evaluate_calibration_command(
    mode: str = typer.Option("walk_forward", help="Evaluation mode: walk_forward or in_sample"),
    report_path: str = typer.Option(
        "artifacts/calibration_walk_forward_report.json",
        help="JSON report output path",
    ),
    predictions_path: str = typer.Option(
        "artifacts/calibration_walk_forward_predictions.csv",
        help="CSV output path for per-row predictions",
    ),
    summary_dir: str = typer.Option(
        "artifacts/calibration_walk_forward_summaries",
        help="Directory for grouped CSV summaries",
    ),
    baseline_report_path: str | None = typer.Option(
        None,
        help="Optional previous walk-forward report JSON for trust comparison",
    ),
    model_variant: str = typer.Option(
        BucketProbabilityModel.BASELINE_VARIANT,
        help="Model variant to use for ad hoc walk-forward evaluation",
    ),
) -> None:
    settings, runtime_config = _settings()
    diagnostics = evaluate_calibration.run(
        settings,
        runtime_config,
        mode=mode,
        report_path=report_path,
        predictions_path=predictions_path,
        summary_dir=summary_dir,
        baseline_report_path=baseline_report_path,
        model_variant=model_variant,
    )
    if not diagnostics:
        typer.echo("No calibration artifact or training data available")
        return
    typer.echo(f"Overall diagnostics: {diagnostics.get('overall')}")
    if mode == "walk_forward":
        typer.echo(f"Trust summary: {diagnostics.get('trust_summary')}")
        typer.echo(f"By lead-time bucket: {diagnostics.get('by_lead_time_bucket')}")
        bucket_metrics = diagnostics.get("overall", {}).get("bucket_probability_metrics", {})
        typer.echo(
            "Bucket metrics: "
            f"{bucket_metrics.get('brier_score')}, "
            f"{bucket_metrics.get('log_loss')}"
        )
        if baseline_report_path is not None:
            typer.echo(f"Trust deltas: {diagnostics.get('baseline_comparison')}")
        typer.echo(f"Report saved to {report_path}")
        typer.echo(f"Predictions saved to {predictions_path}")
    else:
        typer.echo(f"By lead-time bucket: {diagnostics.get('by_lead_time_bucket')}")
        typer.echo(
            "Bucket metrics: "
            f"{diagnostics.get('bucket_probability_metrics', {}).get('brier_score')}, "
            f"{diagnostics.get('bucket_probability_metrics', {}).get('log_loss')}"
        )


@app.command("compare-calibration-models")
def compare_calibration_models_command(
    report_path: str = typer.Option(
        "artifacts/calibration_model_comparison.json",
        help="Comparison report JSON path",
    ),
    summary_dir: str = typer.Option(
        "artifacts/calibration_model_comparison",
        help="Directory for per-variant CSV/JSON outputs",
    ),
    variants: str = typer.Option(
        ",".join(BucketProbabilityModel.supported_model_variants()),
        help="Comma-separated model variants to compare",
    ),
    priority_regimes: str = typer.Option(
        ",".join(
            [
                "KORD|24_48h",
                "KATL|24_48h",
                "KAUS|24_48h",
                "KDAL|24_48h",
            ]
        ),
        help="Comma-separated station|lead regimes to emphasize",
    ),
    guard_stations: str = typer.Option(
        "CYYZ,EDDM",
        help="Comma-separated stations that should not materially degrade",
    ),
) -> None:
    settings, runtime_config = _settings()
    report = compare_calibration_models.run(
        settings,
        runtime_config,
        report_path=report_path,
        summary_dir=summary_dir,
        variants=_parse_csv_values(variants),
        priority_regimes=_parse_csv_values(priority_regimes),
        guard_stations=_parse_csv_values(guard_stations),
    )
    if not report:
        typer.echo("No training data available")
        return
    typer.echo(f"Comparison report saved to {report_path}")
    typer.echo(f"Recommendation: {report.get('recommendation')}")
    typer.echo(f"Priority regime deltas: {report.get('comparison', {}).get('priority_regimes')}")


@app.command("fit-hybrid-selector")
def fit_hybrid_selector_command(
    artifact_path: str = typer.Option(
        "artifacts/guarded_hybrid_selector.pkl",
        help="Hybrid selector artifact output path",
    ),
    report_path: str = typer.Option(
        "artifacts/guarded_hybrid_selector_report.json",
        help="Hybrid selector report output path",
    ),
    summary_dir: str = typer.Option(
        "artifacts/guarded_hybrid_selector",
        help="Directory for hybrid selector CSV outputs",
    ),
    priority_regimes: str = typer.Option(
        ",".join(
            [
                "KORD|24_48h",
                "KATL|24_48h",
                "KAUS|24_48h",
                "KDAL|24_48h",
            ]
        ),
        help="Comma-separated regimes eligible for warm-uplift consideration",
    ),
    guard_stations: str = typer.Option(
        "CYYZ,EDDM",
        help="Comma-separated stations that must stay baseline-protected",
    ),
    min_rmse_improvement_c: float = typer.Option(5.0),
    min_mae_improvement_c: float = typer.Option(5.0),
    min_abs_bias_improvement_c: float = typer.Option(5.0),
    min_validation_rows: int = typer.Option(6),
) -> None:
    settings, runtime_config = _settings()
    report = evaluate_hybrid_selector.run(
        settings,
        runtime_config,
        artifact_path=artifact_path,
        report_path=report_path,
        summary_dir=summary_dir,
        priority_regimes=_parse_csv_values(priority_regimes),
        guard_stations=_parse_csv_values(guard_stations),
        min_rmse_improvement_c=min_rmse_improvement_c,
        min_mae_improvement_c=min_mae_improvement_c,
        min_abs_bias_improvement_c=min_abs_bias_improvement_c,
        min_validation_rows=min_validation_rows,
    )
    if not report:
        typer.echo("No training data available")
        return
    typer.echo(f"Hybrid selector saved to {artifact_path}")
    typer.echo(f"Hybrid selector report saved to {report_path}")
    typer.echo(f"Recommendation: {report.get('recommendation')}")
    typer.echo(f"Eligible regimes: {report.get('selection_summary', {}).get('eligible_regimes')}")


@app.command("evaluate-hybrid-selector")
def evaluate_hybrid_selector_command(
    report_path: str = typer.Option(
        "artifacts/guarded_hybrid_selector_report.json",
        help="Hybrid selector report output path",
    ),
    summary_dir: str = typer.Option(
        "artifacts/guarded_hybrid_selector",
        help="Directory for hybrid selector CSV outputs",
    ),
    priority_regimes: str = typer.Option(
        ",".join(
            [
                "KORD|24_48h",
                "KATL|24_48h",
                "KAUS|24_48h",
                "KDAL|24_48h",
            ]
        ),
        help="Comma-separated regimes eligible for warm-uplift consideration",
    ),
    guard_stations: str = typer.Option(
        "CYYZ,EDDM",
        help="Comma-separated stations that must stay baseline-protected",
    ),
    min_rmse_improvement_c: float = typer.Option(5.0),
    min_mae_improvement_c: float = typer.Option(5.0),
    min_abs_bias_improvement_c: float = typer.Option(5.0),
    min_validation_rows: int = typer.Option(6),
) -> None:
    settings, runtime_config = _settings()
    report = evaluate_hybrid_selector.run(
        settings,
        runtime_config,
        artifact_path=None,
        report_path=report_path,
        summary_dir=summary_dir,
        priority_regimes=_parse_csv_values(priority_regimes),
        guard_stations=_parse_csv_values(guard_stations),
        min_rmse_improvement_c=min_rmse_improvement_c,
        min_mae_improvement_c=min_mae_improvement_c,
        min_abs_bias_improvement_c=min_abs_bias_improvement_c,
        min_validation_rows=min_validation_rows,
    )
    if not report:
        typer.echo("No training data available")
        return
    typer.echo(f"Hybrid selector report saved to {report_path}")
    typer.echo(f"Recommendation: {report.get('recommendation')}")
    typer.echo(f"Eligible regimes: {report.get('selection_summary', {}).get('eligible_regimes')}")


@app.command("calibration-report")
def calibration_report_command(
    report_path: str = typer.Option(
        "artifacts/calibration_walk_forward_report.json",
        help="Walk-forward report JSON path",
    ),
) -> None:
    path = Path(report_path)
    if not path.exists():
        typer.echo(f"Calibration report not found at {path}")
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    typer.echo(f"Overall diagnostics: {payload.get('overall')}")
    typer.echo(f"Trust summary: {payload.get('trust_summary')}")
    typer.echo(
        "Weak stations: "
        f"{payload.get('trust_summary', {}).get('weak_stations', [])[:5]}"
    )


@app.command("coverage-audit")
def coverage_audit_command(
    report_path: str = typer.Option(
        "artifacts/coverage_audit_report.json",
        help="JSON coverage report output path",
    ),
    summary_dir: str = typer.Option(
        "artifacts/coverage_audit_summaries",
        help="Directory for CSV coverage summaries",
    ),
    baseline_report_path: str | None = typer.Option(
        None,
        help="Optional previous coverage report JSON for delta comparison",
    ),
) -> None:
    settings, runtime_config = _settings()
    report = coverage_audit.run(
        settings,
        runtime_config,
        report_path=report_path,
        summary_dir=summary_dir,
        baseline_report_path=baseline_report_path,
    )
    typer.echo(f"Coverage report saved to {report_path}")
    typer.echo(f"Active-source summary: {report.get('overall')}")
    typer.echo(f"Trust progress: {report.get('trust_progress')}")
    if baseline_report_path is not None:
        typer.echo(f"Coverage deltas: {report.get('baseline_comparison')}")


@app.command("regime-coverage-audit")
def regime_coverage_audit_command(
    evaluation_report_path: str | None = typer.Option(
        None,
        help="Walk-forward evaluation report JSON path",
    ),
    report_path: str = typer.Option(
        "artifacts/regime_coverage_report.json",
        help="JSON regime report output path",
    ),
    summary_dir: str = typer.Option(
        "artifacts/regime_coverage_summaries",
        help="Directory for CSV regime summaries",
    ),
    baseline_report_path: str | None = typer.Option(
        None,
        help="Optional previous regime report JSON for comparison",
    ),
    station_codes: str | None = typer.Option(
        None,
        help="Optional comma-separated station code filter",
    ),
) -> None:
    settings, runtime_config = _settings()
    report = regime_coverage_audit.run(
        settings,
        runtime_config,
        evaluation_report_path=evaluation_report_path,
        report_path=report_path,
        summary_dir=summary_dir,
        baseline_report_path=baseline_report_path,
        station_codes=_parse_csv_values(station_codes),
    )
    typer.echo(f"Regime report saved to {report_path}")
    typer.echo(f"Regime summary: {report.get('summary')}")
    typer.echo(f"Trusted regimes: {report.get('trusted_regimes')[:5]}")
    typer.echo(f"Closest to trusted: {report.get('closest_to_trusted')[:5]}")
    typer.echo(f"Quality-limited regimes: {report.get('quality_limited_regimes')[:5]}")
    if baseline_report_path is not None:
        typer.echo(f"Trust comparison: {report.get('baseline_comparison')}")


@app.command("targeted-backfill")
def targeted_backfill_command(
    station_codes: str = typer.Option(
        ...,
        help="Comma-separated station codes to backfill",
    ),
    start_date: str = typer.Option(..., help="First market date to backfill (YYYY-MM-DD)"),
    end_date: str = typer.Option(..., help="Last market date to backfill (YYYY-MM-DD)"),
    lookback_days: int = typer.Option(2, min=0, help="How many UTC days of run history to include"),
    init_hours: str = typer.Option("0,6,12,18", help="Comma-separated UTC model cycle hours"),
    with_observations: bool = typer.Option(
        True,
        "--with-observations/--no-observations",
        help="Fetch realized observations for the same station/date window",
    ),
    rebuild_training: bool = typer.Option(
        True,
        "--rebuild-training/--no-rebuild-training",
        help="Rebuild training rows after the targeted backfill",
    ),
    training_output_path: str | None = typer.Option(
        None,
        help="Optional CSV path for rebuilt training data",
    ),
    checkpoint_path: str | None = typer.Option(
        None,
        help="Optional checkpoint JSON path for forecast-history backfill",
    ),
    report_path: str | None = typer.Option(
        None,
        help="Optional forecast-history backfill report JSON path",
    ),
    progress_every: int = typer.Option(
        25,
        min=1,
        help="Emit progress logs every N requested runs",
    ),
    batch_days: int = typer.Option(
        1,
        min=0,
        help="Optional date window size for independent sub-batches; 0 disables splitting",
    ),
    station_batch_size: int = typer.Option(
        1,
        min=0,
        help="Optional number of stations per sub-batch; 0 disables splitting",
    ),
    continue_on_error: bool = typer.Option(
        True,
        "--continue-on-error/--fail-fast",
        help="Continue remaining sub-batches after a partial batch failure",
    ),
    checkpoint_dir: str | None = typer.Option(
        None,
        help="Optional directory for per-batch checkpoint JSON files",
    ),
    report_dir: str | None = typer.Option(
        None,
        help="Optional directory for per-batch backfill report JSON files",
    ),
    aggregate_report_path: str | None = typer.Option(
        None,
        help="Optional JSON path for the aggregated targeted-backfill report",
    ),
    forecast_model: str | None = typer.Option(
        None,
        "--forecast-model",
        help="Override forecast model (e.g. 'gfs_seamless' for GFS historical backfill)",
    ),
    api_base_url: str | None = typer.Option(
        None,
        "--api-base-url",
        help="Override Open-Meteo base URL (e.g. 'https://previous-runs-api.open-meteo.com/v1/gfs')",
    ),
) -> None:
    settings, runtime_config = _settings()
    if forecast_model:
        settings.open_meteo_model = forecast_model
        typer.echo(f"Overriding forecast model: {forecast_model}")
    if api_base_url:
        settings.open_meteo_base_url = api_base_url
        typer.echo(f"Overriding API base URL: {api_base_url}")
    parsed_station_codes = _parse_csv_values(station_codes) or []
    report = targeted_backfill.run(
        settings,
        runtime_config,
        station_codes=parsed_station_codes,
        start_date=_parse_iso_date(start_date),
        end_date=_parse_iso_date(end_date),
        lookback_days=lookback_days,
        init_hours=_parse_init_hours(init_hours),
        with_observations=with_observations,
        rebuild_training=rebuild_training,
        training_output_path=training_output_path,
        checkpoint_path=checkpoint_path,
        report_path=report_path,
        progress_every=progress_every,
        batch_days=batch_days,
        station_batch_size=station_batch_size,
        continue_on_error=continue_on_error,
        checkpoint_dir=checkpoint_dir,
        report_dir=report_dir,
        aggregate_report_path=aggregate_report_path,
    )
    typer.echo(
        "Targeted backfill summary: "
        f"requested={report.get('total_requested_runs', 0)} "
        f"fetched={report.get('total_fetched_runs', 0)} "
        f"skipped_existing={report.get('total_skipped_existing_runs', 0)} "
        f"failed={report.get('total_failed_runs', 0)} "
        f"rate_limited_runs={report.get('total_rate_limited_runs', 0)}"
    )
    typer.echo(
        "Targeted backfill batches: "
        f"{report.get('batch_count', 0)} "
        f"(windows={report.get('window_count', 0)} "
        f"station_batches={report.get('station_batch_count', 0)})"
    )
    typer.echo(f"Stations covered: {report.get('stations_covered', [])}")
    typer.echo(f"Target dates covered: {report.get('target_dates_covered', [])}")
    if rebuild_training and isinstance(report.get("training_rebuild"), dict):
        training_rebuild = report["training_rebuild"]
        coverage = training_rebuild.get("coverage", {})
        typer.echo(
            "Training rebuild summary: "
            f"joined={coverage.get('joined_rows')} "
            f"total_feature_rows={coverage.get('total_feature_rows')}"
        )
        if training_rebuild.get("output_path"):
            typer.echo(f"Training CSV: {training_rebuild.get('output_path')}")
    if aggregate_report_path is not None:
        typer.echo(f"Aggregate report: {aggregate_report_path}")


@app.command("weak-regime-diagnosis")
def weak_regime_diagnosis_command(
    evaluation_report_path: str | None = typer.Option(
        None,
        help="Walk-forward evaluation report JSON path",
    ),
    predictions_path: str | None = typer.Option(
        None,
        help="Walk-forward predictions CSV path",
    ),
    report_path: str = typer.Option(
        "artifacts/weak_regime_diagnosis_report.json",
        help="JSON weak-regime report output path",
    ),
    summary_dir: str = typer.Option(
        "artifacts/weak_regime_diagnosis_summaries",
        help="Directory for CSV weak-regime summaries",
    ),
    station_codes: str | None = typer.Option(
        None,
        help="Optional comma-separated station code filter",
    ),
) -> None:
    settings, runtime_config = _settings()
    report = weak_regime_diagnosis.run(
        settings,
        runtime_config,
        evaluation_report_path=evaluation_report_path,
        predictions_path=predictions_path,
        report_path=report_path,
        summary_dir=summary_dir,
        station_codes=_parse_csv_values(station_codes),
    )
    typer.echo(f"Weak-regime diagnosis report saved to {report_path}")
    typer.echo(f"Summary: {report.get('summary')}")
    typer.echo(
        "Likely data-only regimes: "
        f"{report.get('likely_data_only_regimes', [])[:5]}"
    )
    typer.echo(
        "Model-change regimes: "
        f"{report.get('unlikely_without_model_changes', [])[:5]}"
    )


@app.command("price-live")
def price_live_command() -> None:
    settings, runtime_config = _settings()
    signals = price_markets.run(settings, runtime_config)
    typer.echo(f"Generated {len(signals)} pricing signals")


@app.command("paper-trade")
def paper_trade_command(
    iterations: int = typer.Option(1, min=1),
    sleep_seconds: float = typer.Option(0.0, min=0.0),
    report_path: str = typer.Option(
        "artifacts/paper_trade_report.json",
        help="Simulation report JSON path",
    ),
    decisions_path: str = typer.Option(
        "artifacts/paper_trade_decisions.csv",
        help="Simulation decision CSV path",
    ),
    hybrid_regime_mode: str | None = typer.Option(
        None,
        help="Override hybrid regime handling: monitor_only or small_size",
    ),
    hybrid_small_size_scale: float | None = typer.Option(
        None,
        min=0.0,
        max=1.0,
        help="Override simulated size multiplier for hybrid small-size mode",
    ),
    probationary_mode: str | None = typer.Option(
        None,
        help="Override probationary handling: monitor_only or small_size",
    ),
    probationary_small_size_scale: float | None = typer.Option(
        None,
        min=0.0,
        max=1.0,
        help="Override simulated size multiplier for probationary small-size mode",
    ),
    covered_low_confidence_mode: str | None = typer.Option(
        None,
        help="Override covered low-confidence handling: monitor_only or small_size",
    ),
    covered_low_confidence_small_size_scale: float | None = typer.Option(
        None,
        min=0.0,
        max=1.0,
        help="Override simulated size multiplier for covered low-confidence mode",
    ),
) -> None:
    settings, runtime_config = _settings()
    if hybrid_regime_mode is not None:
        runtime_config.simulation.hybrid_regime_mode = hybrid_regime_mode
    if hybrid_small_size_scale is not None:
        runtime_config.simulation.hybrid_small_size_scale = hybrid_small_size_scale
    if probationary_mode is not None:
        runtime_config.simulation.probationary_mode = probationary_mode
    if probationary_small_size_scale is not None:
        runtime_config.simulation.probationary_small_size_scale = (
            probationary_small_size_scale
        )
    if covered_low_confidence_mode is not None:
        runtime_config.simulation.covered_low_confidence_mode = (
            covered_low_confidence_mode
        )
    if covered_low_confidence_small_size_scale is not None:
        runtime_config.simulation.covered_low_confidence_small_size_scale = (
            covered_low_confidence_small_size_scale
        )
    audits = execute_trades.run(
        settings,
        runtime_config,
        iterations=iterations,
        sleep_seconds=sleep_seconds,
        report_path=report_path,
        decisions_path=decisions_path,
    )
    typer.echo(f"Recorded {len(audits)} simulated trades")
    typer.echo(f"Simulation report: {report_path}")
    typer.echo(f"Decision log: {decisions_path}")


@app.command("settle")
def settle_command() -> None:
    settings, runtime_config = _settings()
    results = settle_markets.run(settings, runtime_config)
    typer.echo(f"Computed settlement labels for {len(results)} markets")


@app.command("backtest")
def backtest_command(
    report_path: str = typer.Option(
        "artifacts/backtest_report.json",
        help="Backtest report JSON path",
    ),
    decisions_path: str = typer.Option(
        "artifacts/backtest_decisions.csv",
        help="Backtest decision CSV path",
    ),
    hybrid_regime_mode: str | None = typer.Option(
        None,
        help="Override hybrid regime handling: monitor_only or small_size",
    ),
    hybrid_small_size_scale: float | None = typer.Option(
        None,
        min=0.0,
        max=1.0,
        help="Override simulated size multiplier for hybrid small-size mode",
    ),
    probationary_mode: str | None = typer.Option(
        None,
        help="Override probationary handling: monitor_only or small_size",
    ),
    probationary_small_size_scale: float | None = typer.Option(
        None,
        min=0.0,
        max=1.0,
        help="Override simulated size multiplier for probationary small-size mode",
    ),
    covered_low_confidence_mode: str | None = typer.Option(
        None,
        help="Override covered low-confidence handling: monitor_only or small_size",
    ),
    covered_low_confidence_small_size_scale: float | None = typer.Option(
        None,
        min=0.0,
        max=1.0,
        help="Override simulated size multiplier for covered low-confidence mode",
    ),
) -> None:
    settings, runtime_config = _settings()
    init_db(settings)
    scenarios = _load_backtest_scenarios(settings)
    probability_model, _ = load_probability_model(settings)
    if hybrid_regime_mode is not None:
        runtime_config.simulation.hybrid_regime_mode = hybrid_regime_mode
    if hybrid_small_size_scale is not None:
        runtime_config.simulation.hybrid_small_size_scale = hybrid_small_size_scale
    if probationary_mode is not None:
        runtime_config.simulation.probationary_mode = probationary_mode
    if probationary_small_size_scale is not None:
        runtime_config.simulation.probationary_small_size_scale = (
            probationary_small_size_scale
        )
    if covered_low_confidence_mode is not None:
        runtime_config.simulation.covered_low_confidence_mode = (
            covered_low_confidence_mode
        )
    if covered_low_confidence_small_size_scale is not None:
        runtime_config.simulation.covered_low_confidence_small_size_scale = (
            covered_low_confidence_small_size_scale
        )
    pricing_service = PricingService(clob_client=ClobClient(settings))
    result = BacktestService(BacktestSimulator(pricing_service)).run(
        scenarios=scenarios,
        probability_model=probability_model,
        risk_limits=_build_risk_limits(runtime_config),
        consensus_shrink=runtime_config.risk.consensus_shrink,
        fee_bps=runtime_config.risk.fees_bps,
        slippage_bps=runtime_config.risk.slippage_bps,
        simulation_service=_build_simulation_service(runtime_config),
    )
    report_payload = result.model_dump(mode="json")
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    simulation_service = SignalSimulationService(
        hybrid_regimes=runtime_config.simulation.hybrid_regimes,
        hybrid_regime_mode=runtime_config.simulation.hybrid_regime_mode,
        hybrid_small_size_scale=runtime_config.simulation.hybrid_small_size_scale,
        probationary_mode=runtime_config.simulation.probationary_mode,
        probationary_small_size_scale=runtime_config.simulation.probationary_small_size_scale,
        probationary_min_station_rows=runtime_config.simulation.probationary_min_station_rows,
        probationary_min_station_unique_dates=(
            runtime_config.simulation.probationary_min_station_unique_dates
        ),
        probationary_min_regime_rows=runtime_config.simulation.probationary_min_regime_rows,
        probationary_min_regime_unique_dates=(
            runtime_config.simulation.probationary_min_regime_unique_dates
        ),
        covered_low_confidence_regimes=(
            runtime_config.simulation.covered_low_confidence_regimes
        ),
        covered_low_confidence_mode=runtime_config.simulation.covered_low_confidence_mode,
        covered_low_confidence_small_size_scale=(
            runtime_config.simulation.covered_low_confidence_small_size_scale
        ),
        covered_low_confidence_min_station_rows=(
            runtime_config.simulation.covered_low_confidence_min_station_rows
        ),
        covered_low_confidence_min_station_unique_dates=(
            runtime_config.simulation.covered_low_confidence_min_station_unique_dates
        ),
        covered_low_confidence_min_regime_rows=(
            runtime_config.simulation.covered_low_confidence_min_regime_rows
        ),
        covered_low_confidence_min_regime_unique_dates=(
            runtime_config.simulation.covered_low_confidence_min_regime_unique_dates
        ),
        require_calibrated_mode=runtime_config.simulation.require_calibrated_mode,
        allow_fallback_mode=runtime_config.simulation.allow_fallback_mode,
        require_trusted_station=runtime_config.simulation.require_trusted_station,
        require_trusted_regime=runtime_config.simulation.require_trusted_regime,
    )
    simulation_service.write_artifacts(
        decisions=list(result.metadata.get("simulation_decisions", [])),
        report=report_payload,
        report_path=report_path,
        decisions_path=decisions_path,
    )
    typer.echo(f"Backtest report: {report_path}")
    typer.echo(f"Backtest decisions: {decisions_path}")
    typer.echo(json.dumps(report_payload, indent=2))


@app.command("sweep-simulation-filters")
def sweep_simulation_filters_command(
    report_path: str = typer.Option(
        "artifacts/simulation_filter_sweep_report.json",
        help="Sensitivity report JSON path",
    ),
    summary_csv_path: str = typer.Option(
        "artifacts/simulation_filter_sweep_summary.csv",
        help="Flattened per-configuration summary CSV path",
    ),
    decisions_csv_path: str = typer.Option(
        "artifacts/simulation_filter_sweep_trusted_decisions.csv",
        help="Trusted-regime decision CSV path",
    ),
) -> None:
    settings, runtime_config = _settings()
    scenarios = _load_backtest_scenarios(settings)
    pricing_service = PricingService(clob_client=ClobClient(settings))
    report = sweep_simulation_filters.run(
        settings,
        runtime_config,
        scenarios=scenarios,
        pricing_service=pricing_service,
        report_path=report_path,
        summary_csv_path=summary_csv_path,
        decisions_csv_path=decisions_csv_path,
    )
    typer.echo(f"Sweep report: {report_path}")
    typer.echo(f"Sweep summary CSV: {summary_csv_path}")
    typer.echo(f"Sweep trusted decisions CSV: {decisions_csv_path}")
    typer.echo(f"Recommendation: {report.get('recommendation')}")


@app.command("compare-edge-filters")
def compare_edge_filters_command(
    report_path: str = typer.Option(
        "artifacts/edge_policy_comparison_report.json",
        help="Trusted-regime edge-policy comparison JSON path",
    ),
    summary_csv_path: str = typer.Option(
        "artifacts/edge_policy_comparison_summary.csv",
        help="Per-policy summary CSV path",
    ),
    decisions_csv_path: str = typer.Option(
        "artifacts/edge_policy_comparison_decisions.csv",
        help="Trusted-regime comparison decisions CSV path",
    ),
) -> None:
    settings, runtime_config = _settings()
    scenarios = _load_backtest_scenarios(settings)
    pricing_service = PricingService(clob_client=ClobClient(settings))
    report = compare_edge_filters.run(
        settings,
        runtime_config,
        scenarios=scenarios,
        pricing_service=pricing_service,
        report_path=report_path,
        summary_csv_path=summary_csv_path,
        decisions_csv_path=decisions_csv_path,
    )
    typer.echo(f"Edge-policy comparison report: {report_path}")
    typer.echo(f"Edge-policy comparison summary CSV: {summary_csv_path}")
    typer.echo(f"Edge-policy comparison decisions CSV: {decisions_csv_path}")
    typer.echo(f"Recommendation: {report.get('recommendation')}")


@app.command("audit-market-data")
def audit_market_data_command(
    report_path: str = typer.Option(
        "artifacts/market_data_audit_report.json",
        help="Trusted-regime market-data audit report JSON path",
    ),
    summary_dir: str = typer.Option(
        "artifacts/market_data_audit",
        help="Directory for market-data audit CSV outputs",
    ),
    outcomes_csv_path: str = typer.Option(
        "artifacts/market_data_audit_trusted_outcomes.csv",
        help="Trusted-regime outcome CSV path",
    ),
    trusted_only: bool = typer.Option(
        True,
        "--trusted-only/--all-regimes",
        help="Limit the audit to trusted regimes only",
    ),
    stale_after_seconds: float = typer.Option(
        300.0,
        min=0.0,
        help="Mark order books older than this age as stale in the audit",
    ),
) -> None:
    settings, runtime_config = _settings()
    report = audit_market_data.run(
        settings,
        runtime_config,
        report_path=report_path,
        summary_dir=summary_dir,
        outcomes_csv_path=outcomes_csv_path,
        trusted_only=trusted_only,
        stale_after_seconds=stale_after_seconds,
    )
    typer.echo(f"Market-data audit report: {report_path}")
    typer.echo(f"Market-data audit summary dir: {summary_dir}")
    typer.echo(f"Market-data audit outcomes CSV: {outcomes_csv_path}")
    typer.echo(f"Overall: {report.get('overall')}")
    typer.echo(f"Bottlenecks: {report.get('bottleneck_counts')}")
    typer.echo(f"Fetch status counts: {report.get('fetch_status_counts')}")


@app.command("verify-market-execution")
def verify_market_execution_command(
    report_path: str = typer.Option(
        "artifacts/market_execution_verification_report.json",
        help="Manual market/execution verification JSON path",
    ),
    outcomes_csv_path: str = typer.Option(
        "artifacts/market_execution_verification_outcomes.csv",
        help="Manual market/execution verification CSV path",
    ),
    markdown_path: str = typer.Option(
        "artifacts/market_execution_verification_sample.md",
        help="Human-readable markdown sample path",
    ),
    trusted_market_limit: int = typer.Option(
        1,
        min=0,
        help="How many trusted scope markets to verify",
    ),
    reference_open_market_limit: int = typer.Option(
        2,
        min=0,
        help="How many fresh open reference markets to include",
    ),
    sample_outcomes_per_market: int = typer.Option(
        4,
        min=1,
        help="How many bucket outcomes to sample per selected market",
    ),
    refresh_markets: bool = typer.Option(
        True,
        "--refresh-markets/--no-refresh-markets",
        help="Refresh market discovery before verification",
    ),
) -> None:
    settings, runtime_config = _settings()
    report = verify_market_execution.run(
        settings,
        runtime_config,
        report_path=report_path,
        outcomes_csv_path=outcomes_csv_path,
        markdown_path=markdown_path,
        trusted_market_limit=trusted_market_limit,
        reference_open_market_limit=reference_open_market_limit,
        sample_outcomes_per_market=sample_outcomes_per_market,
        refresh_markets=refresh_markets,
    )
    typer.echo(f"Market execution verification report: {report_path}")
    typer.echo(f"Market execution verification CSV: {outcomes_csv_path}")
    typer.echo(f"Market execution verification sample: {markdown_path}")
    typer.echo(f"Overall: {report.get('overall')}")
    typer.echo(f"Decision bottlenecks: {report.get('decision_bottleneck_counts')}")


@app.command("audit-edge-pipeline")
def audit_edge_pipeline_command(
    report_path: str = typer.Option(
        "artifacts/edge_pipeline_audit_report.json",
        help="Deep edge-pipeline audit JSON path",
    ),
    outcomes_csv_path: str = typer.Option(
        "artifacts/edge_pipeline_audit_outcomes.csv",
        help="Deep edge-pipeline audit per-outcome CSV path",
    ),
    market_summary_csv_path: str = typer.Option(
        "artifacts/edge_pipeline_audit_markets.csv",
        help="Deep edge-pipeline audit per-market CSV path",
    ),
    markdown_path: str = typer.Option(
        "artifacts/edge_pipeline_audit_sample.md",
        help="Human-readable deep edge-pipeline sample markdown path",
    ),
    sample_market_limit: int = typer.Option(
        5,
        min=1,
        help="How many fresh current markets to sample",
    ),
    sample_outcomes_per_market: int = typer.Option(
        4,
        min=1,
        help="How many outcomes to sample per selected market",
    ),
    refresh_markets: bool = typer.Option(
        True,
        "--refresh-markets/--no-refresh-markets",
        help="Refresh market discovery before the audit",
    ),
) -> None:
    settings, runtime_config = _settings()
    report = audit_edge_pipeline.run(
        settings,
        runtime_config,
        report_path=report_path,
        outcomes_csv_path=outcomes_csv_path,
        markdown_path=markdown_path,
        market_summary_csv_path=market_summary_csv_path,
        sample_market_limit=sample_market_limit,
        sample_outcomes_per_market=sample_outcomes_per_market,
        refresh_markets=refresh_markets,
    )
    typer.echo(f"Edge pipeline audit report: {report_path}")
    typer.echo(f"Edge pipeline audit outcomes: {outcomes_csv_path}")
    typer.echo(f"Edge pipeline audit market summary: {market_summary_csv_path}")
    typer.echo(f"Edge pipeline audit sample: {markdown_path}")
    typer.echo(f"Overall: {report.get('overall')}")
    typer.echo(f"Current scope: {report.get('current_scope')}")
    typer.echo(f"Root causes: {report.get('root_cause_counts')}")


@app.command("research-monitor")
def research_monitor_command(
    report_path: str = typer.Option(
        "artifacts/research_monitor/latest_report.json",
        help="Daily monitoring report JSON path",
    ),
    latest_outcomes_path: str = typer.Option(
        "artifacts/research_monitor/latest_outcomes.csv",
        help="Latest monitoring snapshot CSV path",
    ),
    history_path: str = typer.Option(
        "artifacts/research_monitor/liquidity_history.csv",
        help="Appended monitoring history CSV path",
    ),
    history_summary_path: str = typer.Option(
        "artifacts/research_monitor/history_summary.json",
        help="Cumulative monitoring history summary JSON path",
    ),
    refresh_markets: bool = typer.Option(
        True,
        "--refresh-markets/--no-refresh-markets",
        help="Refresh market discovery before monitoring",
    ),
) -> None:
    settings, runtime_config = _settings()
    report = research_monitor.run(
        settings,
        runtime_config,
        report_path=report_path,
        latest_outcomes_path=latest_outcomes_path,
        history_path=history_path,
        history_summary_path=history_summary_path,
        refresh_markets=refresh_markets,
    )
    typer.echo(f"Research monitor report: {report_path}")
    typer.echo(f"Research monitor latest outcomes: {latest_outcomes_path}")
    typer.echo(f"Research monitor history: {history_path}")
    typer.echo(f"Research monitor history summary: {history_summary_path}")
    typer.echo(f"Overall: {report.get('overall')}")
    typer.echo(f"Trusted: {report.get('trusted')}")


@app.command("evaluate-tiered-policy")
def evaluate_tiered_policy_command(
    report_path: str = typer.Option(
        "artifacts/tiered_policy_report.json",
        help="Tiered-policy comparison report JSON path",
    ),
    comparison_csv_path: str = typer.Option(
        "artifacts/tiered_policy_comparison.csv",
        help="Per-outcome trusted-only vs tiered comparison CSV path",
    ),
    positive_ev_csv_path: str = typer.Option(
        "artifacts/tiered_policy_positive_ev_blocked.csv",
        help="Positive-EV trust-blocked opportunities CSV path",
    ),
    timing_csv_path: str = typer.Option(
        "artifacts/tiered_policy_timing.csv",
        help="Per-market timing analysis CSV path",
    ),
    timing_history_path: str = typer.Option(
        "artifacts/tiered_policy_timing_history.csv",
        help="Appended timing snapshot history CSV path",
    ),
    tiered_decisions_csv_path: str = typer.Option(
        "artifacts/tiered_policy_decisions.csv",
        help="Tiered-policy decision CSV path",
    ),
    refresh_markets: bool = typer.Option(
        True,
        "--refresh-markets/--no-refresh-markets",
        help="Refresh market discovery before evaluation",
    ),
    tiered_hybrid_mode: str = typer.Option(
        "small_size",
        help="Hybrid warm-regime handling under the tiered policy",
    ),
    tiered_probationary_mode: str = typer.Option(
        "small_size",
        help="General probationary handling under the tiered policy",
    ),
) -> None:
    settings, runtime_config = _settings()
    report = evaluate_tiered_policy.run(
        settings,
        runtime_config,
        report_path=report_path,
        comparison_csv_path=comparison_csv_path,
        positive_ev_csv_path=positive_ev_csv_path,
        timing_csv_path=timing_csv_path,
        timing_history_path=timing_history_path,
        tiered_decisions_csv_path=tiered_decisions_csv_path,
        refresh_markets=refresh_markets,
        tiered_hybrid_mode=tiered_hybrid_mode,
        tiered_probationary_mode=tiered_probationary_mode,
    )
    typer.echo(f"Tiered-policy report: {report_path}")
    typer.echo(f"Comparison CSV: {comparison_csv_path}")
    typer.echo(f"Positive-EV blocked CSV: {positive_ev_csv_path}")
    typer.echo(f"Timing CSV: {timing_csv_path}")
    typer.echo(f"Timing history CSV: {timing_history_path}")
    typer.echo(f"Tiered decisions CSV: {tiered_decisions_csv_path}")
    typer.echo(f"Live comparison: {report.get('live_comparison')}")
    typer.echo(f"Timing analysis: {report.get('timing_analysis')}")


@app.command("evaluate-covered-low-confidence-lane")
def evaluate_covered_low_confidence_lane_command(
    report_path: str = typer.Option(
        "artifacts/covered_low_confidence_report.json",
        help="Focused covered-low-confidence report JSON path",
    ),
    comparison_csv_path: str = typer.Option(
        "artifacts/covered_low_confidence_comparison.csv",
        help="Per-outcome policy comparison CSV path",
    ),
    focused_candidates_csv_path: str = typer.Option(
        "artifacts/covered_low_confidence_candidates.csv",
        help="Focused LTAC/RJTT candidate CSV path",
    ),
    timing_csv_path: str = typer.Option(
        "artifacts/covered_low_confidence_timing.csv",
        help="Focused LTAC/RJTT timing CSV path",
    ),
    timing_history_path: str = typer.Option(
        "artifacts/covered_low_confidence_timing_history.csv",
        help="Focused LTAC/RJTT timing history CSV path",
    ),
    refresh_markets: bool = typer.Option(
        True,
        "--refresh-markets/--no-refresh-markets",
        help="Refresh market discovery before evaluation",
    ),
    focus_regimes: str | None = typer.Option(
        None,
        help="Optional comma-separated focus regime override",
    ),
) -> None:
    settings, runtime_config = _settings()
    report = evaluate_covered_low_confidence_lane.run(
        settings,
        runtime_config,
        report_path=report_path,
        comparison_csv_path=comparison_csv_path,
        focused_candidates_csv_path=focused_candidates_csv_path,
        timing_csv_path=timing_csv_path,
        timing_history_path=timing_history_path,
        refresh_markets=refresh_markets,
        focus_regimes=_parse_csv_values(focus_regimes),
    )
    typer.echo(f"Covered low-confidence report: {report_path}")
    typer.echo(f"Comparison CSV: {comparison_csv_path}")
    typer.echo(f"Focused candidates CSV: {focused_candidates_csv_path}")
    typer.echo(f"Timing CSV: {timing_csv_path}")
    typer.echo(f"Timing history CSV: {timing_history_path}")
    typer.echo(f"Live comparison: {report.get('live_comparison')}")
    typer.echo(f"Focus regime summary: {report.get('focus_regime_summary')}")


@app.command("evaluate-regime-focus")
def evaluate_regime_focus_command(
    report_path: str = typer.Option(
        "artifacts/rjtt_focus_report.json",
        help="Focused regime report JSON path",
    ),
    decisions_csv_path: str = typer.Option(
        "artifacts/rjtt_focus_decisions.csv",
        help="Focused regime decision CSV path",
    ),
    timing_csv_path: str = typer.Option(
        "artifacts/rjtt_focus_timing.csv",
        help="Focused regime timing CSV path",
    ),
    timing_history_path: str = typer.Option(
        "artifacts/rjtt_focus_timing_history.csv",
        help="Focused regime timing history CSV path",
    ),
    opportunity_history_path: str = typer.Option(
        "artifacts/rjtt_focus_opportunity_history.csv",
        help="Focused regime opportunity history CSV path",
    ),
    monitor_report_path: str = typer.Option(
        "artifacts/rjtt_focus_monitor_report.json",
        help="Focused regime monitoring report JSON path",
    ),
    monitor_latest_outcomes_path: str = typer.Option(
        "artifacts/rjtt_focus_monitor_outcomes.csv",
        help="Focused regime monitoring latest outcomes CSV path",
    ),
    monitor_history_path: str = typer.Option(
        "artifacts/rjtt_focus_monitor_history.csv",
        help="Focused regime monitoring history CSV path",
    ),
    monitor_history_summary_path: str = typer.Option(
        "artifacts/rjtt_focus_monitor_history_summary.json",
        help="Focused regime monitoring history summary JSON path",
    ),
    focus_regime: str = typer.Option(
        "RJTT|24_48h",
        help="Focus regime key",
    ),
    monitor_regimes: str = typer.Option(
        "LTAC|12_24h",
        help="Comma-separated monitor-only regime keys",
    ),
    regime_report_path: str = typer.Option(
        "artifacts/ltac_rjtt_regime_report.json",
        help="Existing regime coverage report path",
    ),
    historical_focus_report_path: str = typer.Option(
        "artifacts/ltac_rjtt_focus_report.json",
        help="Existing focused LTAC/RJTT comparison report path",
    ),
    refresh_markets: bool = typer.Option(
        True,
        "--refresh-markets/--no-refresh-markets",
        help="Refresh market discovery before evaluation",
    ),
) -> None:
    settings, runtime_config = _settings()
    report = evaluate_regime_focus.run(
        settings,
        runtime_config,
        report_path=report_path,
        decisions_csv_path=decisions_csv_path,
        timing_csv_path=timing_csv_path,
        timing_history_path=timing_history_path,
        opportunity_history_path=opportunity_history_path,
        monitor_report_path=monitor_report_path,
        monitor_latest_outcomes_path=monitor_latest_outcomes_path,
        monitor_history_path=monitor_history_path,
        monitor_history_summary_path=monitor_history_summary_path,
        focus_regime=focus_regime,
        monitor_regimes=_parse_csv_values(monitor_regimes),
        regime_report_path=regime_report_path,
        historical_focus_report_path=historical_focus_report_path,
        refresh_markets=refresh_markets,
    )
    typer.echo(f"Focused regime report: {report_path}")
    typer.echo(f"Focused regime decisions CSV: {decisions_csv_path}")
    typer.echo(f"Focused regime timing CSV: {timing_csv_path}")
    typer.echo(f"Focused regime timing history CSV: {timing_history_path}")
    typer.echo(f"Focused regime opportunity history CSV: {opportunity_history_path}")
    typer.echo(f"Focus regime summary: {report.get('focus_regime_current')}")


@app.command("run-rjtt-daily")
def run_rjtt_daily_command(
    report_dir: str = typer.Option(
        "artifacts/rjtt_daily",
        help="Output directory for RJTT-focused daily artifacts",
    ),
    focus_regime: str = typer.Option(
        "RJTT|24_48h",
        help="Trusted focus regime to evaluate",
    ),
    monitor_regimes: str = typer.Option(
        "LTAC|12_24h",
        help="Comma-separated monitor-only regimes to keep visible",
    ),
    regime_report_path: str = typer.Option(
        "artifacts/ltac_rjtt_regime_report.json",
        help="Existing regime coverage report path",
    ),
    historical_focus_report_path: str = typer.Option(
        "artifacts/ltac_rjtt_focus_report.json",
        help="Existing historical LTAC/RJTT report path",
    ),
    refresh_markets: bool = typer.Option(
        True,
        "--refresh-markets/--no-refresh-markets",
        help="Refresh market discovery before the RJTT daily workflow",
    ),
    signal_history_limit: int = typer.Option(
        5000,
        min=1,
        help="Maximum stored signals to scan for RJTT timing/stability history",
    ),
) -> None:
    settings, runtime_config = _settings()
    summary = run_rjtt_daily.run(
        settings,
        runtime_config,
        report_dir=report_dir,
        focus_regime=focus_regime,
        monitor_regimes=_parse_csv_values(monitor_regimes),
        regime_report_path=regime_report_path,
        historical_focus_report_path=historical_focus_report_path,
        refresh_markets=refresh_markets,
        signal_history_limit=signal_history_limit,
    )
    typer.echo(f"RJTT daily summary: {Path(report_dir) / 'daily_summary.json'}")
    typer.echo(f"Focus report: {summary['artifact_paths']['focus_report']}")
    typer.echo(f"Timing report: {summary['artifact_paths']['timing_report']}")
    typer.echo(f"Stability report: {summary['artifact_paths']['stability_report']}")
    typer.echo(f"Candidate ranking: {summary['artifact_paths']['candidate_ranking']}")
    typer.echo(f"Next candidate: {summary.get('next_candidate')}")


@app.command("run-primary-lanes-daily")
def run_primary_lanes_daily_command(
    primary_report_dir: str = typer.Option(
        "artifacts/rjtt_daily",
        help="Output directory for the primary RJTT lane artifacts",
    ),
    candidate_report_dir: str = typer.Option(
        "artifacts/eddm_daily",
        help="Output directory for the candidate EDDM lane artifacts",
    ),
    comparison_report_path: str = typer.Option(
        "artifacts/primary_lanes_daily/comparison_report.json",
        help="JSON path for the RJTT-vs-EDDM comparison report",
    ),
    primary_focus_regime: str = typer.Option(
        "RJTT|24_48h",
        help="Primary trusted focus regime",
    ),
    candidate_focus_regime: str = typer.Option(
        "EDDM|12_24h",
        help="Candidate focus regime under evaluation",
    ),
    monitor_regimes: str = typer.Option(
        "LTAC|12_24h",
        help="Comma-separated monitor-only regimes to keep visible",
    ),
    refresh_markets: bool = typer.Option(
        True,
        "--refresh-markets/--no-refresh-markets",
        help="Refresh market discovery before the first lane run",
    ),
    signal_history_limit: int = typer.Option(
        5000,
        min=1,
        help="Maximum stored signals to scan per lane",
    ),
) -> None:
    settings, runtime_config = _settings()
    summary = run_primary_lanes_daily.run(
        settings,
        runtime_config,
        primary_report_dir=primary_report_dir,
        candidate_report_dir=candidate_report_dir,
        comparison_report_path=comparison_report_path,
        primary_focus_regime=primary_focus_regime,
        candidate_focus_regime=candidate_focus_regime,
        monitor_regimes=_parse_csv_values(monitor_regimes),
        refresh_markets=refresh_markets,
        signal_history_limit=signal_history_limit,
    )
    typer.echo(f"Primary lane summary: {Path(primary_report_dir) / 'daily_summary.json'}")
    typer.echo(f"Candidate lane summary: {Path(candidate_report_dir) / 'daily_summary.json'}")
    typer.echo(f"Comparison report: {comparison_report_path}")
    typer.echo(f"Candidate status: {summary.get('candidate_status')}")


@app.command("run-primary-paper-trading")
def run_primary_paper_trading_command(
    output_dir: str = typer.Option(
        "artifacts/primary_paper_trading",
        help="Output directory for the two-lane paper-trading workflow",
    ),
    primary_focus_regime: str = typer.Option(
        "RJTT|24_48h",
        help="Primary trusted lane to include",
    ),
    secondary_focus_regime: str = typer.Option(
        "EDDM|12_24h",
        help="Second trusted lane to include",
    ),
    monitor_regimes: str = typer.Option(
        "LTAC|12_24h",
        help="Comma-separated monitor-only regimes to keep visible elsewhere",
    ),
    refresh_markets: bool = typer.Option(
        True,
        "--refresh-markets/--no-refresh-markets",
        help="Refresh discovery and lane status before the workflow",
    ),
    signal_history_limit: int = typer.Option(
        5000,
        min=1,
        help="Maximum stored signals to replay for the two lanes",
    ),
    iterations: int = typer.Option(
        1,
        min=1,
        help="How many live pricing snapshots to collect in this run",
    ),
    sleep_seconds: float = typer.Option(
        0.0,
        min=0.0,
        help="Sleep between repeated live pricing snapshots",
    ),
) -> None:
    settings, runtime_config = _settings()
    summary = run_primary_paper_trading.run(
        settings,
        runtime_config,
        output_dir=output_dir,
        primary_focus_regime=primary_focus_regime,
        secondary_focus_regime=secondary_focus_regime,
        monitor_regimes=_parse_csv_values(monitor_regimes),
        refresh_markets=refresh_markets,
        signal_history_limit=signal_history_limit,
        iterations=iterations,
        sleep_seconds=sleep_seconds,
    )
    artifact_paths = summary["artifact_paths"]
    typer.echo(f"Primary paper-trading summary: {Path(output_dir) / 'daily_summary.json'}")
    typer.echo(f"Workflow summary: {artifact_paths['workflow_summary']}")
    typer.echo(f"Decision log: {artifact_paths['decision_log']}")
    typer.echo(f"Open positions: {artifact_paths['open_positions']}")
    typer.echo(f"Closed positions: {artifact_paths['closed_positions']}")
    typer.echo(f"Lane comparison: {artifact_paths['lane_comparison_report']}")
    typer.echo(f"Plain-English report: {artifact_paths['plain_language_report']}")


@app.command("run-market-maker")
def run_market_maker_command(
    output_dir: str = typer.Option(
        "artifacts/market_maker",
        help="Output directory for dry-run market-making artifacts",
    ),
    iterations: int = typer.Option(
        1,
        min=1,
        help="How many fast pricing/quote iterations to run",
    ),
    sleep_seconds: float = typer.Option(
        0.0,
        min=0.0,
        help="Sleep between fast dry-run quote iterations",
    ),
    refresh_markets: bool = typer.Option(
        True,
        "--refresh-markets/--no-refresh-markets",
        help="Refresh discovery and parsed rules before the dry run",
    ),
    mode: str = typer.Option(
        "dry_run",
        help="Market-making mode; only dry_run is currently allowed",
    ),
    history_signal_limit: int = typer.Option(
        500,
        min=0,
        help="Replay this many recent stored RJTT/EDDM signals after the live loop for diagnostics",
    ),
    enable: bool = typer.Option(
        False,
        "--enable",
        help="Explicitly enable the narrow market-making workflow for this run",
    ),
) -> None:
    settings, runtime_config = _settings()
    if not enable and not runtime_config.market_making.enabled:
        raise typer.BadParameter(
            "Market making is disabled by default. Re-run with --enable or set "
            "market_making.enabled: true in the runtime settings."
        )
    runtime_config.market_making.enabled = True
    summary = run_market_maker.run(
        settings,
        runtime_config,
        output_dir=output_dir,
        refresh_markets=refresh_markets,
        iterations=iterations,
        sleep_seconds=sleep_seconds,
        mode=mode,
        history_signal_limit=history_signal_limit,
    )
    artifact_paths = summary["artifact_paths"]
    typer.echo(f"Market-maker summary: {Path(output_dir) / 'daily_summary.json'}")
    typer.echo(f"Quote actions: {artifact_paths['quote_actions']}")
    typer.echo(f"Quote contexts: {artifact_paths['quote_contexts']}")
    typer.echo(f"Live quotes: {artifact_paths['live_quotes']}")
    typer.echo(f"Fill events: {artifact_paths['fills']}")
    typer.echo(f"Inventory: {artifact_paths['inventory']}")
    typer.echo(f"Plain-English report: {artifact_paths['plain_language']}")
    typer.echo(
        "Strict two-sided report: "
        f"{Path(output_dir) / 'strict_two_sided' / 'market_maker_report.json'}"
    )
    typer.echo(f"Flexible-vs-strict comparison: {Path(output_dir) / 'quote_mode_comparison.json'}")


@app.command("validate-market-maker")
def validate_market_maker_command(
    output_dir: str = typer.Option(
        "artifacts/market_maker_validation",
        help="Output directory for repeated dry-run maker validation artifacts",
    ),
    iterations: int = typer.Option(
        1,
        min=1,
        help="How many live dry-run loop iterations to include before the historical replay",
    ),
    sleep_seconds: float = typer.Option(
        0.0,
        min=0.0,
        help="Sleep between live dry-run iterations",
    ),
    refresh_markets: bool = typer.Option(
        False,
        "--refresh-markets/--no-refresh-markets",
        help="Refresh discovery and parsed rules before running validation",
    ),
    history_signal_limit: int = typer.Option(
        1000,
        min=0,
        help="Replay this many recent RJTT/EDDM signals for repeated dry-run validation",
    ),
    enable: bool = typer.Option(
        False,
        "--enable",
        help="Explicitly enable the narrow market-making workflow for this validation run",
    ),
) -> None:
    settings, runtime_config = _settings()
    if not enable and not runtime_config.market_making.enabled:
        raise typer.BadParameter(
            "Market making is disabled by default. Re-run with --enable or set "
            "market_making.enabled: true in the runtime settings."
        )
    runtime_config.market_making.enabled = True
    summary = validate_market_maker.run(
        settings,
        runtime_config,
        output_dir=output_dir,
        refresh_markets=refresh_markets,
        iterations=iterations,
        sleep_seconds=sleep_seconds,
        history_signal_limit=history_signal_limit,
    )
    artifact_paths = summary["validation_artifact_paths"]
    typer.echo(f"Maker validation summary: {Path(output_dir) / 'daily_summary.json'}")
    typer.echo(f"Repeated dry-run summary: {artifact_paths['repeated_summary']}")
    typer.echo(f"Snapshot summary: {artifact_paths['snapshot_summary']}")
    typer.echo(f"Quote stability: {artifact_paths['quote_stability']}")
    typer.echo(f"Lane profiles: {artifact_paths['lane_profiles']}")
    typer.echo(f"Context persistence: {artifact_paths['context_persistence']}")
    typer.echo(f"Live-readiness checklist: {artifact_paths['live_readiness']}")
    typer.echo(f"Plain-English report: {artifact_paths['plain_language']}")


@app.command("serve")
def serve_command(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
) -> None:
    import uvicorn

    uvicorn.run("weather_polymarket_bot.main:app", host=host, port=port, reload=False)


@app.command("trust-dashboard")
def trust_dashboard_command(
    evaluation_report_path: str | None = typer.Option(
        None,
        help="Walk-forward evaluation report JSON path",
    ),
    baseline_report_path: str | None = typer.Option(
        None,
        help="Previous trust dashboard report for progress comparison",
    ),
    report_path: str | None = typer.Option(
        None,
        help="JSON dashboard output path",
    ),
    summary_dir: str | None = typer.Option(
        None,
        help="Directory for CSV tier summaries",
    ),
) -> None:
    """Build the regime trust dashboard — unified view of all regimes ranked by promotion priority."""
    settings, runtime_config = _settings()
    report = trust_dashboard.run(
        settings,
        runtime_config,
        evaluation_report_path=evaluation_report_path,
        baseline_report_path=baseline_report_path,
        report_path=report_path,
        summary_dir=summary_dir,
    )
    universe = report.get("universe", {})
    typer.echo(
        f"Trust dashboard: {universe.get('trusted_count', 0)}/{universe.get('total_regimes', 0)} "
        f"trusted ({universe.get('trust_rate', 0):.1%})"
    )
    typer.echo(f"  Near-trusted: {universe.get('near_trusted_count', 0)}")
    typer.echo(f"  Data-starved: {universe.get('data_starved_count', 0)}")
    typer.echo(f"  Quality-blocked: {universe.get('quality_blocked_count', 0)}")
    typer.echo(f"  Trusted stations: {universe.get('trusted_stations', [])}")
    if report.get("progress"):
        progress = report["progress"]
        typer.echo(f"  Progress: {progress.get('delta_trusted', 0):+d} trusted regimes")
        if progress.get("newly_trusted_stations"):
            typer.echo(f"  Newly trusted: {progress['newly_trusted_stations']}")
    backfill_plan = report.get("backfill_plan", [])
    if backfill_plan:
        typer.echo(f"  Top backfill targets ({len(backfill_plan)} total):")
        for item in backfill_plan[:5]:
            typer.echo(
                f"    {item.get('regime_key')}: {item.get('recommended_action')}"
            )


@app.command("plan-bulk-backfill")
def plan_bulk_backfill_command(
    dashboard_report_path: str | None = typer.Option(
        None,
        help="Trust dashboard JSON path (from trust-dashboard command)",
    ),
    lookback_days: int = typer.Option(14, min=1, help="Days of history to backfill"),
    init_hours: str = typer.Option("0,6,12,18", help="Comma-separated UTC init hours"),
    max_stations: int = typer.Option(10, min=1, help="Max stations per batch"),
    max_targets: int = typer.Option(50, min=1, help="Max regime targets to include"),
    include_quality_blocked: bool = typer.Option(
        False,
        "--include-quality-blocked/--no-quality-blocked",
        help="Include quality-blocked regimes in plan",
    ),
    report_path: str | None = typer.Option(
        None,
        help="JSON plan output path",
    ),
    end_date: str | None = typer.Option(None, help="Latest date to backfill (YYYY-MM-DD)"),
) -> None:
    """Generate a prioritized backfill plan from the trust dashboard."""
    settings, runtime_config = _settings()
    parsed_end_date = _parse_iso_date(end_date) if end_date else None
    report = plan_bulk_backfill.run(
        settings,
        runtime_config,
        dashboard_report_path=dashboard_report_path,
        lookback_days=lookback_days,
        init_hours=init_hours,
        max_stations=max_stations,
        max_targets=max_targets,
        include_quality_blocked=include_quality_blocked,
        report_path=report_path,
        end_date=parsed_end_date,
    )
    typer.echo(
        f"Backfill plan: {len(report.get('targets', []))} targets, "
        f"{len(report.get('station_codes', []))} stations"
    )
    typer.echo(f"  Estimated API calls: {report.get('estimated_api_calls', 0)}")
    typer.echo(f"  Estimated promotable regimes: {report.get('estimated_new_regimes_promotable', 0)}")
    typer.echo(f"  Station priority: {report.get('station_codes', [])[:10]}")
    args = report.get("targeted_backfill_args", {})
    if args:
        typer.echo(f"  Date range: {args.get('start_date')} to {args.get('end_date')}")
        typer.echo(
            "  To execute: wpb targeted-backfill "
            f"--station-codes {','.join(args.get('station_codes', []))} "
            f"--start-date {args.get('start_date')} "
            f"--end-date {args.get('end_date')} "
            f"--init-hours {','.join(str(h) for h in args.get('init_hours', []))}"
        )


def main() -> None:
    app()
