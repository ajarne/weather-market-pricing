"""Historical forecast/observation orchestration for calibration datasets."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    MarketRepository,
    ObservationRepository,
    StationRepository,
    TrainingRepository,
)
from weather_polymarket_bot.domain.enums import MarketStatus, TemperatureUnit
from weather_polymarket_bot.domain.models import (
    FeatureSnapshot,
    ForecastBackfillResult,
    HistoricalDataBuildResult,
    HistoricalObservation,
    Station,
    TrainingDatasetRow,
    WeatherMarket,
)
from weather_polymarket_bot.integrations.graphcast.station_mapper import StationMapper
from weather_polymarket_bot.integrations.weather_obs.realized_observer import (
    CsvObservationLoader,
    SettlementRealizedObservationObserver,
)
from weather_polymarket_bot.services.forecast_service import ForecastService
from weather_polymarket_bot.utils.clock import local_day_window, local_today
from weather_polymarket_bot.utils.temperature import observation_temperature_c

logger = logging.getLogger(__name__)


def lead_time_bucket_label(lead_time_hours: float) -> str:
    """Group lead times into stable training buckets."""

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


class HistoricalDataService:
    """Persist historical forecast features and realized station-day outcomes."""

    def __init__(
        self,
        *,
        market_repository: MarketRepository,
        forecast_repository: ForecastRepository,
        observation_repository: ObservationRepository,
        training_repository: TrainingRepository,
        forecast_service: ForecastService,
        station_repository: StationRepository | None = None,
        station_mapper: StationMapper | None = None,
        realized_observer: SettlementRealizedObservationObserver | None = None,
        csv_loader: CsvObservationLoader | None = None,
    ) -> None:
        self.market_repository = market_repository
        self.forecast_repository = forecast_repository
        self.observation_repository = observation_repository
        self.training_repository = training_repository
        self.forecast_service = forecast_service
        self.station_repository = station_repository
        self.station_mapper = station_mapper or StationMapper()
        self.realized_observer = realized_observer or SettlementRealizedObservationObserver()
        self.csv_loader = csv_loader or CsvObservationLoader()

    def backfill_forecast_history(
        self,
        *,
        markets: list[WeatherMarket] | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        lookback_days: int = 2,
        init_hours: list[int] | None = None,
    ) -> list[FeatureSnapshot]:
        result = self.run_forecast_history_backfill(
            markets=markets,
            start_date=start_date,
            end_date=end_date,
            lookback_days=lookback_days,
            init_hours=init_hours,
        )
        return result.snapshots

    def run_forecast_history_backfill(
        self,
        *,
        markets: list[WeatherMarket] | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        lookback_days: int = 2,
        init_hours: list[int] | None = None,
        station_codes: list[str] | None = None,
        force: bool = False,
        resume: bool = True,
        checkpoint_path: str | Path | None = None,
        report_path: str | Path | None = None,
        progress_every: int = 25,
    ) -> ForecastBackfillResult:
        init_schedule = sorted(set(init_hours or [0, 6, 12, 18]))
        candidate_markets = self._candidate_markets(
            markets,
            start_date=start_date,
            end_date=end_date,
        )
        if station_codes:
            requested_station_codes = {
                code.strip().upper()
                for code in station_codes
                if code.strip()
            }
            candidate_markets = [
                market
                for market in candidate_markets
                if (self._station_code(market) or "").upper() in requested_station_codes
            ]
        tasks = [
            (market, init_time)
            for market in candidate_markets
            for init_time in self._candidate_init_times(
                market,
                lookback_days=lookback_days,
                init_hours=init_schedule,
            )
        ]
        requested_station_codes = sorted(
            {
                station_code
                for market, _ in tasks
                if (station_code := self._station_code(market)) is not None
            }
        )
        requested_target_dates = sorted(
            {
                market.target_date
                for market, _ in tasks
                if market.target_date is not None
            }
        )
        resolved_checkpoint_path = (
            Path(checkpoint_path).resolve() if checkpoint_path is not None else None
        )
        resolved_report_path = Path(report_path).resolve() if report_path is not None else None
        job_signature = self._backfill_job_signature(
            start_date=start_date,
            end_date=end_date,
            lookback_days=lookback_days,
            init_hours=init_schedule,
            station_codes=requested_station_codes,
        )
        result = ForecastBackfillResult(
            requested_runs=len(tasks),
            checkpoint_path=None
            if resolved_checkpoint_path is None
            else str(resolved_checkpoint_path),
            report_path=None if resolved_report_path is None else str(resolved_report_path),
            metadata={
                "status": "running",
                "job_signature": job_signature,
                "resume_enabled": resume,
                "force": force,
                "forecast_source_values": sorted(self._current_source_values()),
                "start_date": None if start_date is None else start_date.isoformat(),
                "end_date": None if end_date is None else end_date.isoformat(),
                "lookback_days": lookback_days,
                "init_hours": init_schedule,
                "requested_station_codes": requested_station_codes,
                "requested_target_dates": [
                    item.isoformat() for item in requested_target_dates
                ],
                "started_at": datetime.now(UTC).isoformat(),
            },
        )
        self._persist_backfill_checkpoint(
            resolved_checkpoint_path,
            result,
            last_task=None,
            resume=resume,
        )
        covered_station_codes: set[str] = set()
        covered_target_dates: set[date] = set()
        for index, (market, init_time) in enumerate(tasks, start=1):
            target_date = market.target_date
            station_code = self._station_code(market)
            if station_code is None or target_date is None:
                result.completed_runs = index
                self._persist_backfill_checkpoint(
                    resolved_checkpoint_path,
                    result,
                    last_task={
                        "market_group_id": market.market_group_id,
                        "station_code": station_code,
                        "target_date": None if target_date is None else target_date.isoformat(),
                        "init_time": init_time.isoformat(),
                        "status": "skipped_missing_station_or_date",
                    },
                    resume=resume,
                )
                continue
            if not force and self._snapshot_exists_for_current_source(
                market,
                init_time=init_time,
            ):
                result.skipped_existing_runs += 1
                covered_station_codes.add(station_code)
                covered_target_dates.add(target_date)
                result.completed_runs = index
                self._persist_backfill_checkpoint(
                    resolved_checkpoint_path,
                    result,
                    last_task={
                        "market_group_id": market.market_group_id,
                        "station_code": station_code,
                        "target_date": target_date.isoformat(),
                        "init_time": init_time.isoformat(),
                        "status": "skipped_existing",
                    },
                    resume=resume,
                )
                self._log_backfill_progress(index, len(tasks), result, progress_every)
                continue
            rate_limit_events_before = self._rate_limit_event_count()
            try:
                snapshot = self.forecast_service.compute_features(
                    market,
                    init_time=init_time,
                )
                result.snapshots.append(snapshot)
                result.fetched_runs += 1
                covered_station_codes.add(snapshot.station_code)
                covered_target_dates.add(snapshot.target_date)
                last_status = "fetched"
            except Exception as exc:
                result.failed_runs += 1
                result.failed_examples.append(
                    {
                        "market_group_id": market.market_group_id,
                        "station_code": station_code,
                        "target_date": target_date.isoformat(),
                        "init_time": init_time.isoformat(),
                        "error": str(exc),
                    }
                )
                logger.warning(
                    "Skipping forecast-history snapshot after fetch/feature failure",
                    extra={
                        "market_group_id": market.market_group_id,
                        "station_code": station_code,
                        "target_date": target_date.isoformat(),
                        "init_time": init_time.isoformat(),
                    },
                    exc_info=True,
                )
                last_status = "failed"
            rate_limit_events_after = self._rate_limit_event_count()
            if rate_limit_events_after > rate_limit_events_before:
                result.rate_limited_runs += 1
            result.rate_limit_events = rate_limit_events_after
            result.completed_runs = index
            result.metadata["current_request_delay_seconds"] = self._current_request_delay_seconds()
            self._persist_backfill_checkpoint(
                resolved_checkpoint_path,
                result,
                last_task={
                    "market_group_id": market.market_group_id,
                    "station_code": station_code,
                    "target_date": target_date.isoformat(),
                    "init_time": init_time.isoformat(),
                    "status": last_status,
                },
                resume=resume,
            )
            self._log_backfill_progress(index, len(tasks), result, progress_every)

        result.stations_covered = sorted(covered_station_codes)
        result.target_dates_covered = sorted(covered_target_dates)
        result.metadata.update(
            {
                "status": "completed" if result.failed_runs == 0 else "partial_success",
                "finished_at": datetime.now(UTC).isoformat(),
                "stations_covered": result.stations_covered,
                "target_dates_covered": [item.isoformat() for item in result.target_dates_covered],
                "runtime_stats": self._runner_runtime_stats(),
            }
        )
        self._persist_backfill_checkpoint(
            resolved_checkpoint_path,
            result,
            last_task=None,
            resume=resume,
        )
        if resolved_report_path is not None:
            resolved_report_path.parent.mkdir(parents=True, exist_ok=True)
            resolved_report_path.write_text(
                json.dumps(self._backfill_report_payload(result), indent=2),
                encoding="utf-8",
            )
        return result

    def ingest_realized_observations(
        self,
        *,
        markets: list[WeatherMarket] | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        station_codes: list[str] | None = None,
        now: datetime | None = None,
    ) -> list[HistoricalObservation]:
        persisted_by_key: dict[tuple[str, date], HistoricalObservation] = {}
        candidate_markets = self._candidate_markets(
            markets,
            start_date=start_date,
            end_date=end_date,
        )
        if station_codes:
            requested_station_codes = {
                code.strip().upper()
                for code in station_codes
                if code.strip()
            }
            candidate_markets = [
                market
                for market in candidate_markets
                if (self._station_code(market) or "").upper() in requested_station_codes
            ]
        for market in candidate_markets:
            if (
                market.parsed_rules is None
                or market.parsed_rules.station is None
                or market.target_date is None
            ):
                continue
            station = market.parsed_rules.station
            if market.target_date >= local_today(station.timezone, now=now):
                continue
            key = (station.station_code, market.target_date)
            if key in persisted_by_key:
                continue
            observation = self.realized_observer.fetch_daily_observation(
                station=station,
                market_rules=market.parsed_rules,
                observed_date=market.target_date,
            )
            if observation is None:
                continue
            persisted_by_key[key] = observation
        return self.observation_repository.upsert_observations(persisted_by_key.values())

    def ingest_realized_observations_from_csv(
        self,
        path: str | Path,
        *,
        station_code: str | None = None,
        timezone_name: str = "UTC",
        unit: TemperatureUnit = TemperatureUnit.CELSIUS,
        station_code_column: str = "station_code",
        date_column: str = "observed_date",
        value_column: str = "max_temperature",
        timestamp_column: str | None = None,
        timezone_column: str | None = None,
        unit_column: str | None = None,
        source_name: str | None = "manual_csv",
        source_name_column: str | None = None,
        source_url: str | None = None,
        source_url_column: str | None = None,
        confidence: float | None = 1.0,
        confidence_column: str | None = None,
        parsing_status: str | None = "manual_import",
        parsing_status_column: str | None = None,
    ) -> list[HistoricalObservation]:
        observations = self.csv_loader.load_csv(
            path,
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
        return self.observation_repository.upsert_observations(observations)

    def build_training_dataset(
        self,
        *,
        station_code: str | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        persist: bool = True,
    ) -> HistoricalDataBuildResult:
        snapshots = self.forecast_repository.list_feature_snapshots(
            station_code=station_code,
            start_date=start_date,
            end_date=end_date,
        )
        observation_lookup = {
            (observation.station_code, observation.observed_date): observation
            for observation in self.observation_repository.list_observations(station_code)
        }
        rows: list[TrainingDatasetRow] = []
        for snapshot in snapshots:
            metadata = snapshot.metadata
            observation = observation_lookup.get((snapshot.station_code, snapshot.target_date))
            lead_time_hours = float(snapshot.features.get("lead_time_hours", 0.0))
            bucket_metadata = metadata.get("bucket_metadata", [])
            rows.append(
                TrainingDatasetRow(
                    market_group_id=snapshot.market_group_id,
                    station_code=snapshot.station_code,
                    city=self._coerce_optional_str(metadata.get("city")),
                    target_date=snapshot.target_date,
                    station_timezone=self._coerce_optional_str(
                        metadata.get("station_timezone")
                    )
                    or "UTC",
                    forecast_init_time=snapshot.init_time,
                    lead_time_hours=lead_time_hours,
                    lead_time_bucket=lead_time_bucket_label(lead_time_hours),
                    forecast_source=self._coerce_optional_str(metadata.get("source_model"))
                    or "unknown",
                    forecast_source_version=self._coerce_optional_str(
                        metadata.get("source_version")
                    ),
                    forecast_features=snapshot.features,
                    realized_max_temperature_c=None
                    if observation is None
                    else observation_temperature_c(observation),
                    realized_source_name=None if observation is None else observation.source_name,
                    realized_source_url=None if observation is None else observation.source_url,
                    realized_retrieval_time=None
                    if observation is None
                    else observation.retrieval_time,
                    realized_parsing_status=None
                    if observation is None
                    else observation.parsing_status,
                    realized_confidence=None if observation is None else observation.confidence,
                    bucket_metadata=[
                        item for item in bucket_metadata if isinstance(item, dict)
                    ],
                    metadata={
                        "settlement_source_url": metadata.get("settlement_source_url"),
                        "intraday_observation": metadata.get("intraday_observation"),
                        "rounding_metadata": metadata.get("rounding_metadata"),
                    },
                )
            )
        coverage = self.training_repository.build_coverage(
            rows,
            total_feature_rows=len(snapshots),
        )
        if persist:
            self.training_repository.upsert_training_rows(rows)
        return HistoricalDataBuildResult(rows=rows, coverage=coverage)

    def _snapshot_exists_for_current_source(
        self,
        market: WeatherMarket,
        *,
        init_time: datetime,
    ) -> bool:
        if (
            self.forecast_repository is None
            or market.target_date is None
            or self._station_code(market) is None
            or not hasattr(self.forecast_repository, "get_feature_snapshot")
        ):
            return False
        station_code = self._station_code(market)
        if station_code is None:
            return False
        snapshot = self.forecast_repository.get_feature_snapshot(
            market_group_id=market.market_group_id,
            station_code=station_code,
            target_date=market.target_date,
            init_time=init_time,
        )
        if snapshot is None:
            return False
        source_model = self._coerce_optional_str(snapshot.metadata.get("source_model"))
        current_source_values = self._current_source_values()
        if not current_source_values:
            return True
        return source_model in current_source_values

    def _current_source_values(self) -> set[str]:
        graphcast_runner = getattr(self.forecast_service, "graphcast_runner", None)
        if graphcast_runner is None:
            return set()
        if hasattr(graphcast_runner, "current_source_values"):
            return set(graphcast_runner.current_source_values())
        return set()

    def _runner_runtime_stats(self) -> dict[str, object]:
        graphcast_runner = getattr(self.forecast_service, "graphcast_runner", None)
        if graphcast_runner is None or not hasattr(graphcast_runner, "runtime_stats"):
            return {}
        return dict(graphcast_runner.runtime_stats())

    def _rate_limit_event_count(self) -> int:
        runtime_stats = self._runner_runtime_stats()
        value = runtime_stats.get("rate_limit_events", 0)
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    def _current_request_delay_seconds(self) -> float | None:
        runtime_stats = self._runner_runtime_stats()
        value = runtime_stats.get("current_request_delay_seconds")
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _persist_backfill_checkpoint(
        self,
        checkpoint_path: Path | None,
        result: ForecastBackfillResult,
        *,
        last_task: dict[str, object] | None,
        resume: bool,
    ) -> None:
        if checkpoint_path is None:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._backfill_report_payload(result)
        payload["checkpoint"] = {
            "resume_enabled": resume,
            "updated_at": datetime.now(UTC).isoformat(),
            "last_task": last_task,
        }
        checkpoint_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _backfill_report_payload(
        self,
        result: ForecastBackfillResult,
    ) -> dict[str, object]:
        return {
            "requested_runs": result.requested_runs,
            "completed_runs": result.completed_runs,
            "fetched_runs": result.fetched_runs,
            "skipped_existing_runs": result.skipped_existing_runs,
            "failed_runs": result.failed_runs,
            "rate_limited_runs": result.rate_limited_runs,
            "rate_limit_events": result.rate_limit_events,
            "stations_covered": result.stations_covered,
            "target_dates_covered": [item.isoformat() for item in result.target_dates_covered],
            "failed_examples": result.failed_examples,
            "checkpoint_path": result.checkpoint_path,
            "report_path": result.report_path,
            "metadata": result.metadata,
        }

    def _log_backfill_progress(
        self,
        index: int,
        total: int,
        result: ForecastBackfillResult,
        progress_every: int,
    ) -> None:
        if total <= 0:
            return
        if progress_every > 0 and index % progress_every != 0 and index != total:
            return
        logger.info(
            "Forecast-history backfill progress",
            extra={
                "completed_runs": index,
                "requested_runs": total,
                "fetched_runs": result.fetched_runs,
                "skipped_existing_runs": result.skipped_existing_runs,
                "failed_runs": result.failed_runs,
                "rate_limited_runs": result.rate_limited_runs,
                "rate_limit_events": result.rate_limit_events,
                "current_request_delay_seconds": self._current_request_delay_seconds(),
            },
        )

    @staticmethod
    def _backfill_job_signature(
        *,
        start_date: date | None,
        end_date: date | None,
        lookback_days: int,
        init_hours: list[int],
        station_codes: list[str],
    ) -> str:
        payload = json.dumps(
            {
                "start_date": None if start_date is None else start_date.isoformat(),
                "end_date": None if end_date is None else end_date.isoformat(),
                "lookback_days": lookback_days,
                "init_hours": init_hours,
                "station_codes": station_codes,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _candidate_markets(
        self,
        markets: list[WeatherMarket] | None,
        *,
        start_date: date | None,
        end_date: date | None,
    ) -> list[WeatherMarket]:
        source_markets = markets or self.market_repository.list_markets_with_rules(
            active_only=False
        )
        repaired_markets = [self._repair_market_station(market) for market in source_markets]
        if start_date is None and end_date is None:
            return [market for market in repaired_markets if market.target_date is not None]
        dated_markets = [market for market in repaired_markets if market.target_date is not None]
        if not dated_markets and (start_date is None or end_date is None):
            return []

        templates = self._canonical_station_templates(dated_markets)
        actual_by_key: dict[tuple[str, date], WeatherMarket] = {}
        for market in dated_markets:
            station_code = self._station_code(market)
            if station_code is None or market.target_date is None:
                continue
            key = (station_code, market.target_date)
            current = actual_by_key.get(key)
            if current is None or self._market_quality_score(market) > self._market_quality_score(
                current
            ):
                actual_by_key[key] = market

        if start_date is None:
            start_date = min(market.target_date for market in dated_markets if market.target_date)
        if end_date is None:
            end_date = max(market.target_date for market in dated_markets if market.target_date)
        if start_date is None or end_date is None:
            return []

        candidate_days = _date_range(start_date, end_date)
        results: list[WeatherMarket] = []
        for station_code, template in templates.items():
            for target_day in candidate_days:
                actual_market = actual_by_key.get((station_code, target_day))
                if actual_market is not None:
                    results.append(actual_market)
                    continue
                results.append(self._synthetic_market_for_station_day(template, target_day))
        return results

    def _candidate_init_times(
        self,
        market: WeatherMarket,
        *,
        lookback_days: int,
        init_hours: list[int],
    ) -> list[datetime]:
        if (
            market.parsed_rules is None
            or market.parsed_rules.station is None
            or market.target_date is None
        ):
            return []
        start_utc, end_utc = local_day_window(
            market.target_date,
            market.parsed_rules.station.timezone,
        )
        earliest = start_utc - timedelta(days=max(lookback_days, 0))
        candidates: list[datetime] = []
        current_day = earliest.date()
        final_day = end_utc.date()
        while current_day <= final_day:
            for hour in init_hours:
                candidate = datetime(
                    current_day.year,
                    current_day.month,
                    current_day.day,
                    hour,
                    tzinfo=UTC,
                )
                if earliest <= candidate < end_utc:
                    candidates.append(candidate)
            current_day += timedelta(days=1)
        return sorted(set(candidates))

    @staticmethod
    def _coerce_optional_str(value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _repair_market_station(self, market: WeatherMarket) -> WeatherMarket:
        if market.parsed_rules is None:
            return market
        repaired_market = market.model_copy(deep=True)
        repaired_rules = repaired_market.parsed_rules.model_copy(deep=True)
        existing_station = repaired_rules.station
        repaired_rules.station = None
        resolved_station = self.station_mapper.resolve_station(repaired_rules)
        repaired_rules.station = resolved_station
        repaired_market.parsed_rules = repaired_rules
        if self._should_persist_repaired_station(existing_station, resolved_station):
            if self.station_repository is not None:
                self.station_repository.upsert_station(resolved_station)
            if hasattr(self.market_repository, "upsert_market"):
                self.market_repository.upsert_market(repaired_market)
        return repaired_market

    def _canonical_station_templates(
        self,
        markets: list[WeatherMarket],
    ) -> dict[str, WeatherMarket]:
        templates: dict[str, WeatherMarket] = {}
        for market in markets:
            station_code = self._station_code(market)
            if station_code is None:
                continue
            current = templates.get(station_code)
            if current is None or self._market_quality_score(market) > self._market_quality_score(
                current
            ):
                templates[station_code] = market
        return templates

    def _synthetic_market_for_station_day(
        self,
        template_market: WeatherMarket,
        target_day: date,
    ) -> WeatherMarket:
        if template_market.parsed_rules is None or template_market.parsed_rules.station is None:
            raise ValueError("Synthetic station-day markets require parsed rules and station data")
        rules = template_market.parsed_rules.model_copy(deep=True)
        rules.target_date = target_day
        rules.station = rules.station.model_copy(deep=True)
        rules.buckets = []
        city_label = rules.city or rules.station.name
        return WeatherMarket(
            market_group_id=f"history::{rules.station.station_code}::{target_day.isoformat()}",
            question=(
                f"Historical station max temperature in {city_label} "
                f"on {target_day.isoformat()}"
            ),
            description=template_market.description,
            rules_text=template_market.rules_text,
            status=MarketStatus.PARSED,
            active=False,
            closed=True,
            contracts=[],
            parsed_rules=rules,
            raw_payloads=[],
        )

    @staticmethod
    def _station_code(market: WeatherMarket) -> str | None:
        if market.parsed_rules is None or market.parsed_rules.station is None:
            return None
        return market.parsed_rules.station.station_code

    @staticmethod
    def _market_quality_score(market: WeatherMarket) -> tuple[int, int, int, int, date]:
        station = None if market.parsed_rules is None else market.parsed_rules.station
        return (
            1 if station and station.lat is not None and station.lon is not None else 0,
            1 if station and station.timezone != "UTC" else 0,
            1 if station and (station.icao or station.iata) else 0,
            len(market.parsed_rules.buckets) if market.parsed_rules is not None else 0,
            market.target_date or date.min,
        )

    @staticmethod
    def _should_persist_repaired_station(
        existing_station: Station | None,
        resolved_station: Station,
    ) -> bool:
        if existing_station is None:
            return True
        return (
            existing_station.station_code != resolved_station.station_code
            or existing_station.lat != resolved_station.lat
            or existing_station.lon != resolved_station.lon
            or existing_station.timezone != resolved_station.timezone
            or existing_station.source_page != resolved_station.source_page
            or existing_station.icao != resolved_station.icao
            or existing_station.iata != resolved_station.iata
            or existing_station.name != resolved_station.name
        )


def _date_range(start_date: date, end_date: date) -> list[date]:
    if end_date < start_date:
        return []
    days: list[date] = []
    current_day = start_date
    while current_day <= end_date:
        days.append(current_day)
        current_day += timedelta(days=1)
    return days
