from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from weather_polymarket_bot.config import AppSettings
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    ObservationRepository,
    TrainingRepository,
)
from weather_polymarket_bot.domain.enums import TemperatureUnit
from weather_polymarket_bot.domain.models import (
    FeatureSnapshot,
    HistoricalObservation,
    MarketRules,
    Station,
    TemperatureBucket,
    WeatherMarket,
)
from weather_polymarket_bot.integrations.graphcast.station_mapper import StationMapper
from weather_polymarket_bot.integrations.weather_obs.realized_observer import CsvObservationLoader
from weather_polymarket_bot.services.historical_data_service import HistoricalDataService


class _UnusedForecastService:
    def compute_features(self, *args, **kwargs):  # pragma: no cover - defensive
        raise AssertionError("compute_features should not be called in this test")


class _RecordingForecastService:
    def __init__(self) -> None:
        self.init_times: list[datetime] = []
        self.markets: list[WeatherMarket] = []

    def compute_features(
        self,
        market: WeatherMarket,
        *,
        init_time: datetime | None = None,
    ) -> FeatureSnapshot:
        assert init_time is not None
        assert market.parsed_rules is not None
        assert market.parsed_rules.station is not None
        assert market.target_date is not None
        self.init_times.append(init_time)
        self.markets.append(market.model_copy(deep=True))
        return FeatureSnapshot(
            market_group_id=market.market_group_id,
            station_code=market.parsed_rules.station.station_code,
            target_date=market.target_date,
            init_time=init_time,
            features={"lead_time_hours": 12.0},
            metadata={"source_model": "open_meteo_gfs_graphcast025"},
        )


class _FakeMarketRepository:
    def __init__(self, markets: list[WeatherMarket]) -> None:
        self.markets = markets

    def list_markets_with_rules(self, active_only: bool = False) -> list[WeatherMarket]:
        return self.markets

    def upsert_market(self, market: WeatherMarket) -> WeatherMarket:
        return market


class _FailingThenRecordingForecastService:
    def __init__(self) -> None:
        self.calls = 0

    def compute_features(
        self,
        market: WeatherMarket,
        *,
        init_time: datetime | None = None,
    ) -> FeatureSnapshot:
        self.calls += 1
        if self.calls == 1:
            raise ValueError("no usable points")
        assert init_time is not None
        assert market.parsed_rules is not None
        assert market.parsed_rules.station is not None
        assert market.target_date is not None
        return FeatureSnapshot(
            market_group_id=market.market_group_id,
            station_code=market.parsed_rules.station.station_code,
            target_date=market.target_date,
            init_time=init_time,
            features={"lead_time_hours": 6.0},
            metadata={"source_model": "open_meteo_gfs_graphcast025"},
        )


class _PersistingForecastService:
    def __init__(self, forecast_repository: ForecastRepository) -> None:
        self.forecast_repository = forecast_repository
        self.calls = 0

    def compute_features(
        self,
        market: WeatherMarket,
        *,
        init_time: datetime | None = None,
    ) -> FeatureSnapshot:
        assert init_time is not None
        assert market.parsed_rules is not None
        assert market.parsed_rules.station is not None
        assert market.target_date is not None
        self.calls += 1
        snapshot = FeatureSnapshot(
            market_group_id=market.market_group_id,
            station_code=market.parsed_rules.station.station_code,
            target_date=market.target_date,
            init_time=init_time,
            features={"lead_time_hours": 6.0},
            metadata={"source_model": "open_meteo_gfs_graphcast025"},
        )
        self.forecast_repository.save_feature_snapshot(snapshot)
        return snapshot


def _sqlite_settings(tmp_path: Path) -> AppSettings:
    db_path = tmp_path / "history.db"
    return AppSettings(
        database_url=f"sqlite+pysqlite:///{db_path.as_posix()}",
        debug=False,
    )


def test_csv_observation_loader_aggregates_timestamped_rows_by_station_local_day(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "obs.csv"
    pd.DataFrame(
        [
            {
                "station_code": "RJTT",
                "observed_at": "2026-03-29T14:30:00+00:00",
                "temperature_c": 10.0,
            },
            {
                "station_code": "RJTT",
                "observed_at": "2026-03-29T15:30:00+00:00",
                "temperature_c": 15.0,
            },
            {
                "station_code": "RJTT",
                "observed_at": "2026-03-30T05:00:00+00:00",
                "temperature_c": 18.0,
            },
        ]
    ).to_csv(csv_path, index=False)

    observations = CsvObservationLoader().load_csv(
        csv_path,
        timezone_name="Asia/Tokyo",
        unit=TemperatureUnit.CELSIUS,
        timestamp_column="observed_at",
        value_column="temperature_c",
    )

    assert [(item.observed_date.isoformat(), item.max_temperature) for item in observations] == [
        ("2026-03-29", 10.0),
        ("2026-03-30", 18.0),
    ]


def test_historical_data_service_builds_joined_rows_and_converts_realized_units(
    tmp_path: Path,
) -> None:
    settings = _sqlite_settings(tmp_path)
    init_db(settings)

    with session_scope(settings) as session:
        forecast_repo = ForecastRepository(session)
        observation_repo = ObservationRepository(session)
        training_repo = TrainingRepository(session)

        forecast_repo.save_feature_snapshot(
            FeatureSnapshot(
                market_group_id="nyc-2026-03-30",
                station_code="KJFK",
                target_date=date(2026, 3, 30),
                init_time=datetime(2026, 3, 29, 18, 0, tzinfo=UTC),
                features={"forecast_max_temp_c": 22.0, "lead_time_hours": 18.0},
                metadata={
                    "city": "NYC",
                    "station_timezone": "America/New_York",
                    "source_model": "open_meteo_gfs_graphcast025",
                    "source_version": "v1",
                    "bucket_metadata": [
                        TemperatureBucket(
                            outcome_name="68F",
                            display_label="68F",
                            lower_bound=68.0,
                            upper_bound=68.0,
                            unit=TemperatureUnit.FAHRENHEIT,
                            is_exact_value=True,
                        ).model_dump(mode="json")
                    ],
                },
            )
        )
        forecast_repo.save_feature_snapshot(
            FeatureSnapshot(
                market_group_id="nyc-2026-03-30",
                station_code="KJFK",
                target_date=date(2026, 3, 30),
                init_time=datetime(2026, 3, 30, 0, 0, tzinfo=UTC),
                features={"forecast_max_temp_c": 21.5, "lead_time_hours": 12.0},
                metadata={
                    "city": "NYC",
                    "station_timezone": "America/New_York",
                    "source_model": "open_meteo_gfs_graphcast025",
                    "source_version": "v1",
                    "bucket_metadata": [],
                },
            )
        )
        forecast_repo.save_feature_snapshot(
            FeatureSnapshot(
                market_group_id="nyc-2026-03-31",
                station_code="KJFK",
                target_date=date(2026, 3, 31),
                init_time=datetime(2026, 3, 30, 18, 0, tzinfo=UTC),
                features={"forecast_max_temp_c": 20.0, "lead_time_hours": 18.0},
                metadata={
                    "city": "NYC",
                    "station_timezone": "America/New_York",
                    "source_model": "open_meteo_gfs_graphcast025",
                    "source_version": "v1",
                    "bucket_metadata": [],
                },
            )
        )
        observation_repo.upsert_observations(
            [
                HistoricalObservation(
                    station_code="KJFK",
                    observed_date=date(2026, 3, 30),
                    max_temperature=68.0,
                    unit=TemperatureUnit.FAHRENHEIT,
                    source_url="https://example.test/kjfk",
                    raw_payload={},
                )
            ]
        )

        service = HistoricalDataService(
            market_repository=_FakeMarketRepository([]),
            forecast_repository=forecast_repo,
            observation_repository=observation_repo,
            training_repository=training_repo,
            forecast_service=_UnusedForecastService(),
        )
        result = service.build_training_dataset(persist=True)
        frame = training_repo.training_frame(realized_only=False)

    assert result.coverage.total_feature_rows == 3
    assert result.coverage.joined_rows == 2
    assert result.coverage.missing_realized_rows == 1
    assert result.coverage.coverage_by_station == {"KJFK": 2}
    assert result.coverage.missing_realized_by_station == {"KJFK": 1}
    assert frame.shape[0] == 3
    assert set(frame["lead_time_bucket"]) == {"12_24h"}
    march_30_rows = frame[frame["target_date"] == date(2026, 3, 30)]
    assert march_30_rows["realized_max_temperature_c"].tolist() == [20.0, 20.0]


def test_historical_data_service_backfill_uses_station_day_window_for_init_times() -> None:
    market = WeatherMarket(
        market_group_id="tokyo-2026-03-30",
        question="Highest temperature in Tokyo on March 30?",
        parsed_rules=MarketRules(
            city="Tokyo",
            target_date=date(2026, 3, 30),
            station=Station(
                station_code="RJTT",
                name="Tokyo Haneda Airport",
                timezone="Asia/Tokyo",
            ),
            buckets=[
                TemperatureBucket(
                    outcome_name="20C",
                    display_label="20C",
                    lower_bound=20.0,
                    upper_bound=20.0,
                    is_exact_value=True,
                )
            ],
        ),
    )
    recording_service = _RecordingForecastService()
    service = HistoricalDataService(
        market_repository=_FakeMarketRepository([market]),
        forecast_repository=None,  # type: ignore[arg-type]
        observation_repository=None,  # type: ignore[arg-type]
        training_repository=None,  # type: ignore[arg-type]
        forecast_service=recording_service,
    )

    snapshots = service.backfill_forecast_history(
        lookback_days=1,
        init_hours=[0, 12],
    )

    assert len(snapshots) == 4
    assert recording_service.init_times == [
        datetime(2026, 3, 29, 0, 0, tzinfo=UTC),
        datetime(2026, 3, 29, 12, 0, tzinfo=UTC),
        datetime(2026, 3, 30, 0, 0, tzinfo=UTC),
        datetime(2026, 3, 30, 12, 0, tzinfo=UTC),
    ]


def test_historical_data_service_repairs_stale_station_metadata_for_backfill() -> None:
    stale_market = WeatherMarket(
        market_group_id="wuhan-2026-03-29",
        question="Highest temperature in Wuhan on March 29?",
        parsed_rules=MarketRules(
            city="Wuhan",
            target_date=date(2026, 3, 29),
            station_name="Wuhan Tianhe International Airport Station",
            station=Station(
                station_code="DAILY",
                name="Wuhan Tianhe International Airport Station",
                timezone="UTC",
                source_page="https://www.wunderground.com/history/daily/cn/wuhan/ZHHH",
            ),
            settlement_source_url="https://www.wunderground.com/history/daily/cn/wuhan/ZHHH",
            unit=TemperatureUnit.CELSIUS,
        ),
    )
    canonical_template = WeatherMarket(
        market_group_id="wuhan-2026-03-30",
        question="Highest temperature in Wuhan on March 30?",
        parsed_rules=MarketRules(
            city="Wuhan",
            target_date=date(2026, 3, 30),
            station_name="Wuhan Tianhe International Airport Station",
            station=Station(
                station_code="ZHHH",
                name="Wuhan Tianhe International Airport Station",
                lat=30.7838,
                lon=114.208,
                timezone="Asia/Shanghai",
                source_page="https://www.wunderground.com/history/daily/cn/wuhan/ZHHH",
                unit=TemperatureUnit.CELSIUS,
                icao="ZHHH",
                iata="WUH",
            ),
            settlement_source_url="https://www.wunderground.com/history/daily/cn/wuhan/ZHHH",
            unit=TemperatureUnit.CELSIUS,
        ),
    )
    recording_service = _RecordingForecastService()
    service = HistoricalDataService(
        market_repository=_FakeMarketRepository([stale_market, canonical_template]),
        forecast_repository=None,  # type: ignore[arg-type]
        observation_repository=None,  # type: ignore[arg-type]
        training_repository=None,  # type: ignore[arg-type]
        forecast_service=recording_service,
        station_mapper=StationMapper(),
    )

    service.backfill_forecast_history(
        start_date=date(2026, 3, 29),
        end_date=date(2026, 3, 29),
        lookback_days=0,
        init_hours=[0],
    )

    assert len(recording_service.markets) == 1
    repaired_market = recording_service.markets[0]
    assert repaired_market.parsed_rules is not None
    assert repaired_market.parsed_rules.station is not None
    assert repaired_market.parsed_rules.station.station_code == "ZHHH"
    assert repaired_market.parsed_rules.station.lat == 30.7838
    assert repaired_market.parsed_rules.station.timezone == "Asia/Shanghai"


def test_historical_data_service_synthesizes_station_days_without_markets() -> None:
    template_market = WeatherMarket(
        market_group_id="tokyo-2026-03-30",
        question="Highest temperature in Tokyo on March 30?",
        parsed_rules=MarketRules(
            city="Tokyo",
            target_date=date(2026, 3, 30),
            station_name="Tokyo Haneda Airport",
            station=Station(
                station_code="RJTT",
                name="Tokyo Haneda Airport",
                lat=35.5523,
                lon=139.78,
                timezone="Asia/Tokyo",
                source_page="https://www.wunderground.com/history/daily/jp/tokyo/RJTT",
                unit=TemperatureUnit.CELSIUS,
                icao="RJTT",
                iata="HND",
            ),
            settlement_source_url="https://www.wunderground.com/history/daily/jp/tokyo/RJTT",
            unit=TemperatureUnit.CELSIUS,
            buckets=[
                TemperatureBucket(
                    outcome_name="20C",
                    display_label="20C",
                    lower_bound=20.0,
                    upper_bound=20.0,
                    is_exact_value=True,
                )
            ],
        ),
    )
    recording_service = _RecordingForecastService()
    service = HistoricalDataService(
        market_repository=_FakeMarketRepository([template_market]),
        forecast_repository=None,  # type: ignore[arg-type]
        observation_repository=None,  # type: ignore[arg-type]
        training_repository=None,  # type: ignore[arg-type]
        forecast_service=recording_service,
        station_mapper=StationMapper(),
    )

    snapshots = service.backfill_forecast_history(
        start_date=date(2026, 3, 28),
        end_date=date(2026, 3, 28),
        lookback_days=0,
        init_hours=[0],
    )

    assert len(snapshots) == 1
    synthetic_market = recording_service.markets[0]
    assert synthetic_market.market_group_id == "history::RJTT::2026-03-28"
    assert synthetic_market.parsed_rules is not None
    assert synthetic_market.parsed_rules.target_date == date(2026, 3, 28)
    assert synthetic_market.parsed_rules.station is not None
    assert synthetic_market.parsed_rules.station.station_code == "RJTT"
    assert synthetic_market.parsed_rules.buckets == []


def test_historical_data_service_backfill_skips_failed_market_inits() -> None:
    market = WeatherMarket(
        market_group_id="london-2026-03-30",
        question="Highest temperature in London on March 30?",
        parsed_rules=MarketRules(
            city="London",
            target_date=date(2026, 3, 30),
            station_name="London Heathrow Airport Station",
            station=Station(
                station_code="EGLL",
                name="London Heathrow Airport",
                lat=51.4700,
                lon=-0.4543,
                timezone="Europe/London",
            ),
            settlement_source_url="https://www.wunderground.com/history/daily/gb/london/EGLL",
        ),
    )
    service = HistoricalDataService(
        market_repository=_FakeMarketRepository([market]),
        forecast_repository=None,  # type: ignore[arg-type]
        observation_repository=None,  # type: ignore[arg-type]
        training_repository=None,  # type: ignore[arg-type]
        forecast_service=_FailingThenRecordingForecastService(),
    )

    snapshots = service.backfill_forecast_history(
        lookback_days=0,
        init_hours=[0, 12],
    )

    assert len(snapshots) == 1
    assert snapshots[0].station_code == "EGLL"


def test_historical_data_service_resumable_backfill_skips_existing_snapshots(
    tmp_path: Path,
) -> None:
    settings = _sqlite_settings(tmp_path)
    init_db(settings)
    market = WeatherMarket(
        market_group_id="madrid-2026-03-30",
        question="Highest temperature in Madrid on March 30?",
        parsed_rules=MarketRules(
            city="Madrid",
            target_date=date(2026, 3, 30),
            station_name="Madrid-Barajas Airport",
            station=Station(
                station_code="LEMD",
                name="Madrid-Barajas Airport",
                lat=40.4722,
                lon=-3.5608,
                timezone="Europe/Madrid",
            ),
            settlement_source_url="https://www.wunderground.com/history/daily/es/madrid/LEMD",
        ),
    )
    checkpoint_path = tmp_path / "checkpoint.json"
    report_path = tmp_path / "report.json"

    with session_scope(settings) as session:
        forecast_repo = ForecastRepository(session)
        persisting_service = _PersistingForecastService(forecast_repo)
        service = HistoricalDataService(
            market_repository=_FakeMarketRepository([market]),
            forecast_repository=forecast_repo,
            observation_repository=ObservationRepository(session),
            training_repository=TrainingRepository(session),
            forecast_service=persisting_service,
        )
        first_result = service.run_forecast_history_backfill(
            lookback_days=0,
            init_hours=[0, 12],
            checkpoint_path=checkpoint_path,
            report_path=report_path,
        )
        second_result = service.run_forecast_history_backfill(
            lookback_days=0,
            init_hours=[0, 12],
            checkpoint_path=checkpoint_path,
            report_path=report_path,
        )
        stored_rows = forecast_repo.list_feature_snapshots()

    assert first_result.fetched_runs == 2
    assert second_result.fetched_runs == 0
    assert second_result.skipped_existing_runs == 2
    assert persisting_service.calls == 2
    assert len(stored_rows) == 2
    assert checkpoint_path.exists()
    assert report_path.exists()
