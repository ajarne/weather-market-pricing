from datetime import date, datetime

from weather_polymarket_bot.domain.enums import MarketStatus
from weather_polymarket_bot.domain.models import (
    FeatureSnapshot,
    ForecastPoint,
    ForecastRun,
    MarketRules,
    Station,
    WeatherMarket,
)
from weather_polymarket_bot.services.forecast_service import ForecastService


class _FakeForecastRepository:
    def __init__(self, latest_run: ForecastRun | None) -> None:
        self.latest_run = latest_run

    def save_forecast_run(self, run: ForecastRun) -> ForecastRun:
        self.latest_run = run
        return run

    def latest_forecast(self, market_group_id: str) -> ForecastRun | None:
        return self.latest_run

    def save_feature_snapshot(self, snapshot: FeatureSnapshot) -> FeatureSnapshot:
        return snapshot


class _FakeObservationRepository:
    def list_observations(self, station_code: str | None = None) -> list[object]:
        return []


class _FakeGraphCastRunner:
    def __init__(self, replacement_run: ForecastRun) -> None:
        self.replacement_run = replacement_run
        self.fetch_calls = 0

    def fetch_station_forecast(
        self,
        *,
        market_group_id: str,
        station: Station,
        target_date: date,
        init_time: datetime | None = None,
    ) -> ForecastRun:
        self.fetch_calls += 1
        return self.replacement_run

    def is_current_source_run(self, run: ForecastRun) -> bool:
        return run.source_model == self.replacement_run.source_model


class _FakeFeatureExtractor:
    def build_feature_snapshot(
        self,
        *,
        market_group_id: str,
        station: Station,
        target_date: date,
        forecast_run: ForecastRun,
        previous_forecast_run: ForecastRun | None = None,
        recent_observations: list[object] | None = None,
    ) -> FeatureSnapshot:
        return FeatureSnapshot(
            market_group_id=market_group_id,
            station_code=station.station_code,
            target_date=target_date,
            init_time=forecast_run.init_time,
            features={"forecast_max_temp_c": 25.0, "lead_time_hours": forecast_run.lead_time_hours},
            metadata={"source_model": forecast_run.source_model},
        )


def test_forecast_service_refreshes_stale_forecast_source() -> None:
    stale_run = ForecastRun(
        market_group_id="miami-2026-03-30",
        station_code="KMIA",
        init_time=datetime(2026, 3, 30, 0, 0),
        valid_times=[datetime(2026, 3, 30, 0, 0)],
        source_model="mock_graphcast",
        source_version="v1",
        grid_resolution_deg=0.25,
        lead_time_hours=12.0,
        forecast_points=[
            ForecastPoint(
                lat=25.8,
                lon=-80.3,
                valid_time=datetime(2026, 3, 30, 0, 0),
                temperature_c=24.0,
            )
        ],
        metadata={"adapter": "mock"},
    )
    live_run = stale_run.model_copy(
        update={
            "source_model": "open_meteo_gfs_graphcast025",
            "metadata": {"adapter": "open_meteo_graphcast"},
        }
    )
    market = WeatherMarket(
        market_group_id="miami-2026-03-30",
        question="Highest temperature in Miami on March 30?",
        status=MarketStatus.PARSED,
        parsed_rules=MarketRules(
            city="Miami",
            target_date=date(2026, 3, 30),
            station=Station(
                station_code="KMIA",
                name="Miami Intl Airport Station",
                lat=25.7959,
                lon=-80.2871,
                timezone="America/New_York",
            ),
        ),
    )
    forecast_service = ForecastService(
        forecast_repository=_FakeForecastRepository(stale_run),
        observation_repository=_FakeObservationRepository(),
        graphcast_runner=_FakeGraphCastRunner(live_run),
        feature_extractor=_FakeFeatureExtractor(),
    )

    snapshot = forecast_service.compute_features(market)

    assert snapshot.metadata["source_model"] == "open_meteo_gfs_graphcast025"
    assert snapshot.init_time == live_run.init_time
