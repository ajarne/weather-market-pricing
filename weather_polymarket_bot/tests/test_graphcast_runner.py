from datetime import UTC, date, datetime

import httpx
import pytest

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.domain.enums import ForecastSource
from weather_polymarket_bot.domain.models import Station
from weather_polymarket_bot.integrations.graphcast.graphcast_runner import (
    GraphCastRunner,
    OpenMeteoGraphCastAdapter,
)


def test_graphcast_runner_uses_open_meteo_for_graphcast_gfs() -> None:
    settings = AppSettings(
        forecast_source=ForecastSource.GRAPHCAST_GFS,
        graphcast_http_source=None,
    )
    runner = GraphCastRunner(settings, RuntimeConfig())
    assert isinstance(runner.adapter, OpenMeteoGraphCastAdapter)


def test_open_meteo_adapter_builds_station_points_and_neighbors() -> None:
    payload = [
        {
            "latitude": 25.75,
            "longitude": -80.25,
            "hourly": {
                "time": [
                    "2026-03-30T00:00",
                    "2026-03-30T01:00",
                    "2026-03-30T02:00",
                ],
                "temperature_2m": [23.1, 22.9, 22.4],
            },
        },
        {
            "latitude": 26.00,
            "longitude": -80.25,
            "hourly": {
                "time": [
                    "2026-03-30T00:00",
                    "2026-03-30T01:00",
                    "2026-03-30T02:00",
                ],
                "temperature_2m": [22.5, 22.3, 21.8],
            },
        },
        {
            "latitude": 25.50,
            "longitude": -80.25,
            "hourly": {
                "time": [
                    "2026-03-30T00:00",
                    "2026-03-30T01:00",
                    "2026-03-30T02:00",
                ],
                "temperature_2m": [23.4, 23.2, 22.8],
            },
        },
        {
            "latitude": 25.75,
            "longitude": -80.00,
            "hourly": {
                "time": [
                    "2026-03-30T00:00",
                    "2026-03-30T01:00",
                    "2026-03-30T02:00",
                ],
                "temperature_2m": [23.0, 22.8, 22.5],
            },
        },
        {
            "latitude": 25.75,
            "longitude": -80.50,
            "hourly": {
                "time": [
                    "2026-03-30T00:00",
                    "2026-03-30T01:00",
                    "2026-03-30T02:00",
                ],
                "temperature_2m": [23.6, 23.3, 22.9],
            },
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["models"] == "gfs_graphcast025"
        assert request.url.params["cell_selection"] == "land"
        return httpx.Response(200, json=payload)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = OpenMeteoGraphCastAdapter(
        base_url="https://api.open-meteo.com/v1/gfs",
        model="gfs_graphcast025",
        timeout_seconds=20.0,
        station_buffer_degrees=0.25,
        client=client,
    )
    run = adapter.fetch_station_forecast(
        market_group_id="miami-2026-03-30",
        station=Station(
            station_code="KMIA",
            name="Miami Intl Airport Station",
            lat=25.7959,
            lon=-80.2871,
            timezone="America/New_York",
        ),
        target_date=date(2026, 3, 30),
        init_time=None,
    )

    assert run.source_model == "open_meteo_gfs_graphcast025"
    assert run.grid_resolution_deg == 0.25
    assert run.metadata["adapter"] == "open_meteo_graphcast"
    assert run.metadata["native_temporal_resolution_hours"] == 6
    assert len(run.forecast_points) == 3
    assert run.forecast_points[0].neighboring_temperatures_c == [22.5, 23.4, 23.0, 23.6]


def test_open_meteo_adapter_requires_station_coordinates() -> None:
    adapter = OpenMeteoGraphCastAdapter(
        base_url="https://api.open-meteo.com/v1/gfs",
        model="gfs_graphcast025",
        timeout_seconds=20.0,
        station_buffer_degrees=0.25,
    )

    with pytest.raises(ValueError, match="latitude and longitude"):
        adapter.fetch_station_forecast(
            market_group_id="missing-station",
            station=Station(station_code="XXXX", name="Missing coordinates"),
            target_date=date(2026, 3, 30),
            init_time=None,
        )


def test_open_meteo_single_runs_uses_forecast_hours_without_start_end_dates() -> None:
    payload = [
        {
            "latitude": 22.5,
            "longitude": 114.25,
            "hourly": {
                "time": [
                    "2026-03-20T18:00",
                    "2026-03-21T00:00",
                    "2026-03-22T00:00",
                    "2026-03-23T00:00",
                    "2026-03-24T12:00",
                    "2026-03-24T18:00",
                ],
                "temperature_2m": [17.0, 18.0, 20.0, 22.0, 24.0, 25.0],
            },
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/forecast")
        assert request.url.params["run"] == "2026-03-20T18:00"
        assert request.url.params["forecast_hours"] == "90"
        assert "start_date" not in request.url.params
        assert "end_date" not in request.url.params
        return httpx.Response(200, json=payload)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = OpenMeteoGraphCastAdapter(
        base_url="https://api.open-meteo.com/v1/gfs",
        model="gfs_graphcast025",
        timeout_seconds=20.0,
        station_buffer_degrees=0.0,
        client=client,
    )
    run = adapter.fetch_station_forecast(
        market_group_id="hong-kong-2026-03-23",
        station=Station(
            station_code="HONGKONG",
            name="Hong Kong Observatory",
            lat=22.30194,
            lon=114.17417,
            timezone="UTC",
        ),
        target_date=date(2026, 3, 23),
        init_time=datetime(2026, 3, 20, 18, 0, tzinfo=UTC),
    )

    assert [point.valid_time.isoformat() for point in run.forecast_points] == [
        "2026-03-23T00:00:00+00:00",
        "2026-03-24T12:00:00+00:00",
    ]


def test_open_meteo_adapter_skips_null_hourly_temperatures() -> None:
    payload = [
        {
            "latitude": 25.75,
            "longitude": -80.25,
            "hourly": {
                "time": [
                    "2026-03-30T00:00",
                    "2026-03-30T01:00",
                    "2026-03-30T02:00",
                ],
                "temperature_2m": [23.1, None, 22.4],
            },
        },
        {
            "latitude": 26.00,
            "longitude": -80.25,
            "hourly": {
                "time": [
                    "2026-03-30T00:00",
                    "2026-03-30T01:00",
                    "2026-03-30T02:00",
                ],
                "temperature_2m": [22.5, None, 21.8],
            },
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = OpenMeteoGraphCastAdapter(
        base_url="https://api.open-meteo.com/v1/gfs",
        model="gfs_graphcast025",
        timeout_seconds=20.0,
        station_buffer_degrees=0.25,
        client=client,
    )
    run = adapter.fetch_station_forecast(
        market_group_id="miami-2026-03-30",
        station=Station(
            station_code="KMIA",
            name="Miami Intl Airport Station",
            lat=25.7959,
            lon=-80.2871,
            timezone="America/New_York",
        ),
        target_date=date(2026, 3, 30),
        init_time=None,
    )

    assert [point.valid_time.isoformat() for point in run.forecast_points] == [
        "2026-03-30T00:00:00+00:00",
        "2026-03-30T02:00:00+00:00",
    ]


def test_open_meteo_adapter_retries_after_rate_limit() -> None:
    payload = [
        {
            "latitude": 25.75,
            "longitude": -80.25,
            "hourly": {
                "time": [
                    "2026-03-30T00:00",
                    "2026-03-30T01:00",
                ],
                "temperature_2m": [23.1, 22.9],
            },
        }
    ]
    responses = [
        httpx.Response(429, headers={"Retry-After": "0.0"}),
        httpx.Response(200, json=payload),
    ]
    sleep_calls: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = OpenMeteoGraphCastAdapter(
        base_url="https://api.open-meteo.com/v1/gfs",
        model="gfs_graphcast025",
        timeout_seconds=20.0,
        station_buffer_degrees=0.0,
        retry_attempts=3,
        request_delay_seconds=0.0,
        max_request_delay_seconds=1.0,
        client=client,
        sleep=sleep_calls.append,
    )

    run = adapter.fetch_station_forecast(
        market_group_id="miami-2026-03-30",
        station=Station(
            station_code="KMIA",
            name="Miami Intl Airport Station",
            lat=25.7959,
            lon=-80.2871,
            timezone="America/New_York",
        ),
        target_date=date(2026, 3, 30),
        init_time=None,
    )

    assert len(run.forecast_points) == 2
    stats = adapter.runtime_stats()
    assert stats["rate_limit_events"] == 1
    assert stats["retry_events"] >= 1
    assert sleep_calls
