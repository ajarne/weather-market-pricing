"""GraphCast forecast runner with Open-Meteo HTTP adapter."""

from __future__ import annotations

import time as _time
from datetime import UTC, date, datetime, timedelta
from math import ceil
from typing import Any, Callable

import httpx

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.domain.enums import ForecastSource
from weather_polymarket_bot.domain.models import ForecastPoint, ForecastRun, Station


class OpenMeteoGraphCastAdapter:
    """Fetch GraphCast forecasts from the Open-Meteo API."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float = 20.0,
        station_buffer_degrees: float = 0.25,
        retry_attempts: int = 3,
        request_delay_seconds: float = 0.1,
        max_request_delay_seconds: float = 10.0,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.station_buffer_degrees = station_buffer_degrees
        self.retry_attempts = retry_attempts
        self.request_delay_seconds = request_delay_seconds
        self.max_request_delay_seconds = max_request_delay_seconds
        self.client = client or httpx.Client(timeout=timeout_seconds)
        self.sleep = sleep or _time.sleep
        self._rate_limit_events = 0
        self._retry_events = 0
        self._current_request_delay = request_delay_seconds

    def fetch_station_forecast(
        self,
        *,
        market_group_id: str,
        station: Station,
        target_date: date,
        init_time: datetime | None = None,
    ) -> ForecastRun:
        if station.lat is None or station.lon is None:
            raise ValueError(
                f"Station {station.station_code} must have latitude and longitude coordinates"
            )

        params = self._build_params(station, target_date, init_time)
        data = self._fetch_with_retry(params, init_time)
        return self._parse_response(
            data,
            market_group_id=market_group_id,
            station=station,
            target_date=target_date,
            init_time=init_time,
        )

    def runtime_stats(self) -> dict[str, object]:
        return {
            "rate_limit_events": self._rate_limit_events,
            "retry_events": self._retry_events,
            "current_request_delay_seconds": self._current_request_delay,
        }

    def _build_params(
        self,
        station: Station,
        target_date: date,
        init_time: datetime | None,
    ) -> dict[str, str]:
        lat = station.lat
        lon = station.lon
        buf = self.station_buffer_degrees

        latitudes = [lat]
        longitudes = [lon]
        if buf > 0:
            latitudes.extend([lat + buf, lat - buf])
            longitudes.extend([lon + buf, lon - buf])

        params: dict[str, str] = {
            "latitude": ",".join(str(v) for v in latitudes),
            "longitude": ",".join(str(v) for v in longitudes),
            "hourly": "temperature_2m",
            "models": self.model,
            "cell_selection": "land",
        }

        # previous-runs API doesn't support 'run' param — always use date range
        is_previous_runs = "previous-runs-api" in self.base_url

        if init_time is not None and not is_previous_runs:
            run_str = init_time.strftime("%Y-%m-%dT%H:%M")
            # Request through end of target date + 12h buffer to ensure full coverage,
            # rounded up to nearest 6h block (matching Open-Meteo's temporal resolution).
            target_end = datetime(
                target_date.year, target_date.month, target_date.day,
                tzinfo=UTC,
            ) + timedelta(days=1, hours=12)
            raw_hours = (target_end - init_time).total_seconds() / 3600.0
            hours_ahead = max(6, int(ceil(raw_hours / 6.0) * 6))
            params["run"] = run_str
            params["forecast_hours"] = str(hours_ahead)
        else:
            params["start_date"] = target_date.isoformat()
            params["end_date"] = target_date.isoformat()

        return params

    def _fetch_with_retry(
        self,
        params: dict[str, str],
        init_time: datetime | None,
    ) -> list[dict[str, Any]]:
        url = self.base_url
        is_previous_runs = "previous-runs-api" in self.base_url
        if init_time is not None and not is_previous_runs:
            url = self.base_url.replace("/v1/gfs", "/v1/forecast")
            if "/v1/forecast" not in url:
                url = url.rstrip("/") + "/forecast"

        last_error: Exception | None = None
        for attempt in range(self.retry_attempts):
            try:
                if self._current_request_delay > 0:
                    self.sleep(self._current_request_delay)
                response = self.client.get(url, params=params)
                if response.status_code == 429:
                    self._rate_limit_events += 1
                    self._retry_events += 1
                    retry_after = float(response.headers.get("Retry-After", "1.0"))
                    self._current_request_delay = min(
                        max(self._current_request_delay * 2, retry_after),
                        self.max_request_delay_seconds,
                    )
                    self.sleep(retry_after)
                    continue
                response.raise_for_status()
                data = response.json()
                return data if isinstance(data, list) else [data]
            except httpx.HTTPError as exc:
                self._retry_events += 1
                last_error = exc
                self.sleep(min(self._current_request_delay * (attempt + 1),
                               self.max_request_delay_seconds))

        raise last_error or RuntimeError("Failed to fetch forecast after retries")

    def _parse_response(
        self,
        data: list[dict[str, Any]],
        *,
        market_group_id: str,
        station: Station,
        target_date: date,
        init_time: datetime | None,
    ) -> ForecastRun:
        if not data:
            raise ValueError("Empty response from Open-Meteo")

        primary = data[0]
        hourly = primary.get("hourly", {})
        times_raw = hourly.get("time", [])
        temps_raw = hourly.get("temperature_2m", [])

        # Collect neighbor data from additional grid points (preserve payload order).
        neighbor_keys: list[str] = []
        neighbor_data: dict[str, list[float | None]] = {}
        for extra in data[1:]:
            extra_hourly = extra.get("hourly", {})
            extra_temps = extra_hourly.get("temperature_2m", [])
            key = f"{extra.get('latitude')},{extra.get('longitude')}"
            neighbor_keys.append(key)
            neighbor_data[key] = extra_temps

        points: list[ForecastPoint] = []
        actual_init_time = init_time or datetime(
            target_date.year, target_date.month, target_date.day, tzinfo=UTC
        )
        valid_times: list[datetime] = []

        for idx, (time_str, temp) in enumerate(zip(times_raw, temps_raw, strict=False)):
            if temp is None:
                continue

            vt = datetime.fromisoformat(time_str)
            if vt.tzinfo is None:
                vt = vt.replace(tzinfo=UTC)

            # Filter: skip points before target_date; for init_time queries,
            # include through end of target_date + buffer (matching forecast_hours).
            if init_time is not None:
                if vt.date() < target_date:
                    continue
                cutoff = datetime(
                    target_date.year, target_date.month, target_date.day,
                    tzinfo=UTC,
                ) + timedelta(days=1, hours=12)
                if vt > cutoff:
                    continue
            else:
                if vt.date() != target_date:
                    continue

            neighbor_temps = []
            for key in neighbor_keys:
                n_temps = neighbor_data[key]
                if idx < len(n_temps) and n_temps[idx] is not None:
                    neighbor_temps.append(float(n_temps[idx]))

            valid_times.append(vt)
            points.append(
                ForecastPoint(
                    lat=float(primary.get("latitude", station.lat or 0.0)),
                    lon=float(primary.get("longitude", station.lon or 0.0)),
                    valid_time=vt,
                    temperature_c=float(temp),
                    neighboring_temperatures_c=neighbor_temps,
                )
            )

        lead_time_hours = (
            (valid_times[0] - actual_init_time).total_seconds() / 3600.0
            if valid_times
            else 0.0
        )

        return ForecastRun(
            market_group_id=market_group_id,
            station_code=station.station_code,
            init_time=actual_init_time,
            valid_times=valid_times,
            source_model=f"open_meteo_{self.model}",
            source_version="v1",
            grid_resolution_deg=0.25,
            lead_time_hours=lead_time_hours,
            forecast_points=points,
            metadata={
                "adapter": "open_meteo_graphcast",
                "native_temporal_resolution_hours": 6,
                "model": self.model,
                "station_buffer_degrees": self.station_buffer_degrees,
            },
        )


class GraphCastRunner:
    """Top-level runner that selects the appropriate forecast adapter."""

    def __init__(self, settings: AppSettings, runtime_config: RuntimeConfig | None = None) -> None:
        self.settings = settings
        self.runtime_config = runtime_config
        self.adapter = self._build_adapter(settings)

    def fetch_station_forecast(
        self,
        *,
        market_group_id: str,
        station: Station,
        target_date: date,
        init_time: datetime | None = None,
    ) -> ForecastRun:
        return self.adapter.fetch_station_forecast(
            market_group_id=market_group_id,
            station=station,
            target_date=target_date,
            init_time=init_time,
        )

    def is_current_source_run(self, run: ForecastRun) -> bool:
        expected_sources = self.current_source_values()
        return run.source_model in expected_sources

    def current_source_values(self) -> list[str]:
        if self.settings.forecast_source == ForecastSource.GRAPHCAST_GFS:
            return [f"open_meteo_{self.settings.open_meteo_model}"]
        if self.settings.forecast_source == ForecastSource.MOCK_GRAPHCAST:
            return ["mock_graphcast"]
        return [self.settings.forecast_source.value]

    def runtime_stats(self) -> dict[str, object]:
        if hasattr(self.adapter, "runtime_stats"):
            return self.adapter.runtime_stats()
        return {}

    @staticmethod
    def _build_adapter(settings: AppSettings) -> OpenMeteoGraphCastAdapter:
        return OpenMeteoGraphCastAdapter(
            base_url=settings.open_meteo_base_url,
            model=settings.open_meteo_model,
            timeout_seconds=settings.request_timeout_seconds,
            station_buffer_degrees=0.25,
            retry_attempts=settings.max_retries,
            request_delay_seconds=getattr(settings, "backfill_request_delay_seconds", 0.25),
            max_request_delay_seconds=getattr(
                settings, "backfill_max_request_delay_seconds", 10.0
            ),
        )
