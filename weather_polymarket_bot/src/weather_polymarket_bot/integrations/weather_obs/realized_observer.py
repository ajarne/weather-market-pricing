"""Historical realized-observation adapters for settlement-compatible station days."""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
from dateutil import parser as date_parser

from weather_polymarket_bot.domain.enums import TemperatureUnit
from weather_polymarket_bot.domain.models import HistoricalObservation, MarketRules, Station
from weather_polymarket_bot.integrations.geospatial.timezone_utils import to_local_datetime
from weather_polymarket_bot.integrations.weather_obs.weather_gov_scraper import (
    WeatherGovTimeseriesScraper,
)
from weather_polymarket_bot.integrations.weather_obs.wunderground_scraper import WundergroundScraper
from weather_polymarket_bot.utils.temperature import to_celsius

logger = logging.getLogger(__name__)


class BaseRealizedObservationAdapter(ABC):
    """Interface for fetching finalized station-day realized observations."""

    @abstractmethod
    def fetch_daily_observation(
        self,
        *,
        station: Station,
        market_rules: MarketRules,
        observed_date: date,
    ) -> HistoricalObservation | None:
        raise NotImplementedError


class WundergroundRealizedObservationAdapter(BaseRealizedObservationAdapter):
    """Fetch realized station-day maxima from Wunderground history pages."""

    def __init__(self, scraper: WundergroundScraper | None = None) -> None:
        self.scraper = scraper or WundergroundScraper()

    def fetch_daily_observation(
        self,
        *,
        station: Station,
        market_rules: MarketRules,
        observed_date: date,
    ) -> HistoricalObservation | None:
        source_url = market_rules.settlement_source_url or station.source_page
        if not source_url:
            return None
        history_url = self.scraper.build_history_url(source_url, observed_date)
        retrieval_time = datetime.utcnow()
        attempted_station_ids = [station.station_code]
        try:
            api_key = os.environ.get("WPB_WEATHER_COM_KEY")
            if not api_key:
                return None
            html = self.scraper.fetch_html(history_url)
            candidate_station_ids = self.scraper.extract_history_station_candidates(
                html,
                station.station_code,
            )
            attempted_station_ids = candidate_station_ids
            for candidate_station_id in candidate_station_ids:
                payload = self.scraper.fetch_optional_json(
                    self.scraper.build_history_api_url(
                        candidate_station_id,
                        observed_date,
                        unit=market_rules.unit,
                        api_key=api_key,
                    )
                )
                max_temperature = (
                    self.scraper.extract_daily_max_temperature_from_history_payload(
                        payload,
                        market_rules.unit,
                    )
                )
                if max_temperature is None:
                    continue
                parsing_status = (
                    "exact_station_history_api"
                    if candidate_station_id == station.station_code
                    else "wunderground_pws_history_fallback"
                )
                return HistoricalObservation(
                    station_code=station.station_code,
                    observed_date=observed_date,
                    max_temperature=float(max_temperature),
                    unit=market_rules.unit,
                    source_name="wunderground_weather_com_history_api",
                    source_url=history_url,
                    retrieval_time=retrieval_time,
                    parsing_status=parsing_status,
                    confidence=1.0 if candidate_station_id == station.station_code else 0.75,
                    raw_payload={
                        "source_family": "wunderground",
                        "history_url": history_url,
                        "history_station_id": candidate_station_id,
                        "attempted_station_ids": attempted_station_ids,
                    },
                )
        except Exception:  # pragma: no cover - defensive around third-party HTML
            logger.warning(
                "Failed to fetch Wunderground realized observation",
                extra={
                    "station_code": station.station_code,
                    "observed_date": observed_date.isoformat(),
                    "history_url": history_url,
                    "attempted_station_ids": attempted_station_ids,
                },
                exc_info=True,
            )
            return None
        logger.info(
            "No Wunderground realized observation found",
            extra={
                "station_code": station.station_code,
                "observed_date": observed_date.isoformat(),
                "history_url": history_url,
                "attempted_station_ids": attempted_station_ids,
            },
        )
        return None


class WeatherGovRealizedObservationAdapter(BaseRealizedObservationAdapter):
    """Fetch realized station-day maxima from WRH weather.gov station pages."""

    def __init__(self, scraper: WeatherGovTimeseriesScraper | None = None) -> None:
        self.scraper = scraper or WeatherGovTimeseriesScraper()

    def fetch_daily_observation(
        self,
        *,
        station: Station,
        market_rules: MarketRules,
        observed_date: date,
    ) -> HistoricalObservation | None:
        source_url = market_rules.settlement_source_url or station.source_page
        if not source_url:
            return None
        start_local = datetime.combine(observed_date, time.min)
        end_local = datetime.combine(observed_date, time.max.replace(microsecond=0))
        try:
            token = os.environ.get("WPB_SYNOPTIC_TOKEN")
            if not token:
                return None
            timeseries_url = self.scraper.build_historical_timeseries_url(
                station.station_code,
                token,
                start_local=start_local,
                end_local=end_local,
            )
            payload = self.scraper.fetch_json(
                timeseries_url,
                headers=self.scraper.build_request_headers(source_url),
            )
            max_temperature_f = self._extract_station_day_max_f(payload, observed_date)
        except Exception:  # pragma: no cover - defensive around third-party APIs
            logger.warning(
                "Failed to fetch weather.gov realized observation",
                extra={
                    "station_code": station.station_code,
                    "observed_date": observed_date.isoformat(),
                    "source_url": source_url,
                },
                exc_info=True,
            )
            return None
        if max_temperature_f is None:
            return None
        return HistoricalObservation(
            station_code=station.station_code,
            observed_date=observed_date,
            max_temperature=float(max_temperature_f),
            unit=TemperatureUnit.FAHRENHEIT,
            source_name="weather_gov_wrh_timeseries",
            source_url=source_url,
            retrieval_time=datetime.utcnow(),
            parsing_status="weather_gov_timeseries",
            confidence=1.0,
            raw_payload={"source_family": "weather.gov", "station_code": station.station_code},
        )

    @staticmethod
    def _extract_station_day_max_f(payload: object, observed_date: date) -> float | None:
        if not isinstance(payload, dict):
            return None
        stations = payload.get("STATION")
        if not isinstance(stations, list) or not stations:
            return None
        observations = stations[0].get("OBSERVATIONS")
        if not isinstance(observations, dict):
            return None
        timestamps = observations.get("date_time")
        temperatures = observations.get("air_temp_set_1")
        if not isinstance(timestamps, list) or not isinstance(temperatures, list):
            return None

        observed_values_f: list[float] = []
        for raw_timestamp, raw_temperature in zip(timestamps, temperatures, strict=False):
            if not isinstance(raw_timestamp, str):
                continue
            parsed_dt = date_parser.isoparse(raw_timestamp)
            if parsed_dt.date() != observed_date:
                continue
            try:
                observed_values_f.append(float(raw_temperature))
            except (TypeError, ValueError):
                continue
        return max(observed_values_f) if observed_values_f else None


class SettlementRealizedObservationObserver:
    """Route realized-observation fetches to the correct settlement-source adapter."""

    def __init__(
        self,
        *,
        wunderground_adapter: WundergroundRealizedObservationAdapter | None = None,
        weather_gov_adapter: WeatherGovRealizedObservationAdapter | None = None,
    ) -> None:
        self.wunderground_adapter = wunderground_adapter or WundergroundRealizedObservationAdapter()
        self.weather_gov_adapter = weather_gov_adapter or WeatherGovRealizedObservationAdapter()

    def fetch_daily_observation(
        self,
        *,
        station: Station,
        market_rules: MarketRules,
        observed_date: date,
    ) -> HistoricalObservation | None:
        source_url = (market_rules.settlement_source_url or station.source_page or "").lower()
        if "wunderground.com" in source_url:
            return self.wunderground_adapter.fetch_daily_observation(
                station=station,
                market_rules=market_rules,
                observed_date=observed_date,
            )
        if "weather.gov/wrh/timeseries" in source_url:
            return self.weather_gov_adapter.fetch_daily_observation(
                station=station,
                market_rules=market_rules,
                observed_date=observed_date,
            )
        return None


class CsvObservationLoader:
    """Load realized observations from daily-max CSVs or timestamped observation CSVs."""

    def load_csv(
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
        frame = pd.read_csv(path)
        self._validate_columns(
            frame,
            station_code=station_code,
            station_code_column=station_code_column,
            date_column=date_column,
            value_column=value_column,
            timestamp_column=timestamp_column,
            unit_column=unit_column,
        )
        if timestamp_column and timestamp_column in frame.columns:
            return self._load_timestamped_csv(
                frame,
                station_code=station_code,
                timezone_name=timezone_name,
                unit=unit,
                station_code_column=station_code_column,
                timestamp_column=timestamp_column,
                timezone_column=timezone_column,
                value_column=value_column,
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
        frame[date_column] = pd.to_datetime(frame[date_column]).dt.date
        observations: list[HistoricalObservation] = []
        for _, row in frame.iterrows():
            row_station_code = station_code or str(row.get(station_code_column, "")).strip()
            if not row_station_code:
                raise ValueError(
                    "CSV row is missing station_code and no station_code override was provided"
                )
            observations.append(
                HistoricalObservation(
                    station_code=row_station_code,
                    observed_date=row[date_column],
                    max_temperature=float(row[value_column]),
                    unit=self._row_unit(row, default_unit=unit, unit_column=unit_column),
                    source_name=self._row_optional_str(
                        row,
                        column=source_name_column,
                        fallback=source_name,
                    ),
                    source_url=self._row_optional_str(
                        row,
                        column=source_url_column,
                        fallback=source_url,
                    ),
                    retrieval_time=datetime.utcnow(),
                    parsing_status=self._row_optional_str(
                        row,
                        column=parsing_status_column,
                        fallback=parsing_status,
                    ),
                    confidence=self._row_optional_float(
                        row,
                        column=confidence_column,
                        fallback=confidence,
                    ),
                    raw_payload=row.to_dict(),
                )
            )
        return observations

    def _load_timestamped_csv(
        self,
        frame: pd.DataFrame,
        *,
        station_code: str | None,
        timezone_name: str,
        unit: TemperatureUnit,
        station_code_column: str,
        timestamp_column: str,
        timezone_column: str | None,
        value_column: str,
        unit_column: str | None,
        source_name: str | None,
        source_name_column: str | None,
        source_url: str | None,
        source_url_column: str | None,
        confidence: float | None,
        confidence_column: str | None,
        parsing_status: str | None,
        parsing_status_column: str | None,
    ) -> list[HistoricalObservation]:
        records: list[dict[str, object]] = []
        for _, row in frame.iterrows():
            row_station_code = station_code or str(row.get(station_code_column, "")).strip()
            if not row_station_code:
                raise ValueError(
                    "CSV row is missing station_code and no station_code override was provided"
                )
            parsed_timestamp = date_parser.isoparse(str(row[timestamp_column]))
            row_timezone = timezone_name
            if timezone_column and row.get(timezone_column):
                row_timezone = str(row[timezone_column])
            local_date = to_local_datetime(parsed_timestamp, row_timezone).date()
            records.append(
                {
                    "station_code": row_station_code,
                    "observed_date": local_date,
                    "max_temperature_c": to_celsius(
                        float(row[value_column]),
                        self._row_unit(row, default_unit=unit, unit_column=unit_column),
                    ),
                    "source_name": self._row_optional_str(
                        row,
                        column=source_name_column,
                        fallback=source_name,
                    ),
                    "source_url": self._row_optional_str(
                        row,
                        column=source_url_column,
                        fallback=source_url,
                    ),
                    "confidence": self._row_optional_float(
                        row,
                        column=confidence_column,
                        fallback=confidence,
                    ),
                    "parsing_status": self._row_optional_str(
                        row,
                        column=parsing_status_column,
                        fallback=parsing_status,
                    ),
                    "raw_payload": row.to_dict(),
                }
            )
        grouped = (
            pd.DataFrame.from_records(records)
            .groupby(["station_code", "observed_date"], as_index=False)
            .agg(
                max_temperature_c=("max_temperature_c", "max"),
                source_name=("source_name", "last"),
                source_url=("source_url", "last"),
                confidence=("confidence", "last"),
                parsing_status=("parsing_status", "last"),
                raw_payload=("raw_payload", "last"),
            )
        )
        return [
            HistoricalObservation(
                station_code=str(row["station_code"]),
                observed_date=row["observed_date"],
                max_temperature=float(row["max_temperature_c"]),
                unit=TemperatureUnit.CELSIUS,
                source_name=row["source_name"] if pd.notna(row["source_name"]) else source_name,
                source_url=row["source_url"] if pd.notna(row["source_url"]) else source_url,
                retrieval_time=datetime.utcnow(),
                parsing_status=row["parsing_status"]
                if pd.notna(row["parsing_status"])
                else parsing_status,
                confidence=float(row["confidence"]) if pd.notna(row["confidence"]) else confidence,
                raw_payload=row["raw_payload"] if isinstance(row["raw_payload"], dict) else {},
            )
            for _, row in grouped.iterrows()
        ]

    @staticmethod
    def _validate_columns(
        frame: pd.DataFrame,
        *,
        station_code: str | None,
        station_code_column: str,
        date_column: str,
        value_column: str,
        timestamp_column: str | None,
        unit_column: str | None,
    ) -> None:
        required = {value_column, timestamp_column or date_column}
        if station_code is None:
            required.add(station_code_column)
        if unit_column:
            required.add(unit_column)
        missing = [column for column in sorted(required) if column not in frame.columns]
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")

    @staticmethod
    def _row_optional_str(
        row: pd.Series,
        *,
        column: str | None,
        fallback: str | None,
    ) -> str | None:
        if column and column in row.index and pd.notna(row[column]):
            text = str(row[column]).strip()
            return text or fallback
        return fallback

    @staticmethod
    def _row_optional_float(
        row: pd.Series,
        *,
        column: str | None,
        fallback: float | None,
    ) -> float | None:
        if column and column in row.index and pd.notna(row[column]):
            return float(row[column])
        return fallback

    @staticmethod
    def _row_unit(
        row: pd.Series,
        *,
        default_unit: TemperatureUnit,
        unit_column: str | None,
    ) -> TemperatureUnit:
        if unit_column and unit_column in row.index and pd.notna(row[unit_column]):
            return TemperatureUnit(str(row[unit_column]).strip().upper())
        return default_unit
