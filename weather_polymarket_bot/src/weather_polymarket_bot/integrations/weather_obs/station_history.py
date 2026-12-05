"""Ingestion helpers for station-day observed maximum temperatures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from weather_polymarket_bot.domain.enums import TemperatureUnit
from weather_polymarket_bot.domain.models import FeatureSnapshot, HistoricalObservation
from weather_polymarket_bot.integrations.weather_obs.realized_observer import CsvObservationLoader
from weather_polymarket_bot.utils.temperature import observation_temperature_c


class StationHistoryLoader:
    """Load and align settlement-compatible station histories."""

    @staticmethod
    def load_csv(
        path: str | Path,
        *,
        station_code: str,
        unit: TemperatureUnit = TemperatureUnit.CELSIUS,
        date_column: str = "date",
        value_column: str = "max_temperature",
        source_url: str | None = None,
    ) -> list[HistoricalObservation]:
        return CsvObservationLoader().load_csv(
            path,
            station_code=station_code,
            unit=unit,
            date_column=date_column,
            value_column=value_column,
            source_url=source_url,
        )

    @staticmethod
    def build_training_frame(
        feature_snapshots: list[FeatureSnapshot],
        observations: list[HistoricalObservation],
    ) -> pd.DataFrame:
        feature_frame = pd.DataFrame.from_records(
            [
                {
                    "market_group_id": snapshot.market_group_id,
                    "station_code": snapshot.station_code,
                    "target_date": snapshot.target_date,
                    **snapshot.features,
                }
                for snapshot in feature_snapshots
            ]
        )
        observation_frame = pd.DataFrame.from_records(
            [
                {
                    "station_code": observation.station_code,
                    "target_date": observation.observed_date,
                    "observed_max_temperature_c": observation_temperature_c(observation),
                }
                for observation in observations
            ]
        )
        return feature_frame.merge(
            observation_frame,
            how="inner",
            on=["station_code", "target_date"],
        )
