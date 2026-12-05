"""Helpers for converting between native observation units and Celsius."""

from __future__ import annotations

from weather_polymarket_bot.domain.enums import TemperatureUnit
from weather_polymarket_bot.domain.models import HistoricalObservation


def to_celsius(value: float, unit: TemperatureUnit | str) -> float:
    """Convert a temperature value into Celsius."""

    normalized_unit = unit if isinstance(unit, TemperatureUnit) else TemperatureUnit(unit)
    if normalized_unit == TemperatureUnit.CELSIUS:
        return float(value)
    return (float(value) - 32.0) * 5.0 / 9.0


def from_celsius(value_c: float, unit: TemperatureUnit | str) -> float:
    """Convert a Celsius temperature into a target unit."""

    normalized_unit = unit if isinstance(unit, TemperatureUnit) else TemperatureUnit(unit)
    if normalized_unit == TemperatureUnit.CELSIUS:
        return float(value_c)
    return float(value_c) * 9.0 / 5.0 + 32.0


def observation_temperature_c(observation: HistoricalObservation) -> float:
    """Return an observation's maximum temperature in Celsius."""

    return to_celsius(observation.max_temperature, observation.unit)


def observation_temperature_in_unit(
    observation: HistoricalObservation,
    unit: TemperatureUnit | str,
) -> float:
    """Return an observation's maximum temperature in the requested unit."""

    return from_celsius(observation_temperature_c(observation), unit)
