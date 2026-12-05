"""Interpolation helpers for gridded weather forecasts."""

from __future__ import annotations

import math
from typing import Any


def _point_value(point: Any, key: str) -> float:
    if isinstance(point, dict):
        return float(point[key])
    return float(getattr(point, key))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers."""

    radius_km = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    )
    return 2 * radius_km * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def nearest_neighbor(
    points: list[Any],
    *,
    target_lat: float,
    target_lon: float,
    value_key: str,
) -> float:
    """Nearest-neighbor interpolation."""

    nearest = min(
        points,
        key=lambda point: haversine_km(
            _point_value(point, "lat"),
            _point_value(point, "lon"),
            target_lat,
            target_lon,
        ),
    )
    return _point_value(nearest, value_key)


def inverse_distance_weighting(
    points: list[Any],
    *,
    target_lat: float,
    target_lon: float,
    value_key: str,
    power: float = 2.0,
) -> float:
    """Inverse-distance weighted interpolation."""

    weighted_sum = 0.0
    total_weight = 0.0
    for point in points:
        distance = haversine_km(
            _point_value(point, "lat"),
            _point_value(point, "lon"),
            target_lat,
            target_lon,
        )
        if distance == 0:
            return _point_value(point, value_key)
        weight = 1.0 / (distance**power)
        weighted_sum += weight * _point_value(point, value_key)
        total_weight += weight
    if total_weight == 0:
        raise ValueError("No points available for interpolation")
    return weighted_sum / total_weight
