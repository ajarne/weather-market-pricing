"""Tests for the quantile regression probability model."""

import math

import numpy as np
import pandas as pd

from weather_polymarket_bot.domain.enums import TemperatureUnit
from weather_polymarket_bot.domain.models import RoundingSpec, TemperatureBucket
from weather_polymarket_bot.models.calibration.quantile_probability_model import (
    QuantileProbabilityModel,
)


def _make_training_data(n: int = 60, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic training data with a known bias pattern."""
    rng = np.random.default_rng(seed)
    forecast_temps = rng.uniform(20.0, 35.0, n)
    lead_times = rng.choice([6.0, 12.0, 24.0, 48.0], n)
    months = rng.choice([6.0, 7.0, 8.0], n)
    # Realized = forecast + small bias + noise (deliberately skewed warm).
    realized = forecast_temps + 0.8 + rng.normal(0, 1.5, n)
    return pd.DataFrame(
        {
            "forecast_max_temp_c": forecast_temps,
            "lead_time_hours": lead_times,
            "month": months,
            "station_code": "LEMD",
            "lead_time_bucket": ["24_48h"] * n,
            "observed_max_temperature_c": realized,
        }
    )


def _make_buckets() -> list[TemperatureBucket]:
    return [
        TemperatureBucket(
            outcome_name="<27C",
            display_label="<27C",
            upper_bound=27.0,
            upper_inclusive=False,
            unit=TemperatureUnit.CELSIUS,
        ),
        TemperatureBucket(
            outcome_name="27-29C",
            display_label="27-29C",
            lower_bound=27.0,
            upper_bound=29.0,
            lower_inclusive=True,
            upper_inclusive=False,
            unit=TemperatureUnit.CELSIUS,
        ),
        TemperatureBucket(
            outcome_name="29-31C",
            display_label="29-31C",
            lower_bound=29.0,
            upper_bound=31.0,
            lower_inclusive=True,
            upper_inclusive=False,
            unit=TemperatureUnit.CELSIUS,
        ),
        TemperatureBucket(
            outcome_name="31C+",
            display_label="31C+",
            lower_bound=31.0,
            lower_inclusive=True,
            unit=TemperatureUnit.CELSIUS,
        ),
    ]


def test_quantile_model_fits_and_predicts() -> None:
    frame = _make_training_data()
    model = QuantileProbabilityModel().fit(
        frame,
        feature_columns=["forecast_max_temp_c", "lead_time_hours", "month"],
        target_column="observed_max_temperature_c",
    )
    assert model.is_fitted
    assert len(model.quantile_regressors) == 19  # default 5..95 step 5

    quantiles = model.predict_quantiles(
        {"forecast_max_temp_c": 28.0, "lead_time_hours": 24.0, "month": 7.0,
         "station_code": "LEMD", "lead_time_bucket": "24_48h"}
    )
    assert len(quantiles) == 19
    # Quantiles should be monotonically non-decreasing.
    values = list(quantiles.values())
    for i in range(len(values) - 1):
        assert values[i] <= values[i + 1] + 1e-9, f"Quantile {i} > {i + 1}"


def test_quantile_model_bucket_probabilities_sum_to_one() -> None:
    frame = _make_training_data()
    model = QuantileProbabilityModel().fit(
        frame,
        feature_columns=["forecast_max_temp_c", "lead_time_hours", "month"],
        target_column="observed_max_temperature_c",
    )
    buckets = _make_buckets()
    probabilities = model.price_buckets(
        {"forecast_max_temp_c": 28.0, "lead_time_hours": 24.0, "month": 7.0,
         "station_code": "LEMD", "lead_time_bucket": "24_48h"},
        buckets,
    )
    total = sum(probabilities.values())
    assert math.isclose(total, 1.0, rel_tol=1e-6), f"Total={total}"
    assert all(p >= 0 for p in probabilities.values())


def test_quantile_model_predict_distribution_returns_valid() -> None:
    frame = _make_training_data()
    model = QuantileProbabilityModel().fit(
        frame,
        feature_columns=["forecast_max_temp_c", "lead_time_hours", "month"],
        target_column="observed_max_temperature_c",
    )
    dist = model.predict_distribution(
        {"forecast_max_temp_c": 30.0, "lead_time_hours": 12.0, "month": 8.0,
         "station_code": "LEMD", "lead_time_bucket": "12_24h"}
    )
    assert dist.std > 0
    assert len(dist.residual_samples) == 19


def test_quantile_model_warm_forecast_shifts_probabilities() -> None:
    """A 34°C forecast should put most probability in the 31C+ bucket."""
    frame = _make_training_data(n=100)
    model = QuantileProbabilityModel().fit(
        frame,
        feature_columns=["forecast_max_temp_c", "lead_time_hours", "month"],
        target_column="observed_max_temperature_c",
    )
    buckets = _make_buckets()
    warm_probs = model.price_buckets(
        {"forecast_max_temp_c": 34.0, "lead_time_hours": 24.0, "month": 7.0,
         "station_code": "LEMD", "lead_time_bucket": "24_48h"},
        buckets,
    )
    cool_probs = model.price_buckets(
        {"forecast_max_temp_c": 24.0, "lead_time_hours": 24.0, "month": 7.0,
         "station_code": "LEMD", "lead_time_bucket": "24_48h"},
        buckets,
    )
    # Warm forecast should assign more to 31C+ than cool forecast.
    assert warm_probs["31C+"] > cool_probs["31C+"]
    # Cool forecast should assign more to <27C.
    assert cool_probs["<27C"] > warm_probs["<27C"]


def test_quantile_model_mode_name_and_variant() -> None:
    model = QuantileProbabilityModel()
    assert model.mode_name == "calibrated_quantile_regression"
    assert model.model_variant == "quantile_regression"


def test_quantile_model_inspect_regime() -> None:
    frame = _make_training_data()
    model = QuantileProbabilityModel().fit(
        frame,
        feature_columns=["forecast_max_temp_c", "lead_time_hours", "month"],
        target_column="observed_max_temperature_c",
    )
    info = model.inspect_regime(
        {"forecast_max_temp_c": 28.0, "lead_time_hours": 24.0, "month": 7.0,
         "station_code": "LEMD", "lead_time_bucket": "24_48h"}
    )
    assert info["selected_model_variant"] == "quantile_regression"
    assert "calibration_quality_flag" in info


def test_quantile_model_with_categorical_features() -> None:
    frame = _make_training_data()
    model = QuantileProbabilityModel().fit(
        frame,
        feature_columns=["forecast_max_temp_c", "lead_time_hours", "month", "station_code"],
        target_column="observed_max_temperature_c",
        categorical_feature_columns=["station_code"],
    )
    assert model.is_fitted
    assert "station_code" in model.categorical_feature_columns
    probs = model.price_buckets(
        {"forecast_max_temp_c": 28.0, "lead_time_hours": 24.0, "month": 7.0,
         "station_code": "LEMD", "lead_time_bucket": "24_48h"},
        _make_buckets(),
    )
    assert math.isclose(sum(probs.values()), 1.0, rel_tol=1e-6)


def test_quantile_model_save_and_load(tmp_path) -> None:
    frame = _make_training_data()
    model = QuantileProbabilityModel().fit(
        frame,
        feature_columns=["forecast_max_temp_c", "lead_time_hours", "month"],
        target_column="observed_max_temperature_c",
    )
    path = tmp_path / "quantile_model.pkl"
    model.save(path)
    loaded = QuantileProbabilityModel.load(path)
    assert loaded.is_fitted
    assert len(loaded.quantile_regressors) == len(model.quantile_regressors)

    original_probs = model.price_buckets(
        {"forecast_max_temp_c": 28.0, "lead_time_hours": 24.0, "month": 7.0,
         "station_code": "LEMD", "lead_time_bucket": "24_48h"},
        _make_buckets(),
    )
    loaded_probs = loaded.price_buckets(
        {"forecast_max_temp_c": 28.0, "lead_time_hours": 24.0, "month": 7.0,
         "station_code": "LEMD", "lead_time_bucket": "24_48h"},
        _make_buckets(),
    )
    for key in original_probs:
        assert math.isclose(original_probs[key], loaded_probs[key], rel_tol=1e-6)


def test_quantile_model_monotonicity_enforcement() -> None:
    """Test that quantile crossing is repaired by isotonic enforcement."""
    result = QuantileProbabilityModel._enforce_monotonicity(
        {0.1: 25.0, 0.3: 24.0, 0.5: 26.0, 0.7: 27.0, 0.9: 28.0}
    )
    values = [result[k] for k in sorted(result.keys())]
    for i in range(len(values) - 1):
        assert values[i] <= values[i + 1]


def test_quantile_model_interpolate_cdf_boundary_cases() -> None:
    quantile_values = {0.1: 20.0, 0.3: 25.0, 0.5: 28.0, 0.7: 30.0, 0.9: 33.0}

    # Below lowest quantile → 0.0
    assert QuantileProbabilityModel._interpolate_cdf(quantile_values, 15.0) == 0.0
    # Above highest quantile → 1.0
    assert QuantileProbabilityModel._interpolate_cdf(quantile_values, 40.0) == 1.0
    # At exact quantile point
    cdf_at_28 = QuantileProbabilityModel._interpolate_cdf(quantile_values, 28.0)
    assert math.isclose(cdf_at_28, 0.5, abs_tol=0.01)


def test_unfitted_model_raises_on_predict() -> None:
    model = QuantileProbabilityModel()
    try:
        model.predict_quantiles({"forecast_max_temp_c": 28.0})
        assert False, "Should have raised RuntimeError"
    except RuntimeError:
        pass


def test_quantile_model_diagnostics() -> None:
    frame = _make_training_data()
    model = QuantileProbabilityModel().fit(
        frame,
        feature_columns=["forecast_max_temp_c", "lead_time_hours", "month"],
        target_column="observed_max_temperature_c",
    )
    assert "median_rmse" in model.fit_diagnostics
    assert "median_mae" in model.fit_diagnostics
    assert model.fit_diagnostics["training_rows"] == len(frame)
    assert model.fit_diagnostics["quantile_count"] == 19
