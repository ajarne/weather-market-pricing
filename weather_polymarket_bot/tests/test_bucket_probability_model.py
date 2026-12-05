import math

import pandas as pd

from weather_polymarket_bot.domain.enums import TemperatureUnit
from weather_polymarket_bot.domain.models import RoundingSpec
from weather_polymarket_bot.integrations.polymarket.market_parser import (
    normalize_bucket_label,
)
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)


def test_bucket_probability_model_normalizes_probabilities() -> None:
    frame = pd.DataFrame(
        [
            {
                "forecast_max_temp_c": 27.0,
                "lead_time_hours": 24.0,
                "month": 7.0,
                "station_code": "LEMD",
                "lead_time_bucket": 1,
                "observed_max_temperature_c": 27.5,
            },
            {
                "forecast_max_temp_c": 28.0,
                "lead_time_hours": 24.0,
                "month": 7.0,
                "station_code": "LEMD",
                "lead_time_bucket": 1,
                "observed_max_temperature_c": 28.7,
            },
            {
                "forecast_max_temp_c": 29.0,
                "lead_time_hours": 24.0,
                "month": 7.0,
                "station_code": "LEMD",
                "lead_time_bucket": 1,
                "observed_max_temperature_c": 29.6,
            },
            {
                "forecast_max_temp_c": 30.0,
                "lead_time_hours": 24.0,
                "month": 7.0,
                "station_code": "LEMD",
                "lead_time_bucket": 1,
                "observed_max_temperature_c": 30.8,
            },
        ]
    )
    model = BucketProbabilityModel().fit(
        frame,
        feature_columns=["forecast_max_temp_c", "lead_time_hours", "month"],
        target_column="observed_max_temperature_c",
    )
    distribution = model.predict_distribution(
        {
            "forecast_max_temp_c": 29.4,
            "lead_time_hours": 24.0,
            "month": 7.0,
            "station_code": "LEMD",
            "lead_time_bucket": 1,
        }
    )
    buckets = [
        normalize_bucket_label("28C", TemperatureUnit.CELSIUS),
        normalize_bucket_label("29C", TemperatureUnit.CELSIUS),
        normalize_bucket_label("30C+", TemperatureUnit.CELSIUS),
    ]
    probabilities = model.bucket_probabilities(
        distribution,
        buckets,
        rounding=RoundingSpec(mode="whole_degree", step=1.0),
    )
    assert math.isclose(sum(probabilities.values()), 1.0, rel_tol=1e-6)
    assert probabilities["29C"] > 0


def test_bias_corrected_variant_exposes_distinct_mode_name() -> None:
    frame = pd.DataFrame(
        [
            {
                "forecast_max_temp_c": 27.0,
                "forecast_mean_temp_c": 24.0,
                "forecast_first_temp_c": 21.0,
                "forecast_last_temp_c": 22.0,
                "diurnal_spread_c": 6.0,
                "local_gradient_c": 1.0,
                "peak_hour_local": 15.0,
                "recent_obs_last_c": 25.0,
                "recent_obs_3day_mean_c": 24.0,
                "lead_time_hours": 24.0,
                "month": 7.0,
                "station_code": "KDAL",
                "lead_time_bucket": "24_48h",
                "observed_max_temperature_c": 31.0,
            },
            {
                "forecast_max_temp_c": 28.0,
                "forecast_mean_temp_c": 24.5,
                "forecast_first_temp_c": 21.5,
                "forecast_last_temp_c": 22.5,
                "diurnal_spread_c": 6.5,
                "local_gradient_c": 1.1,
                "peak_hour_local": 15.0,
                "recent_obs_last_c": 25.5,
                "recent_obs_3day_mean_c": 24.5,
                "lead_time_hours": 30.0,
                "month": 7.0,
                "station_code": "KDAL",
                "lead_time_bucket": "24_48h",
                "observed_max_temperature_c": 32.0,
            },
            {
                "forecast_max_temp_c": 29.0,
                "forecast_mean_temp_c": 25.0,
                "forecast_first_temp_c": 22.0,
                "forecast_last_temp_c": 23.0,
                "diurnal_spread_c": 7.0,
                "local_gradient_c": 1.2,
                "peak_hour_local": 15.0,
                "recent_obs_last_c": 26.0,
                "recent_obs_3day_mean_c": 25.0,
                "lead_time_hours": 36.0,
                "month": 7.0,
                "station_code": "KDAL",
                "lead_time_bucket": "24_48h",
                "observed_max_temperature_c": 33.0,
            },
            {
                "forecast_max_temp_c": 30.0,
                "forecast_mean_temp_c": 25.5,
                "forecast_first_temp_c": 22.5,
                "forecast_last_temp_c": 23.5,
                "diurnal_spread_c": 7.2,
                "local_gradient_c": 1.3,
                "peak_hour_local": 15.0,
                "recent_obs_last_c": 26.5,
                "recent_obs_3day_mean_c": 25.5,
                "lead_time_hours": 42.0,
                "month": 7.0,
                "station_code": "KDAL",
                "lead_time_bucket": "24_48h",
                "observed_max_temperature_c": 34.0,
            },
        ]
    )
    model = BucketProbabilityModel(
        model_variant=BucketProbabilityModel.BIAS_CORRECTED_VARIANT
    ).fit(
        frame,
        feature_columns=[
            "forecast_max_temp_c",
            "forecast_mean_temp_c",
            "forecast_first_temp_c",
            "forecast_last_temp_c",
            "diurnal_spread_c",
            "local_gradient_c",
            "peak_hour_local",
            "recent_obs_last_c",
            "recent_obs_3day_mean_c",
            "lead_time_hours",
            "month",
        ],
        target_column="observed_max_temperature_c",
        categorical_feature_columns=["station_code", "lead_time_bucket"],
    )

    distribution = model.predict_distribution(
        {
            "forecast_max_temp_c": 29.4,
            "forecast_mean_temp_c": 25.1,
            "forecast_first_temp_c": 22.2,
            "forecast_last_temp_c": 23.2,
            "diurnal_spread_c": 7.1,
            "local_gradient_c": 1.25,
            "peak_hour_local": 15.0,
            "recent_obs_last_c": 26.1,
            "recent_obs_3day_mean_c": 25.2,
            "lead_time_hours": 30.0,
            "month": 7.0,
            "station_code": "KDAL",
            "lead_time_bucket": "24_48h",
        }
    )

    assert model.mode_name == "calibrated_deterministic_bias_corrected"
    assert model.correction_feature_columns
    assert distribution.std > 0.0


def test_warm_uplift_variant_predicts_station_max_uplift() -> None:
    frame = pd.DataFrame(
        [
            {
                "forecast_max_temp_c": 27.0,
                "forecast_mean_temp_c": 23.0,
                "forecast_first_temp_c": 20.0,
                "forecast_last_temp_c": 22.0,
                "diurnal_spread_c": 8.0,
                "local_gradient_c": 1.2,
                "peak_hour_local": 15.0,
                "recent_obs_last_c": 24.0,
                "recent_obs_3day_mean_c": 23.5,
                "lead_time_hours": 30.0,
                "month": 7.0,
                "station_code": "KATL",
                "lead_time_bucket": "24_48h",
                "observed_max_temperature_c": 31.0,
            },
            {
                "forecast_max_temp_c": 28.0,
                "forecast_mean_temp_c": 23.5,
                "forecast_first_temp_c": 20.5,
                "forecast_last_temp_c": 22.5,
                "diurnal_spread_c": 8.2,
                "local_gradient_c": 1.3,
                "peak_hour_local": 15.0,
                "recent_obs_last_c": 24.5,
                "recent_obs_3day_mean_c": 24.0,
                "lead_time_hours": 30.0,
                "month": 7.0,
                "station_code": "KATL",
                "lead_time_bucket": "24_48h",
                "observed_max_temperature_c": 32.5,
            },
            {
                "forecast_max_temp_c": 29.0,
                "forecast_mean_temp_c": 24.0,
                "forecast_first_temp_c": 21.0,
                "forecast_last_temp_c": 23.0,
                "diurnal_spread_c": 8.4,
                "local_gradient_c": 1.4,
                "peak_hour_local": 16.0,
                "recent_obs_last_c": 25.0,
                "recent_obs_3day_mean_c": 24.5,
                "lead_time_hours": 30.0,
                "month": 7.0,
                "station_code": "KATL",
                "lead_time_bucket": "24_48h",
                "observed_max_temperature_c": 34.0,
            },
            {
                "forecast_max_temp_c": 30.0,
                "forecast_mean_temp_c": 24.5,
                "forecast_first_temp_c": 21.5,
                "forecast_last_temp_c": 23.5,
                "diurnal_spread_c": 8.6,
                "local_gradient_c": 1.5,
                "peak_hour_local": 16.0,
                "recent_obs_last_c": 25.5,
                "recent_obs_3day_mean_c": 25.0,
                "lead_time_hours": 30.0,
                "month": 7.0,
                "station_code": "KATL",
                "lead_time_bucket": "24_48h",
                "observed_max_temperature_c": 35.0,
            },
        ]
    )
    model = BucketProbabilityModel(
        model_variant=BucketProbabilityModel.WARM_UPLIFT_VARIANT
    ).fit(
        frame,
        feature_columns=[
            "forecast_max_temp_c",
            "forecast_mean_temp_c",
            "forecast_first_temp_c",
            "forecast_last_temp_c",
            "diurnal_spread_c",
            "local_gradient_c",
            "peak_hour_local",
            "recent_obs_last_c",
            "recent_obs_3day_mean_c",
            "lead_time_hours",
            "month",
        ],
        target_column="observed_max_temperature_c",
        categorical_feature_columns=["station_code", "lead_time_bucket"],
    )

    distribution = model.predict_distribution(
        {
            "forecast_max_temp_c": 30.0,
            "forecast_mean_temp_c": 24.8,
            "forecast_first_temp_c": 21.6,
            "forecast_last_temp_c": 23.8,
            "diurnal_spread_c": 8.8,
            "local_gradient_c": 1.6,
            "peak_hour_local": 16.0,
            "recent_obs_last_c": 25.8,
            "recent_obs_3day_mean_c": 25.2,
            "lead_time_hours": 30.0,
            "month": 7.0,
            "station_code": "KATL",
            "lead_time_bucket": "24_48h",
        }
    )

    assert BucketProbabilityModel.WARM_UPLIFT_VARIANT in (
        BucketProbabilityModel.supported_model_variants()
    )
    assert model.mode_name == "calibrated_deterministic_warm_uplift"
    assert distribution.mean > 30.0
    assert distribution.std > 0.0
