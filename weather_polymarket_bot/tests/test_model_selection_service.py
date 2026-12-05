from __future__ import annotations

import pandas as pd

from weather_polymarket_bot.config import AppSettings, CalibrationRuntimeConfig, RuntimeConfig
from weather_polymarket_bot.data.db import init_db, session_scope
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    ObservationRepository,
    TrainingRepository,
)
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)
from weather_polymarket_bot.pipelines import fit_calibration
from weather_polymarket_bot.services.model_selection_service import ModelSelectionService


def _frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for day_index, target_date in enumerate(
        [
            "2026-03-20",
            "2026-03-21",
            "2026-03-22",
            "2026-03-23",
            "2026-03-24",
            "2026-03-25",
            "2026-03-26",
            "2026-03-27",
        ]
    ):
        rows.append(
            {
                "market_group_id": f"toronto-{day_index}",
                "station_code": "CYYZ",
                "city": "Toronto",
                "target_date": target_date,
                "station_timezone": "America/Toronto",
                "forecast_init_time": f"2026-03-{19 + day_index:02d}T00:00:00Z",
                "forecast_source": "open_meteo_gfs_graphcast025",
                "forecast_source_version": "v1",
                "lead_time_bucket": "24_48h",
                "lead_time_hours": 30.0,
                "month": 3.0,
                "forecast_max_temp_c": 10.0 + day_index,
                "forecast_mean_temp_c": 7.0 + day_index,
                "forecast_min_temp_c": 3.0 + day_index,
                "forecast_first_temp_c": 4.0 + day_index,
                "forecast_last_temp_c": 6.0 + day_index,
                "diurnal_spread_c": 6.0,
                "local_gradient_c": 1.0,
                "peak_hour_local": 15.0,
                "recent_obs_last_c": 8.0 + day_index,
                "recent_obs_3day_mean_c": 7.5 + day_index,
                "realized_max_temperature_c": 10.4 + day_index,
            }
        )
        rows.append(
            {
                "market_group_id": f"dallas-{day_index}",
                "station_code": "KDAL",
                "city": "Dallas",
                "target_date": target_date,
                "station_timezone": "America/Chicago",
                "forecast_init_time": f"2026-03-{19 + day_index:02d}T06:00:00Z",
                "forecast_source": "open_meteo_gfs_graphcast025",
                "forecast_source_version": "v1",
                "lead_time_bucket": "24_48h",
                "lead_time_hours": 30.0,
                "month": 3.0,
                "forecast_max_temp_c": 24.0 + day_index,
                "forecast_mean_temp_c": 19.0 + day_index,
                "forecast_min_temp_c": 14.0 + day_index,
                "forecast_first_temp_c": 15.0 + day_index,
                "forecast_last_temp_c": 18.0 + day_index,
                "diurnal_spread_c": 10.0,
                "local_gradient_c": 1.4,
                "peak_hour_local": 15.0,
                "recent_obs_last_c": 22.0 + day_index,
                "recent_obs_3day_mean_c": 21.0 + day_index,
                "realized_max_temperature_c": 27.0 + day_index,
            }
        )
    return pd.DataFrame(rows)


def _runtime_config() -> RuntimeConfig:
    return RuntimeConfig(
        calibration=CalibrationRuntimeConfig(
            min_station_history=2,
            min_station_lead_history=2,
            min_station_month_lead_history=1,
            min_lead_time_history=2,
            min_month_history=2,
            min_walk_forward_train_dates=4,
            walk_forward_test_dates=1,
            walk_forward_step_dates=1,
            trusted_station_min_unique_dates=2,
            trusted_regime_min_unique_dates=2,
            trusted_station_max_rmse_c=10.0,
            trusted_regime_max_rmse_c=6.0,
            trusted_station_max_residual_std_c=8.0,
            trusted_regime_max_residual_std_c=6.0,
            trusted_station_max_bucket_log_loss=2.5,
            trusted_regime_max_bucket_log_loss=2.5,
            trusted_station_max_bucket_brier_score=1.0,
            trusted_regime_max_bucket_brier_score=1.0,
        )
    )


def test_model_selection_service_compares_variants(tmp_path) -> None:
    settings = AppSettings(
        database_url=f"sqlite+pysqlite:///{tmp_path / 'test.db'}",
        model_artifact_dir=str(tmp_path),
        debug=False,
    )
    init_db(settings)
    runtime_config = _runtime_config()
    frame = _frame()

    with session_scope(settings) as session:
        service = ModelSelectionService(
            settings=settings,
            runtime_config=runtime_config,
            forecast_repository=ForecastRepository(session),
            observation_repository=ObservationRepository(session),
            training_repository=TrainingRepository(session),
        )
        report, artifacts = service.compare_variants(
            frame,
            feature_columns=fit_calibration.select_feature_columns(frame),
            categorical_feature_columns=["station_code", "lead_time_bucket"],
            variants=BucketProbabilityModel.supported_model_variants(),
            priority_regimes=["KDAL|24_48h"],
            guard_stations=["CYYZ"],
        )

    assert set(artifacts) == set(BucketProbabilityModel.supported_model_variants())
    assert "recommendation" in report
    assert "candidate_comparisons" in report
    assert BucketProbabilityModel.WARM_UPLIFT_VARIANT in report["candidate_comparisons"]
    assert report["comparison"]["priority_regimes"][0]["group"] == "KDAL|24_48h"
    assert report["variants"][BucketProbabilityModel.BASELINE_VARIANT]["overall"]["rows"] > 0
