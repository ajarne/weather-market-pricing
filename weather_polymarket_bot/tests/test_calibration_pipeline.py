from __future__ import annotations

import json

import pandas as pd

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)
from weather_polymarket_bot.pipelines import fit_calibration
from weather_polymarket_bot.pipelines.price_markets import _load_model


def _training_frame() -> pd.DataFrame:
    bucket_metadata = [
        {
            "outcome_name": "19C or below",
            "display_label": "19C or below",
            "lower_bound": None,
            "upper_bound": 19.0,
            "lower_inclusive": True,
            "upper_inclusive": True,
            "unit": "C",
            "is_exact_value": False,
        },
        {
            "outcome_name": "20C+",
            "display_label": "20C+",
            "lower_bound": 20.0,
            "upper_bound": None,
            "lower_inclusive": True,
            "upper_inclusive": True,
            "unit": "C",
            "is_exact_value": False,
        },
    ]
    return pd.DataFrame(
        [
            {
                "market_group_id": "madrid-1",
                "station_code": "LEMD",
                "city": "Madrid",
                "target_date": "2026-03-20",
                "station_timezone": "Europe/Madrid",
                "forecast_init_time": "2026-03-19T00:00:00Z",
                "forecast_source": "open_meteo_gfs_graphcast025",
                "forecast_source_version": "v1",
                "lead_time_bucket": "24_48h",
                "lead_time_hours": 36.0,
                "month": 3.0,
                "forecast_max_temp_c": 18.5,
                "forecast_mean_temp_c": 15.0,
                "recent_obs_last_c": 17.0,
                "realized_max_temperature_c": 18.7,
                "bucket_metadata": bucket_metadata,
                "rounding_metadata": {"mode": "whole_degree", "step": 1.0},
            },
            {
                "market_group_id": "madrid-2",
                "station_code": "LEMD",
                "city": "Madrid",
                "target_date": "2026-03-21",
                "station_timezone": "Europe/Madrid",
                "forecast_init_time": "2026-03-20T00:00:00Z",
                "forecast_source": "open_meteo_gfs_graphcast025",
                "forecast_source_version": "v1",
                "lead_time_bucket": "24_48h",
                "lead_time_hours": 30.0,
                "month": 3.0,
                "forecast_max_temp_c": 20.5,
                "forecast_mean_temp_c": 17.0,
                "recent_obs_last_c": 18.0,
                "realized_max_temperature_c": 20.4,
                "bucket_metadata": bucket_metadata,
                "rounding_metadata": {"mode": "whole_degree", "step": 1.0},
            },
            {
                "market_group_id": "miami-1",
                "station_code": "KMIA",
                "city": "Miami",
                "target_date": "2026-03-20",
                "station_timezone": "America/New_York",
                "forecast_init_time": "2026-03-19T00:00:00Z",
                "forecast_source": "open_meteo_gfs_graphcast025",
                "forecast_source_version": "v1",
                "lead_time_bucket": "12_24h",
                "lead_time_hours": 18.0,
                "month": 3.0,
                "forecast_max_temp_c": 27.0,
                "forecast_mean_temp_c": 24.0,
                "recent_obs_last_c": 26.0,
                "realized_max_temperature_c": 27.3,
                "bucket_metadata": bucket_metadata,
                "rounding_metadata": {"mode": "whole_degree", "step": 1.0},
            },
            {
                "market_group_id": "miami-2",
                "station_code": "KMIA",
                "city": "Miami",
                "target_date": "2026-03-21",
                "station_timezone": "America/New_York",
                "forecast_init_time": "2026-03-20T00:00:00Z",
                "forecast_source": "open_meteo_gfs_graphcast025",
                "forecast_source_version": "v1",
                "lead_time_bucket": "12_24h",
                "lead_time_hours": 12.0,
                "month": 3.0,
                "forecast_max_temp_c": 28.0,
                "forecast_mean_temp_c": 25.0,
                "recent_obs_last_c": 27.0,
                "realized_max_temperature_c": 28.1,
                "bucket_metadata": bucket_metadata,
                "rounding_metadata": {"mode": "whole_degree", "step": 1.0},
            },
        ]
    )


def test_fit_calibration_saves_and_loads_artifacts(tmp_path, monkeypatch) -> None:
    frame = _training_frame()
    monkeypatch.setattr(
        fit_calibration,
        "build_training_data",
        lambda settings, runtime_config: frame.copy(),
    )
    settings = AppSettings(model_artifact_dir=str(tmp_path), debug=False)

    model, diagnostics = fit_calibration.run(settings, RuntimeConfig())

    assert model is not None
    assert model.is_fitted
    assert diagnostics["overall"]["rmse"] >= 0.0
    assert diagnostics["bucket_probability_metrics"]["count"] == 4
    artifact_path = tmp_path / "bucket_probability_model.pkl"
    diagnostics_path = tmp_path / "calibration_diagnostics.json"
    assert artifact_path.exists()
    assert diagnostics_path.exists()

    loaded_model = BucketProbabilityModel.load(artifact_path)
    assert loaded_model.is_fitted
    saved_diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    assert saved_diagnostics["training_rows"] == 4

    loaded_from_pipeline, loaded_report = _load_model(settings)
    assert loaded_from_pipeline is not None
    assert loaded_from_pipeline.is_fitted
    assert loaded_report is not None
    assert loaded_report["training_rows"] == 4


def test_price_markets_loader_returns_none_without_artifact(tmp_path) -> None:
    settings = AppSettings(model_artifact_dir=str(tmp_path), debug=False)

    model, diagnostics = _load_model(settings)

    assert model is None
    assert diagnostics is None


def test_build_training_data_filters_to_active_forecast_source(monkeypatch) -> None:
    frame = _training_frame()
    extra = frame.iloc[[0]].copy()
    extra["market_group_id"] = "mock-row"
    extra["forecast_source"] = "mock_graphcast"
    combined = pd.concat([frame, extra], ignore_index=True)
    monkeypatch.setattr(
        fit_calibration.build_training_data_pipeline,
        "run",
        lambda settings, runtime_config: (combined.copy(), {}),
    )

    filtered = fit_calibration.build_training_data(
        AppSettings(debug=False),
        RuntimeConfig(),
    )

    assert set(filtered["forecast_source"]) == {"open_meteo_gfs_graphcast025"}


def test_compare_evaluation_reports_surfaces_newly_trusted_regimes() -> None:
    comparison = fit_calibration._compare_evaluation_reports(
        {
            "trust_summary": {
                "trusted_stations": [{"group": "CYYZ"}],
                "trusted_station_lead_regimes": [{"group": "CYYZ|24_48h"}],
            }
        },
        {
            "trust_summary": {
                "trusted_stations": [{"group": "CYYZ"}, {"group": "EDDM"}],
                "trusted_station_lead_regimes": [
                    {"group": "CYYZ|24_48h"},
                    {"group": "EDDM|24_48h"},
                ],
            }
        },
        baseline_report_path="artifacts/baseline_walk_forward.json",
    )

    assert comparison["delta_trusted_station_count"] == 1
    assert comparison["delta_trusted_regime_count"] == 1
    assert comparison["newly_trusted_stations"] == ["EDDM"]
    assert comparison["newly_trusted_regimes"] == ["EDDM|24_48h"]
