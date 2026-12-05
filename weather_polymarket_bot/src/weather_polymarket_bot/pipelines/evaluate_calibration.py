"""Pipeline entry point for evaluating calibration artifacts and trust reports."""

from __future__ import annotations

from typing import Any

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)
from weather_polymarket_bot.pipelines import fit_calibration


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    mode: str = "walk_forward",
    report_path: str | None = None,
    predictions_path: str | None = None,
    summary_dir: str | None = None,
    baseline_report_path: str | None = None,
    model_variant: str = BucketProbabilityModel.BASELINE_VARIANT,
) -> dict[str, Any]:
    return fit_calibration.evaluate(
        settings,
        runtime_config,
        mode=mode,
        report_path=report_path,
        predictions_path=predictions_path,
        summary_dir=summary_dir,
        baseline_report_path=baseline_report_path,
        model_variant=model_variant,
    )
