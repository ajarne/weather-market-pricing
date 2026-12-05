"""Variant comparison and model-selection diagnostics for deterministic calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.data.repositories import (
    ForecastRepository,
    ObservationRepository,
    TrainingRepository,
)
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)
from weather_polymarket_bot.pipelines import fit_calibration
from weather_polymarket_bot.services.calibration_evaluation_service import (
    CalibrationEvaluationService,
)
from weather_polymarket_bot.services.weak_regime_diagnosis_service import (
    WeakRegimeDiagnosisArtifacts,
    WeakRegimeDiagnosisService,
)


@dataclass(slots=True)
class VariantEvaluationArtifacts:
    """Artifacts captured for one calibration model variant."""

    variant: str
    model: BucketProbabilityModel
    diagnostics: dict[str, Any]
    walk_forward_report: dict[str, Any]
    predictions: pd.DataFrame
    grouped_frames: dict[str, pd.DataFrame]
    weak_regime_diagnosis: WeakRegimeDiagnosisArtifacts
    bias_tables: dict[str, pd.DataFrame]


class ModelSelectionService:
    """Compare calibration model variants with weak-regime and guardrail reporting."""

    DEFAULT_PRIORITY_REGIMES: ClassVar[list[str]] = [
        "KORD|24_48h",
        "KATL|24_48h",
        "KAUS|24_48h",
        "KDAL|24_48h",
    ]
    DEFAULT_GUARD_STATIONS: ClassVar[list[str]] = ["CYYZ", "EDDM"]

    def __init__(
        self,
        *,
        settings: AppSettings,
        runtime_config: RuntimeConfig,
        forecast_repository: ForecastRepository,
        observation_repository: ObservationRepository,
        training_repository: TrainingRepository,
    ) -> None:
        self.settings = settings
        self.runtime_config = runtime_config
        self.forecast_repository = forecast_repository
        self.observation_repository = observation_repository
        self.training_repository = training_repository

    def compare_variants(
        self,
        frame: pd.DataFrame,
        *,
        feature_columns: list[str],
        categorical_feature_columns: list[str] | None = None,
        variants: list[str] | None = None,
        priority_regimes: list[str] | None = None,
        guard_stations: list[str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, VariantEvaluationArtifacts]]:
        selected_variants = variants or BucketProbabilityModel.supported_model_variants()
        selected_priority_regimes = priority_regimes or self.DEFAULT_PRIORITY_REGIMES
        selected_guard_stations = guard_stations or self.DEFAULT_GUARD_STATIONS

        evaluator = CalibrationEvaluationService(self.runtime_config.calibration)
        weak_diagnosis_service = WeakRegimeDiagnosisService(
            settings=self.settings,
            calibration_config=self.runtime_config.calibration,
            forecast_repository=self.forecast_repository,
            observation_repository=self.observation_repository,
            training_repository=self.training_repository,
        )

        artifacts_by_variant: dict[str, VariantEvaluationArtifacts] = {}
        for variant in selected_variants:
            model = fit_calibration.build_model(self.runtime_config, model_variant=variant)
            model.fit(
                frame,
                feature_columns=feature_columns,
                target_column="realized_max_temperature_c",
                categorical_feature_columns=categorical_feature_columns,
                trust_config=fit_calibration._trust_config(self.runtime_config),
            )
            walk_forward_report, predictions, grouped_frames = evaluator.walk_forward_evaluate(
                frame,
                feature_columns=feature_columns,
                categorical_feature_columns=categorical_feature_columns,
                model_factory=lambda current_variant=variant: fit_calibration.build_model(
                    self.runtime_config,
                    model_variant=current_variant,
                ),
            )
            model.out_of_sample_summary = walk_forward_report
            weak_artifacts = self._weak_regime_artifacts(
                weak_diagnosis_service=weak_diagnosis_service,
                evaluation_report=walk_forward_report,
                predictions=predictions,
                priority_regimes=selected_priority_regimes,
                guard_stations=selected_guard_stations,
            )
            artifacts_by_variant[variant] = VariantEvaluationArtifacts(
                variant=variant,
                model=model,
                diagnostics=model.fit_diagnostics,
                walk_forward_report=walk_forward_report,
                predictions=predictions,
                grouped_frames=grouped_frames,
                weak_regime_diagnosis=weak_artifacts,
                bias_tables=self._bias_tables(
                    predictions,
                    priority_regimes=selected_priority_regimes,
                    guard_stations=selected_guard_stations,
                ),
            )

        report = self._comparison_report(
            artifacts_by_variant,
            priority_regimes=selected_priority_regimes,
            guard_stations=selected_guard_stations,
        )
        return report, artifacts_by_variant

    def _weak_regime_artifacts(
        self,
        *,
        weak_diagnosis_service: WeakRegimeDiagnosisService,
        evaluation_report: dict[str, Any],
        predictions: pd.DataFrame,
        priority_regimes: list[str],
        guard_stations: list[str],
    ) -> WeakRegimeDiagnosisArtifacts:
        training_frame = self.training_repository.training_frame(realized_only=True)
        if training_frame.empty:
            return WeakRegimeDiagnosisArtifacts(
                report={
                    "status": "no_training_repository_rows",
                    "summary": {
                        "weak_regime_count": 0,
                        "low_coverage_limited_count": 0,
                        "quality_limited_count": 0,
                        "mixed_count": 0,
                    },
                },
                tables={"weak_regimes": pd.DataFrame()},
            )
        return weak_diagnosis_service.build_report(
            evaluation_report=evaluation_report,
            predictions_frame=predictions,
            station_codes=sorted(
                {
                    item.split("|", 1)[0]
                    for item in priority_regimes
                    if "|" in item
                }
                | {code.strip().upper() for code in guard_stations}
            ),
        )

    def _comparison_report(
        self,
        artifacts_by_variant: dict[str, VariantEvaluationArtifacts],
        *,
        priority_regimes: list[str],
        guard_stations: list[str],
    ) -> dict[str, Any]:
        summary_by_variant = {
            variant: {
                "mode": artifacts.model.mode_name,
                "model_variant": artifacts.model.model_variant,
                "overall": artifacts.walk_forward_report.get("overall", {}),
                "trust_summary": artifacts.walk_forward_report.get("trust_summary", {}),
                "in_sample_overall": artifacts.diagnostics.get("overall", {}),
                "priority_regimes": self._group_metrics(
                    artifacts.predictions,
                    "station_lead_time_bucket",
                    groups=priority_regimes,
                ),
                "guard_stations": self._group_metrics(
                    artifacts.predictions,
                    "station_code",
                    groups=guard_stations,
                ),
                "weak_regime_summary": artifacts.weak_regime_diagnosis.report.get("summary", {}),
                "bias_diagnostics": {
                    name: frame.head(50).to_dict(orient="records")
                    for name, frame in artifacts.bias_tables.items()
                },
            }
            for variant, artifacts in artifacts_by_variant.items()
        }
        baseline_variant = BucketProbabilityModel.BASELINE_VARIANT
        candidate_comparisons = {
            variant: self._variant_delta_summary(
                baseline=artifacts_by_variant[baseline_variant],
                candidate=artifacts,
                priority_regimes=priority_regimes,
                guard_stations=guard_stations,
            )
            for variant, artifacts in artifacts_by_variant.items()
            if variant != baseline_variant
        }
        recommendation = self._recommend_variant(
            baseline=artifacts_by_variant[baseline_variant],
            candidates={
                variant: artifacts
                for variant, artifacts in artifacts_by_variant.items()
                if variant != baseline_variant
            },
            comparisons=candidate_comparisons,
            guard_stations=guard_stations,
        )
        selected_comparison_variant = str(
            recommendation.get("recommended_candidate_variant")
            or next(iter(candidate_comparisons), baseline_variant)
        )
        return {
            "status": "ok",
            "variants": summary_by_variant,
            "comparison": candidate_comparisons.get(selected_comparison_variant, {}),
            "candidate_comparisons": candidate_comparisons,
            "recommendation": recommendation,
        }

    def _variant_delta_summary(
        self,
        *,
        baseline: VariantEvaluationArtifacts,
        candidate: VariantEvaluationArtifacts,
        priority_regimes: list[str],
        guard_stations: list[str],
    ) -> dict[str, Any]:
        return {
            "priority_regimes": self._compare_group_metrics(
                baseline.predictions,
                candidate.predictions,
                group_column="station_lead_time_bucket",
                groups=priority_regimes,
            ),
            "guard_stations": self._compare_group_metrics(
                baseline.predictions,
                candidate.predictions,
                group_column="station_code",
                groups=guard_stations,
            ),
            "priority_regime_warm_day_bias": self._compare_bias_tables(
                baseline.bias_tables.get("priority_regime_warm_day_band_bias"),
                candidate.bias_tables.get("priority_regime_warm_day_band_bias"),
            ),
            "priority_regime_forecast_band_bias": self._compare_bias_tables(
                baseline.bias_tables.get("priority_regime_forecast_max_bin_bias"),
                candidate.bias_tables.get("priority_regime_forecast_max_bin_bias"),
            ),
            "trusted_regime_delta": self._trusted_regime_delta(
                baseline.walk_forward_report,
                candidate.walk_forward_report,
            ),
            "weak_regime_diagnosis_delta": {
                "baseline": baseline.weak_regime_diagnosis.report.get("summary", {}),
                "candidate": candidate.weak_regime_diagnosis.report.get("summary", {}),
            },
        }

    def _recommend_variant(
        self,
        *,
        baseline: VariantEvaluationArtifacts,
        candidates: dict[str, VariantEvaluationArtifacts],
        comparisons: dict[str, dict[str, Any]],
        guard_stations: list[str],
    ) -> dict[str, Any]:
        baseline_variant = baseline.variant
        if not candidates:
            return {
                "recommended_variant": baseline_variant,
                "promote_to_default": False,
                "reason": "only_baseline_available",
            }
        candidate_scores: list[dict[str, Any]] = []
        for candidate_variant, candidate in candidates.items():
            comparison = comparisons.get(candidate_variant, {})
            priority_rows = comparison.get("priority_regimes", [])
            weak_rmse_improvements = [
                float(item["delta_rmse_c"])
                for item in priority_rows
                if item.get("delta_rmse_c") is not None
            ]
            weak_mae_improvements = [
                float(item["delta_mae_c"])
                for item in priority_rows
                if item.get("delta_mae_c") is not None
            ]
            mean_rmse_improvement = (
                float(np.mean(weak_rmse_improvements))
                if weak_rmse_improvements
                else 0.0
            )
            mean_mae_improvement = (
                float(np.mean(weak_mae_improvements))
                if weak_mae_improvements
                else 0.0
            )
            warm_bias_rows = comparison.get("priority_regime_forecast_band_bias", [])
            warm_bias_improvements = [
                float(item["delta_abs_residual_mean_c"])
                for item in warm_bias_rows
                if item.get("delta_abs_residual_mean_c") is not None
            ]
            mean_warm_bias_improvement = (
                float(np.mean(warm_bias_improvements))
                if warm_bias_improvements
                else 0.0
            )
            if not np.isfinite(mean_warm_bias_improvement):
                mean_warm_bias_improvement = 0.0
            guard_rows = comparison.get("guard_stations", [])
            guardrail_failures = [
                item
                for item in guard_rows
                if (
                    (item.get("delta_rmse_c") or 0.0) < -0.25
                    or (item.get("delta_mae_c") or 0.0) < -0.15
                )
            ]
            trusted_delta = comparison.get("trusted_regime_delta", {})
            weak_gain = (
                mean_rmse_improvement >= 0.25
                and mean_mae_improvement >= 0.20
                and mean_warm_bias_improvement >= 0.35
            )
            no_guardrail_break = not guardrail_failures and not trusted_delta.get(
                "no_longer_trusted_regimes_for_guard_stations"
            )
            candidate_scores.append(
                {
                    "candidate_variant": candidate_variant,
                    "mode_name": candidate.model.mode_name,
                    "mean_priority_rmse_improvement_c": mean_rmse_improvement,
                    "mean_priority_mae_improvement_c": mean_mae_improvement,
                    "mean_priority_hot_bias_improvement_c": mean_warm_bias_improvement,
                    "priority_hot_bias_source": "forecast_max_temp_band",
                    "guardrail_failures": guardrail_failures,
                    "trusted_regime_delta": trusted_delta,
                    "weak_gain": weak_gain,
                    "no_guardrail_break": no_guardrail_break,
                }
            )

        selected_candidate = max(
            candidate_scores,
            key=lambda item: (
                1 if item["weak_gain"] and item["no_guardrail_break"] else 0,
                float(item["mean_priority_hot_bias_improvement_c"]),
                float(item["mean_priority_rmse_improvement_c"]),
                float(item["mean_priority_mae_improvement_c"]),
            ),
        )
        promote = bool(selected_candidate["weak_gain"] and selected_candidate["no_guardrail_break"])
        reason = "candidate_improves_warm_weak_regimes_without_guardrail_break"
        if not bool(selected_candidate["weak_gain"]):
            reason = "candidate_not_materially_better_on_warm_weak_regimes"
        elif not bool(selected_candidate["no_guardrail_break"]):
            reason = "candidate_harms_guard_stations"
        return {
            "recommended_variant": (
                str(selected_candidate["candidate_variant"])
                if promote
                else baseline_variant
            ),
            "recommended_candidate_variant": str(selected_candidate["candidate_variant"]),
            "promote_to_default": promote,
            "reason": reason,
            "guard_stations": guard_stations,
            "candidate_scores": candidate_scores,
            "mean_priority_rmse_improvement_c": float(
                selected_candidate["mean_priority_rmse_improvement_c"]
            ),
            "mean_priority_mae_improvement_c": float(
                selected_candidate["mean_priority_mae_improvement_c"]
            ),
            "mean_priority_hot_bias_improvement_c": float(
                selected_candidate["mean_priority_hot_bias_improvement_c"]
            ),
            "guardrail_failures": list(selected_candidate["guardrail_failures"]),
        }

    def _group_metrics(
        self,
        predictions: pd.DataFrame,
        group_column: str,
        *,
        groups: list[str],
    ) -> list[dict[str, Any]]:
        metrics_by_group = []
        for group in groups:
            group_frame = predictions[predictions[group_column] == group].copy()
            metrics_by_group.append(
                {
                    "group": group,
                    **self._metrics_from_predictions(group_frame),
                }
            )
        return metrics_by_group

    def _compare_group_metrics(
        self,
        baseline_predictions: pd.DataFrame,
        candidate_predictions: pd.DataFrame,
        *,
        group_column: str,
        groups: list[str],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for group in groups:
            baseline_metrics = self._metrics_from_predictions(
                baseline_predictions[baseline_predictions[group_column] == group].copy()
            )
            candidate_metrics = self._metrics_from_predictions(
                candidate_predictions[candidate_predictions[group_column] == group].copy()
            )
            rows.append(
                {
                    "group": group,
                    "baseline": baseline_metrics,
                    "candidate": candidate_metrics,
                    "delta_rmse_c": self._metric_delta(
                        baseline_metrics.get("rmse"),
                        candidate_metrics.get("rmse"),
                    ),
                    "delta_mae_c": self._metric_delta(
                        baseline_metrics.get("mae"),
                        candidate_metrics.get("mae"),
                    ),
                    "delta_bias_c": self._metric_delta(
                        baseline_metrics.get("residual_mean"),
                        candidate_metrics.get("residual_mean"),
                        absolute=False,
                    ),
                }
            )
        return rows

    def _bias_tables(
        self,
        predictions: pd.DataFrame,
        *,
        priority_regimes: list[str],
        guard_stations: list[str],
    ) -> dict[str, pd.DataFrame]:
        working = predictions.copy()
        if working.empty:
            return {
                "priority_regime_bias": pd.DataFrame(),
                "guard_station_bias": pd.DataFrame(),
                "month_bias": pd.DataFrame(),
                "lead_time_bias": pd.DataFrame(),
                "forecast_max_bin_bias": pd.DataFrame(),
                "warm_day_band_bias": pd.DataFrame(),
                "priority_regime_warm_day_band_bias": pd.DataFrame(),
                "priority_regime_forecast_max_bin_bias": pd.DataFrame(),
            }
        working["forecast_max_bin"] = (
            (pd.to_numeric(working["forecast_max_temp_c"], errors="coerce") / 5.0)
            .fillna(0.0)
            .astype(float)
            .floordiv(1)
            .astype(int)
            * 5
        )
        working["warm_day_band"] = working["warm_day_band"].astype(str)
        priority_bias = self._bias_summary(
            working[working["station_lead_time_bucket"].isin(priority_regimes)].copy(),
            "station_lead_time_bucket",
        )
        guard_bias = self._bias_summary(
            working[working["station_code"].isin(guard_stations)].copy(),
            "station_code",
        )
        month_bias = self._bias_summary(working, "month")
        lead_time_bias = self._bias_summary(working, "lead_time_bucket")
        forecast_max_bin_bias = self._bias_summary(working, "forecast_max_bin")
        warm_day_band_bias = self._bias_summary(working, "warm_day_band")
        priority_regime_warm_day_band_bias = self._bias_summary(
            self._combined_group_frame(
                working[working["station_lead_time_bucket"].isin(priority_regimes)].copy(),
                left_column="station_lead_time_bucket",
                right_column="warm_day_band",
            ),
            "group",
        )
        priority_regime_forecast_max_bin_bias = self._bias_summary(
            self._combined_group_frame(
                working[working["station_lead_time_bucket"].isin(priority_regimes)].copy(),
                left_column="station_lead_time_bucket",
                right_column="forecast_max_bin",
            ),
            "group",
        )
        return {
            "priority_regime_bias": priority_bias,
            "guard_station_bias": guard_bias,
            "month_bias": month_bias,
            "lead_time_bias": lead_time_bias,
            "forecast_max_bin_bias": forecast_max_bin_bias,
            "warm_day_band_bias": warm_day_band_bias,
            "priority_regime_warm_day_band_bias": priority_regime_warm_day_band_bias,
            "priority_regime_forecast_max_bin_bias": priority_regime_forecast_max_bin_bias,
        }

    @staticmethod
    def _combined_group_frame(
        frame: pd.DataFrame,
        *,
        left_column: str,
        right_column: str,
    ) -> pd.DataFrame:
        if frame.empty or left_column not in frame.columns or right_column not in frame.columns:
            return pd.DataFrame()
        working = frame.copy()
        working["group"] = (
            working[left_column].astype(str) + "|" + working[right_column].astype(str)
        )
        return working

    def _bias_summary(
        self,
        frame: pd.DataFrame,
        group_column: str,
    ) -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame()
        rows: list[dict[str, Any]] = []
        for group, group_frame in frame.groupby(group_column, dropna=False):
            if pd.isna(group):
                continue
            metrics = self._metrics_from_predictions(group_frame.copy())
            metrics["forecast_max_bias_c"] = float(
                (
                    group_frame["actual_max_c"].astype(float)
                    - group_frame["forecast_max_temp_c"].astype(float)
                ).mean()
            )
            metrics["group"] = str(group)
            rows.append(metrics)
        return pd.DataFrame.from_records(rows).sort_values(
            by=["rows", "group"],
            ascending=[False, True],
        ).reset_index(drop=True)

    @staticmethod
    def _compare_bias_tables(
        baseline: pd.DataFrame | None,
        candidate: pd.DataFrame | None,
    ) -> list[dict[str, Any]]:
        if baseline is None or candidate is None or baseline.empty or candidate.empty:
            return []
        merged = baseline.merge(
            candidate,
            on="group",
            how="outer",
            suffixes=("_baseline", "_candidate"),
        )
        rows: list[dict[str, Any]] = []
        for row in merged.to_dict(orient="records"):
            group = str(row.get("group") or "")
            group_parts = group.split("|")
            payload = {
                "group": group,
                "baseline_residual_mean_c": row.get("residual_mean_baseline"),
                "candidate_residual_mean_c": row.get("residual_mean_candidate"),
                "delta_residual_mean_c": ModelSelectionService._metric_delta(
                    row.get("residual_mean_baseline"),
                    row.get("residual_mean_candidate"),
                    absolute=False,
                ),
                "delta_abs_residual_mean_c": ModelSelectionService._absolute_metric_delta(
                    row.get("residual_mean_baseline"),
                    row.get("residual_mean_candidate"),
                ),
                "baseline_rmse": row.get("rmse_baseline"),
                "candidate_rmse": row.get("rmse_candidate"),
                "delta_rmse_c": ModelSelectionService._metric_delta(
                    row.get("rmse_baseline"),
                    row.get("rmse_candidate"),
                ),
                "rows_baseline": row.get("rows_baseline"),
                "rows_candidate": row.get("rows_candidate"),
            }
            if len(group_parts) >= 3:
                payload["station_lead_time_bucket"] = "|".join(group_parts[:2])
                payload["warm_day_band"] = group_parts[2]
            elif len(group_parts) >= 2 and not group_parts[1].lstrip("-").isdigit():
                payload["warm_day_band"] = group_parts[1]
            elif len(group_parts) >= 2:
                payload["forecast_max_bin"] = group_parts[1]
            if len(group_parts) >= 2 and group_parts[1] in {
                "lt_6h",
                "6_12h",
                "12_24h",
                "24_48h",
                "48_72h",
                "72h_plus",
            }:
                payload["station_lead_time_bucket"] = "|".join(group_parts[:2])
            elif len(group_parts) >= 2:
                payload["group_component"] = group_parts[1]
            rows.append(payload)
        return rows

    def _trusted_regime_delta(
        self,
        baseline_report: dict[str, Any],
        candidate_report: dict[str, Any],
    ) -> dict[str, Any]:
        baseline_trust = baseline_report.get("trust_summary", {})
        candidate_trust = candidate_report.get("trust_summary", {})
        baseline_trusted_regimes = {
            str(item.get("group"))
            for item in baseline_trust.get("trusted_station_lead_regimes", [])
            if item.get("group")
        }
        candidate_trusted_regimes = {
            str(item.get("group"))
            for item in candidate_trust.get("trusted_station_lead_regimes", [])
            if item.get("group")
        }
        return {
            "baseline_trusted_regime_count": len(baseline_trusted_regimes),
            "candidate_trusted_regime_count": len(candidate_trusted_regimes),
            "newly_trusted_regimes": sorted(
                candidate_trusted_regimes - baseline_trusted_regimes
            ),
            "no_longer_trusted_regimes": sorted(
                baseline_trusted_regimes - candidate_trusted_regimes
            ),
            "no_longer_trusted_regimes_for_guard_stations": sorted(
                item
                for item in baseline_trusted_regimes - candidate_trusted_regimes
                if item.split("|", 1)[0] in self.DEFAULT_GUARD_STATIONS
            ),
        }

    @staticmethod
    def _metrics_from_predictions(frame: pd.DataFrame) -> dict[str, Any]:
        if frame.empty:
            return {
                "rows": 0,
                "unique_dates": 0,
                "mae": None,
                "rmse": None,
                "residual_mean": None,
                "residual_std": None,
                "bucket_brier_score": None,
                "bucket_log_loss": None,
            }
        errors = frame["error_c"].astype(float)
        squared_errors = frame["squared_error_c"].astype(float)
        brier = pd.to_numeric(frame.get("brier_score_row"), errors="coerce").dropna()
        log_loss = pd.to_numeric(frame.get("log_loss_row"), errors="coerce").dropna()
        return {
            "rows": len(frame),
            "unique_dates": int(frame["target_date"].nunique()),
            "mae": float(frame["abs_error_c"].astype(float).mean()),
            "rmse": float(np.sqrt(squared_errors.mean())),
            "residual_mean": float(errors.mean()),
            "residual_std": float(errors.std(ddof=1)) if len(frame) > 1 else 0.0,
            "bucket_brier_score": None if brier.empty else float(brier.mean()),
            "bucket_log_loss": None if log_loss.empty else float(log_loss.mean()),
        }

    @staticmethod
    def _metric_delta(
        baseline: Any,
        candidate: Any,
        *,
        absolute: bool = True,
    ) -> float | None:
        if baseline is None or candidate is None:
            return None
        baseline_value = float(baseline)
        candidate_value = float(candidate)
        if absolute:
            return baseline_value - candidate_value
        return candidate_value - baseline_value

    @staticmethod
    def _absolute_metric_delta(
        baseline: Any,
        candidate: Any,
    ) -> float | None:
        if baseline is None or candidate is None:
            return None
        return abs(float(baseline)) - abs(float(candidate))
