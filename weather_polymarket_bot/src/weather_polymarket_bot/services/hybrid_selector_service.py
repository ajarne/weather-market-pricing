"""Guarded hybrid selector build/evaluation service."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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
from weather_polymarket_bot.models.calibration.guarded_hybrid_selector import (
    GuardedHybridSelector,
)
from weather_polymarket_bot.services.calibration_evaluation_service import (
    CalibrationEvaluationService,
)
from weather_polymarket_bot.services.model_selection_service import (
    ModelSelectionService,
    VariantEvaluationArtifacts,
)


@dataclass(slots=True)
class HybridSelectorArtifacts:
    """Hybrid selector artifact bundle."""

    selector: GuardedHybridSelector
    report: dict[str, Any]
    comparison_report: dict[str, Any]
    tables: dict[str, pd.DataFrame]


class HybridSelectorService:
    """Build a guarded hybrid selector from baseline and warm-uplift models."""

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

    def build_selector(
        self,
        frame: pd.DataFrame,
        *,
        feature_columns: list[str],
        categorical_feature_columns: list[str] | None = None,
        priority_regimes: list[str] | None = None,
        guard_stations: list[str] | None = None,
        min_rmse_improvement_c: float = 5.0,
        min_mae_improvement_c: float = 5.0,
        min_abs_bias_improvement_c: float = 5.0,
        min_validation_rows: int = 6,
    ) -> HybridSelectorArtifacts:
        selected_priority_regimes = (
            priority_regimes or ModelSelectionService.DEFAULT_PRIORITY_REGIMES
        )
        selected_guard_stations = guard_stations or ModelSelectionService.DEFAULT_GUARD_STATIONS

        comparison_report, artifacts = ModelSelectionService(
            settings=self.settings,
            runtime_config=self.runtime_config,
            forecast_repository=self.forecast_repository,
            observation_repository=self.observation_repository,
            training_repository=self.training_repository,
        ).compare_variants(
            frame,
            feature_columns=feature_columns,
            categorical_feature_columns=categorical_feature_columns,
            variants=[
                BucketProbabilityModel.BASELINE_VARIANT,
                BucketProbabilityModel.WARM_UPLIFT_VARIANT,
            ],
            priority_regimes=selected_priority_regimes,
            guard_stations=selected_guard_stations,
        )
        baseline = artifacts[BucketProbabilityModel.BASELINE_VARIANT]
        warm = artifacts[BucketProbabilityModel.WARM_UPLIFT_VARIANT]
        regime_comparison = self._regime_comparison_frame(
            baseline=baseline,
            warm=warm,
            priority_regimes=selected_priority_regimes,
            guard_stations=selected_guard_stations,
            min_rmse_improvement_c=min_rmse_improvement_c,
            min_mae_improvement_c=min_mae_improvement_c,
            min_abs_bias_improvement_c=min_abs_bias_improvement_c,
            min_validation_rows=min_validation_rows,
        )
        selector = GuardedHybridSelector(
            baseline_model=baseline.model,
            warm_uplift_model=warm.model,
            regime_rules={
                str(row["group"]): {
                    "selected_model_variant": str(row["selected_model_variant"]),
                    "selection_reason": str(row["selection_reason"]),
                    "hybrid_eligible": bool(row["hybrid_eligible"]),
                    "delta_rmse_c": self._optional_float(row.get("delta_rmse_c")),
                    "delta_mae_c": self._optional_float(row.get("delta_mae_c")),
                    "delta_abs_residual_mean_c": self._optional_float(
                        row.get("delta_abs_residual_mean_c")
                    ),
                    "rows": int(row.get("rows_baseline") or 0),
                }
                for row in regime_comparison.to_dict(orient="records")
            },
            guard_stations=selected_guard_stations,
            selector_metadata={
                "min_rmse_improvement_c": min_rmse_improvement_c,
                "min_mae_improvement_c": min_mae_improvement_c,
                "min_abs_bias_improvement_c": min_abs_bias_improvement_c,
                "min_validation_rows": min_validation_rows,
            },
        )
        hybrid_predictions = self._compose_hybrid_predictions(
            baseline_predictions=baseline.predictions,
            warm_predictions=warm.predictions,
            selector=selector,
        )
        hybrid_report, grouped_frames = CalibrationEvaluationService(
            self.runtime_config.calibration
        ).summarize_predictions(
            hybrid_predictions,
            mode="guarded_hybrid",
        )
        report = self._hybrid_report(
            baseline=baseline,
            warm=warm,
            hybrid_report=hybrid_report,
            regime_comparison=regime_comparison,
            priority_regimes=selected_priority_regimes,
            guard_stations=selected_guard_stations,
        )
        tables: dict[str, pd.DataFrame] = {
            "regime_comparison": regime_comparison,
            "hybrid_predictions": hybrid_predictions,
            **grouped_frames,
        }
        return HybridSelectorArtifacts(
            selector=selector,
            report=report,
            comparison_report=comparison_report,
            tables=tables,
        )

    def _regime_comparison_frame(
        self,
        *,
        baseline: VariantEvaluationArtifacts,
        warm: VariantEvaluationArtifacts,
        priority_regimes: list[str],
        guard_stations: list[str],
        min_rmse_improvement_c: float,
        min_mae_improvement_c: float,
        min_abs_bias_improvement_c: float,
        min_validation_rows: int,
    ) -> pd.DataFrame:
        baseline_frame = self._group_frame(baseline.predictions, "station_lead_time_bucket")
        warm_frame = self._group_frame(warm.predictions, "station_lead_time_bucket")
        merged = baseline_frame.merge(
            warm_frame,
            on="group",
            how="outer",
            suffixes=("_baseline", "_warm"),
        )
        allowed_regimes = {item.strip() for item in priority_regimes if item.strip()}
        baseline_trusted = {
            str(item.get("group"))
            for item in baseline.walk_forward_report.get("trust_summary", {}).get(
                "trusted_station_lead_regimes",
                [],
            )
            if item.get("group")
        }

        rows: list[dict[str, Any]] = []
        for record in merged.to_dict(orient="records"):
            regime_key = str(record.get("group") or "")
            station_code = regime_key.split("|", 1)[0]
            delta_rmse = self._delta(
                record.get("rmse_baseline"),
                record.get("rmse_warm"),
            )
            delta_mae = self._delta(
                record.get("mae_baseline"),
                record.get("mae_warm"),
            )
            delta_abs_bias = self._delta(
                abs(self._optional_float(record.get("residual_mean_baseline")) or 0.0),
                abs(self._optional_float(record.get("residual_mean_warm")) or 0.0),
            )
            baseline_rows = int(record.get("rows_baseline") or 0)
            warm_rows = int(record.get("rows_warm") or 0)
            selected_model_variant = BucketProbabilityModel.BASELINE_VARIANT
            selection_reason = "baseline_default"
            hybrid_eligible = False

            if station_code in {item.upper() for item in guard_stations}:
                selection_reason = "guard_station_protected"
            elif regime_key not in allowed_regimes:
                selection_reason = "outside_initial_priority_allowlist"
            elif regime_key in baseline_trusted:
                selection_reason = "baseline_trusted_regime"
            elif baseline_rows < min_validation_rows or warm_rows < min_validation_rows:
                selection_reason = "insufficient_validation_rows"
            elif delta_rmse < min_rmse_improvement_c:
                selection_reason = "insufficient_rmse_gain"
            elif delta_mae < min_mae_improvement_c:
                selection_reason = "insufficient_mae_gain"
            elif delta_abs_bias < min_abs_bias_improvement_c:
                selection_reason = "insufficient_bias_gain"
            else:
                hybrid_eligible = True
                selected_model_variant = BucketProbabilityModel.WARM_UPLIFT_VARIANT
                selection_reason = "warm_uplift_clear_regime_gain"

            rows.append(
                {
                    "group": regime_key,
                    "station_code": station_code,
                    "rows_baseline": baseline_rows,
                    "rows_warm": warm_rows,
                    "rmse_baseline": self._optional_float(record.get("rmse_baseline")),
                    "rmse_warm": self._optional_float(record.get("rmse_warm")),
                    "mae_baseline": self._optional_float(record.get("mae_baseline")),
                    "mae_warm": self._optional_float(record.get("mae_warm")),
                    "residual_mean_baseline": self._optional_float(
                        record.get("residual_mean_baseline")
                    ),
                    "residual_mean_warm": self._optional_float(
                        record.get("residual_mean_warm")
                    ),
                    "delta_rmse_c": delta_rmse,
                    "delta_mae_c": delta_mae,
                    "delta_abs_residual_mean_c": delta_abs_bias,
                    "baseline_trusted": regime_key in baseline_trusted,
                    "hybrid_eligible": hybrid_eligible,
                    "selected_model_variant": selected_model_variant,
                    "selection_reason": selection_reason,
                }
            )

        result = pd.DataFrame.from_records(rows)
        if result.empty:
            return result
        return result.sort_values(
            by=["hybrid_eligible", "delta_rmse_c", "group"],
            ascending=[False, False, True],
        ).reset_index(drop=True)

    def _compose_hybrid_predictions(
        self,
        *,
        baseline_predictions: pd.DataFrame,
        warm_predictions: pd.DataFrame,
        selector: GuardedHybridSelector,
    ) -> pd.DataFrame:
        if baseline_predictions.empty:
            return pd.DataFrame()
        join_columns = [
            "fold_index",
            "target_date",
            "forecast_init_time",
            "station_code",
            "lead_time_bucket",
            "forecast_source",
        ]
        warm_lookup = {
            self._prediction_key(row, join_columns): row
            for row in warm_predictions.to_dict(orient="records")
        }
        rows: list[dict[str, Any]] = []
        for baseline_row in baseline_predictions.to_dict(orient="records"):
            selection = selector.inspect_selection(baseline_row)
            key = self._prediction_key(baseline_row, join_columns)
            chosen_row = baseline_row
            if (
                selection["selected_model_variant"]
                == BucketProbabilityModel.WARM_UPLIFT_VARIANT
                and key in warm_lookup
            ):
                chosen_row = warm_lookup[key]
            else:
                selection["fallback_to_baseline"] = True
            payload = dict(chosen_row)
            payload["model_variant"] = "guarded_hybrid_selector"
            payload["probability_mode"] = selector.mode_name
            payload["selected_model_variant"] = selection["selected_model_variant"]
            payload["selection_reason"] = selection["selection_reason"]
            payload["hybrid_eligible"] = bool(selection["hybrid_eligible"])
            payload["fallback_to_baseline"] = bool(selection["fallback_to_baseline"])
            rows.append(payload)
        return pd.DataFrame.from_records(rows)

    def _hybrid_report(
        self,
        *,
        baseline: VariantEvaluationArtifacts,
        warm: VariantEvaluationArtifacts,
        hybrid_report: dict[str, Any],
        regime_comparison: pd.DataFrame,
        priority_regimes: list[str],
        guard_stations: list[str],
    ) -> dict[str, Any]:
        baseline_trust = baseline.walk_forward_report.get("trust_summary", {})
        warm_trust = warm.walk_forward_report.get("trust_summary", {})
        hybrid_trust = hybrid_report.get("trust_summary", {})
        eligible_regimes = (
            regime_comparison[regime_comparison["hybrid_eligible"]].copy()
            if not regime_comparison.empty
            else pd.DataFrame()
        )
        guard_metrics = self._tri_variant_metrics(
            baseline.predictions,
            warm.predictions,
            hybrid_report=hybrid_report,
            groups=guard_stations,
            group_column="station_code",
        )
        priority_metrics = self._tri_variant_metrics(
            baseline.predictions,
            warm.predictions,
            hybrid_report=hybrid_report,
            groups=priority_regimes,
            group_column="station_lead_time_bucket",
        )
        recommendation = self._recommend_hybrid(
            baseline_report=baseline.walk_forward_report,
            hybrid_report=hybrid_report,
            guard_metrics=guard_metrics,
            priority_metrics=priority_metrics,
        )
        return {
            "status": "ok",
            "selection_summary": {
                "eligible_regime_count": int(eligible_regimes.shape[0]),
                "eligible_regimes": eligible_regimes["group"].tolist(),
            },
            "baseline": {
                "overall": baseline.walk_forward_report.get("overall", {}),
                "trust_summary": baseline_trust,
            },
            "warm_uplift": {
                "overall": warm.walk_forward_report.get("overall", {}),
                "trust_summary": warm_trust,
            },
            "hybrid": {
                "overall": hybrid_report.get("overall", {}),
                "trust_summary": hybrid_trust,
            },
            "priority_regimes": priority_metrics,
            "guard_stations": guard_metrics,
            "regime_rules": eligible_regimes.to_dict(orient="records"),
            "recommendation": recommendation,
        }

    def _tri_variant_metrics(
        self,
        baseline_predictions: pd.DataFrame,
        warm_predictions: pd.DataFrame,
        *,
        hybrid_report: dict[str, Any],
        groups: list[str],
        group_column: str,
    ) -> list[dict[str, Any]]:
        hybrid_lookup = hybrid_report.get(
            "by_station" if group_column == "station_code" else "by_station_lead_time_bucket",
            {},
        )
        rows: list[dict[str, Any]] = []
        for group in groups:
            baseline_metrics = ModelSelectionService._metrics_from_predictions(
                baseline_predictions[baseline_predictions[group_column] == group].copy()
            )
            warm_metrics = ModelSelectionService._metrics_from_predictions(
                warm_predictions[warm_predictions[group_column] == group].copy()
            )
            rows.append(
                {
                    "group": group,
                    "baseline": baseline_metrics,
                    "warm_uplift": warm_metrics,
                    "hybrid": hybrid_lookup.get(group, {}),
                }
            )
        return rows

    def _group_frame(self, predictions: pd.DataFrame, group_column: str) -> pd.DataFrame:
        if predictions.empty:
            return pd.DataFrame()
        rows: list[dict[str, Any]] = []
        for group, group_frame in predictions.groupby(group_column, dropna=False):
            if pd.isna(group):
                continue
            rows.append(
                {
                    "group": str(group),
                    **ModelSelectionService._metrics_from_predictions(group_frame.copy()),
                }
            )
        return pd.DataFrame.from_records(rows)

    def _recommend_hybrid(
        self,
        *,
        baseline_report: dict[str, Any],
        hybrid_report: dict[str, Any],
        guard_metrics: list[dict[str, Any]],
        priority_metrics: list[dict[str, Any]],
    ) -> dict[str, Any]:
        baseline_trusted = baseline_report.get("trust_summary", {}).get(
            "trusted_station_lead_regimes",
            [],
        )
        hybrid_trusted = hybrid_report.get("trust_summary", {}).get(
            "trusted_station_lead_regimes",
            [],
        )
        guard_failures = [
            item
            for item in guard_metrics
            if (
                (item.get("hybrid", {}).get("rmse") or 0.0)
                > ((item.get("baseline", {}).get("rmse") or 0.0) + 0.25)
                or (item.get("hybrid", {}).get("mae") or 0.0)
                > ((item.get("baseline", {}).get("mae") or 0.0) + 0.15)
            )
        ]
        weak_improvements = [
            (item.get("baseline", {}).get("rmse") or 0.0)
            - (item.get("hybrid", {}).get("rmse") or 0.0)
            for item in priority_metrics
            if item.get("hybrid")
        ]
        baseline_overall = baseline_report.get("overall", {})
        hybrid_overall = hybrid_report.get("overall", {})
        bucket_guard_failure = (
            (hybrid_overall.get("bucket_log_loss") or 0.0)
            > ((baseline_overall.get("bucket_log_loss") or 0.0) + 0.10)
            or (hybrid_overall.get("bucket_brier_score") or 0.0)
            > ((baseline_overall.get("bucket_brier_score") or 0.0) + 0.05)
        )
        mean_weak_improvement = (
            float(sum(weak_improvements) / len(weak_improvements))
            if weak_improvements
            else 0.0
        )
        promote = (
            len(hybrid_trusted) >= len(baseline_trusted)
            and not guard_failures
            and mean_weak_improvement >= 5.0
            and not bucket_guard_failure
        )
        reason = "hybrid_improves_weak_regimes_and_preserves_guardrails"
        if guard_failures:
            reason = "hybrid_harms_guard_stations"
        elif bucket_guard_failure:
            reason = "hybrid_worsens_bucket_metrics"
        elif len(hybrid_trusted) < len(baseline_trusted):
            reason = "hybrid_reduces_trusted_regime_count"
        elif mean_weak_improvement < 5.0:
            reason = "hybrid_not_materially_better_on_weak_regimes"
        return {
            "recommended_variant": "guarded_hybrid_selector" if promote else "baseline_gbr",
            "promote_to_default": promote,
            "reason": reason,
            "mean_priority_rmse_improvement_c": mean_weak_improvement,
            "guard_failures": guard_failures,
            "bucket_guard_failure": bucket_guard_failure,
            "baseline_trusted_regime_count": len(baseline_trusted),
            "hybrid_trusted_regime_count": len(hybrid_trusted),
        }

    @staticmethod
    def _prediction_key(row: dict[str, Any], columns: list[str]) -> tuple[Any, ...]:
        return tuple(row.get(column) for column in columns)

    @staticmethod
    def _delta(baseline: Any, candidate: Any) -> float:
        baseline_value = float(baseline or 0.0)
        candidate_value = float(candidate or 0.0)
        return baseline_value - candidate_value

    @staticmethod
    def _optional_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
