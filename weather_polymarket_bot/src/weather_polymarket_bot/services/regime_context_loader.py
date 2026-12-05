"""Helpers for loading regime context from multiple artifact formats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_QUALITY_LIMITED_REASONS = {
    "high_rmse",
    "high_residual_variance",
    "poor_bucket_metrics",
    "high_below_threshold_rate",
}


def load_json(path_str: str) -> dict[str, Any] | None:
    """Load a JSON artifact if it exists."""

    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_regime_context(path_str: str, regime_key: str) -> dict[str, Any] | None:
    """Load regime metrics from either a regime-audit or walk-forward artifact."""

    payload = load_json(path_str)
    if payload is None:
        return None
    return _from_regime_audit(payload, regime_key) or _from_walk_forward(payload, regime_key)


def load_historical_focus_context(
    path_str: str,
    regimes: list[str],
) -> dict[str, Any] | None:
    """Load per-regime historical focus payloads when present."""

    payload = load_json(path_str)
    if payload is None:
        return None
    focus_payload = payload.get("focus_regimes", {})
    return {regime: focus_payload.get(regime, {}) for regime in regimes}


def _from_regime_audit(payload: dict[str, Any], regime_key: str) -> dict[str, Any] | None:
    for section in (
        "trusted_regimes",
        "quality_limited_regimes",
        "closest_to_trusted",
        "missing_observation_blocked_regimes",
    ):
        for item in payload.get(section, []):
            if item.get("regime_key") == regime_key:
                return item
    return None


def _from_walk_forward(payload: dict[str, Any], regime_key: str) -> dict[str, Any] | None:
    metrics = payload.get("by_station_lead_time_bucket", {}).get(regime_key)
    trust_summary = payload.get("trust_summary", {})
    trusted_item = next(
        (
            item
            for item in trust_summary.get("trusted_station_lead_regimes", [])
            if item.get("group") == regime_key
        ),
        None,
    )
    weak_item = next(
        (
            item
            for item in trust_summary.get("weak_station_lead_regimes", [])
            if item.get("group") == regime_key
        ),
        None,
    )
    trust_item = trusted_item or weak_item
    if metrics is None and trust_item is None:
        return None
    station_code, _, lead_time_bucket = regime_key.partition("|")
    trust_status = "trusted" if trusted_item is not None else "weak"
    trust_failure_reason = None if trusted_item is not None else _clean_reason(weak_item)
    rows_needed = int(trust_item.get("rows_needed_for_trust", 0)) if trust_item else 0
    dates_needed = int(trust_item.get("unique_dates_needed_for_trust", 0)) if trust_item else 0
    return {
        "station_code": station_code,
        "lead_time_bucket": lead_time_bucket,
        "walk_forward_rows": int(metrics.get("rows", trust_item.get("rows", 0)))
        if metrics or trust_item
        else 0,
        "walk_forward_unique_target_dates": int(
            metrics.get("unique_target_dates", trust_item.get("unique_target_dates", 0))
        )
        if metrics or trust_item
        else 0,
        "rmse": _float_or_none(metrics.get("rmse") if metrics else None),
        "mae": _float_or_none(metrics.get("mae") if metrics else None),
        "residual_std": _float_or_none(metrics.get("residual_std") if metrics else None),
        "below_threshold_rate": _float_or_none(
            metrics.get("below_threshold_rate") if metrics else None
        ),
        "top_outcome_hit_rate": _float_or_none(
            metrics.get("top_outcome_hit_rate") if metrics else None
        ),
        "bucket_brier_score": _float_or_none(
            metrics.get("bucket_brier_score") if metrics else None
        ),
        "bucket_log_loss": _float_or_none(metrics.get("bucket_log_loss") if metrics else None),
        "coverage_count_mean": _float_or_none(
            metrics.get("coverage_count_mean") if metrics else None
        ),
        "coverage_count_median": _float_or_none(
            metrics.get("coverage_count_median") if metrics else None
        ),
        "trust_status": trust_status,
        "trust_failure_reason": trust_failure_reason,
        "rows_needed_for_min_station_lead_history": rows_needed,
        "dates_needed_for_regime_trust": dates_needed,
        "trust_gap_score": rows_needed * 10 + dates_needed,
        "quality_limited": trust_failure_reason in _QUALITY_LIMITED_REASONS,
        "near_threshold": (rows_needed > 0 and rows_needed <= 4)
        or (dates_needed > 0 and dates_needed <= 2),
        "regime_key": regime_key,
    }


def _clean_reason(item: dict[str, Any] | None) -> str | None:
    if item is None:
        return None
    value = item.get("reason")
    if value in (None, ""):
        return None
    return str(value)


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
