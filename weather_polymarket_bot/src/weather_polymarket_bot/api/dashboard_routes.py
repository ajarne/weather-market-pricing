"""API routes for trust dashboard and backfill operations."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

dashboard_router = APIRouter(prefix="/dashboard", tags=["dashboard"])


def _artifact_dir(request: Request) -> Path:
    return request.app.state.settings.resolved_model_artifact_dir


def _sanitize_nans(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None for JSON serialization."""
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize_nans(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_nans(v) for v in obj]
    return obj


@dashboard_router.get("/trust")
def get_trust_dashboard(request: Request):
    """Return the latest trust dashboard report."""
    path = _artifact_dir(request) / "trust_dashboard_report.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Trust dashboard report not found. Run 'wpb trust-dashboard' first.",
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    return _sanitize_nans(data)


@dashboard_router.get("/backfill-plan")
def get_backfill_plan(request: Request):
    """Return the latest bulk backfill plan."""
    path = _artifact_dir(request) / "bulk_backfill_plan.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Backfill plan not found. Run 'wpb plan-bulk-backfill' first.",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@dashboard_router.get("/evaluation")
def get_evaluation_report(request: Request):
    """Return the latest walk-forward evaluation report."""
    path = _artifact_dir(request) / "current_walk_forward_report.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Evaluation report not found. Run 'wpb evaluate-calibration' first.",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@dashboard_router.get("/regime-coverage")
def get_regime_coverage(request: Request):
    """Return the latest regime coverage audit."""
    path = _artifact_dir(request) / "regime_coverage_audit.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Regime coverage audit not found. Run 'wpb regime-coverage-audit' first.",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@dashboard_router.get("/performance")
def get_performance(request: Request):
    """Return paper trading performance data from all artifact sources."""
    base = _artifact_dir(request)
    pt_dir = base / "primary_paper_trading"

    result: dict[str, Any] = {"status": "ok"}

    # Workflow summary (main paper trading output)
    workflow_path = pt_dir / "workflow_summary.json"
    if workflow_path.exists():
        result["workflow"] = _sanitize_nans(
            json.loads(workflow_path.read_text(encoding="utf-8"))
        )
    else:
        result["workflow"] = None

    # Daily summary
    daily_path = pt_dir / "daily_summary.json"
    if daily_path.exists():
        result["daily_summary"] = _sanitize_nans(
            json.loads(daily_path.read_text(encoding="utf-8"))
        )
    else:
        result["daily_summary"] = None

    # Lane performance
    lane_path = pt_dir / "lane_performance_summary.json"
    if lane_path.exists():
        result["lane_performance"] = _sanitize_nans(
            json.loads(lane_path.read_text(encoding="utf-8"))
        )
    else:
        result["lane_performance"] = None

    # Lane comparison
    comparison_path = pt_dir / "lane_comparison_report.json"
    if comparison_path.exists():
        result["lane_comparison"] = _sanitize_nans(
            json.loads(comparison_path.read_text(encoding="utf-8"))
        )
    else:
        result["lane_comparison"] = None

    # Blocked reasons
    blocked_path = pt_dir / "blocked_reason_summary.json"
    if blocked_path.exists():
        result["blocked_reasons"] = _sanitize_nans(
            json.loads(blocked_path.read_text(encoding="utf-8"))
        )
    else:
        result["blocked_reasons"] = None

    # Trust dashboard (for regime context)
    trust_path = base / "trust_dashboard_report.json"
    if trust_path.exists():
        result["trust"] = _sanitize_nans(
            json.loads(trust_path.read_text(encoding="utf-8"))
        )
    else:
        result["trust"] = None

    # Paper trade report (if exists)
    paper_path = base / "paper_trade_report.json"
    if paper_path.exists():
        result["paper_trade_report"] = _sanitize_nans(
            json.loads(paper_path.read_text(encoding="utf-8"))
        )
    else:
        result["paper_trade_report"] = None

    # Collect run history from daily summary artifacts.
    # Read most-recent files first and cap the returned window so the endpoint
    # stays fast as runs accumulate (a year of daily runs would otherwise do
    # 365 file reads per request).
    run_history: list[dict[str, Any]] = []
    history_dir = base / "paper_trade_history"
    history_limit = 60
    if history_dir.exists():
        # Files are named `YYYY-MM-DD_run.json`, so lexicographic sort == chronological.
        files = sorted(history_dir.glob("*.json"), reverse=True)[:history_limit]
        for f in reversed(files):
            try:
                entry = json.loads(f.read_text(encoding="utf-8"))
                entry["_filename"] = f.name
                run_history.append(_sanitize_nans(entry))
            except (json.JSONDecodeError, OSError):
                continue
    result["run_history"] = run_history

    return result
