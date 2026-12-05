"""Run repeated dry-run maker validation for RJTT and EDDM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from weather_polymarket_bot.config import AppSettings, RuntimeConfig
from weather_polymarket_bot.pipelines import run_market_maker
from weather_polymarket_bot.services.market_maker_validation_service import (
    MarketMakerValidationService,
)


def run(
    settings: AppSettings,
    runtime_config: RuntimeConfig,
    *,
    output_dir: str = "artifacts/market_maker_validation",
    refresh_markets: bool = False,
    iterations: int = 1,
    sleep_seconds: float = 0.0,
    history_signal_limit: int = 1000,
) -> dict[str, Any]:
    runtime_config.market_making.enabled = True
    raw_dir = str(Path(output_dir) / "raw")
    raw_summary = run_market_maker.run(
        settings,
        runtime_config,
        output_dir=raw_dir,
        refresh_markets=refresh_markets,
        iterations=iterations,
        sleep_seconds=sleep_seconds,
        mode="dry_run",
        history_signal_limit=history_signal_limit,
    )
    artifact_paths = raw_summary["artifact_paths"]
    actions = _read_csv(artifact_paths["quote_actions"])
    contexts = _read_csv(artifact_paths["quote_contexts"])
    fills = _read_csv(artifact_paths["fills"])
    iterations_frame = _read_csv(artifact_paths["iteration_summary"])

    validator = MarketMakerValidationService(
        target_regimes=runtime_config.market_making.allowed_regimes,
        max_live_quotes=runtime_config.market_making.max_live_quotes,
    )
    validation = validator.build_validation(
        actions_frame=actions,
        contexts_frame=contexts,
        fills_frame=fills,
        iteration_frame=iterations_frame,
        market_maker_report=raw_summary["market_maker_report"],
    )
    validation_paths = validator.write_artifacts(
        output_dir=output_dir,
        validation=validation,
    )
    summary = {
        "status": "ok",
        "output_dir": output_dir,
        "raw_output_dir": raw_dir,
        "iterations": iterations,
        "sleep_seconds": sleep_seconds,
        "history_signal_limit": history_signal_limit,
        "raw_summary_path": str(Path(raw_dir) / "daily_summary.json"),
        "raw_quote_mode_comparison_path": str(Path(raw_dir) / "quote_mode_comparison.json"),
        "validation_artifact_paths": validation_paths,
        "live_readiness": validation["live_readiness"],
    }
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "daily_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _read_csv(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)
