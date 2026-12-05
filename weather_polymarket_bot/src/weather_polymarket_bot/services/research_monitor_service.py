"""Daily monitoring mode for fair probabilities, headline quotes, and executable liquidity."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


class ResearchMonitorService:
    """Persist daily monitoring snapshots without attempting execution."""

    def build_monitor_frame(
        self,
        *,
        rows: list[dict[str, Any]],
        run_timestamp: datetime,
        interesting_edge_threshold: float,
        hybrid_regimes: list[str],
    ) -> pd.DataFrame:
        frame = pd.DataFrame(rows)
        if frame.empty:
            return frame
        enriched = frame.copy()
        defaults = {
            "fair_no_probability": None,
            "yes_executable_ask": None,
            "no_executable_ask": None,
            "selected_direction": "none",
            "attractive_direction": "none",
            "attractive_side_executable": False,
            "no_attractive_yes_but_attractive_no": False,
            "no_real_edge_in_any_direction": False,
            "directional_edge_but_not_executable": False,
        }
        for column, default in defaults.items():
            if column not in enriched.columns:
                enriched[column] = default
        snapshot_time = run_timestamp.astimezone(UTC).isoformat()
        enriched["run_timestamp"] = snapshot_time
        enriched["headline_yes_edge"] = enriched.apply(
            lambda row: self._edge(row.get("fair_probability"), row.get("displayed_best_ask")),
            axis=1,
        )
        enriched["buy_yes_executable_edge"] = enriched.apply(
            lambda row: self._edge(row.get("fair_probability"), row.get("yes_executable_ask")),
            axis=1,
        )
        enriched["buy_no_executable_edge"] = enriched.apply(
            lambda row: self._edge(row.get("fair_no_probability"), row.get("no_executable_ask")),
            axis=1,
        )
        enriched["headline_edge"] = enriched["headline_yes_edge"]
        enriched["executable_edge"] = enriched.apply(
            lambda row: self._selected_executable_edge(row),
            axis=1,
        )
        enriched["execution_available"] = enriched.apply(
            lambda row: bool(row.get("attractive_side_executable"))
            or pd.notna(row.get("executable_ask")),
            axis=1,
        )
        enriched["headline_available"] = enriched["displayed_best_ask"].notna() | enriched[
            "displayed_best_bid"
        ].notna()
        enriched["regime_bucket"] = enriched.apply(
            lambda row: self._regime_bucket(
                regime_key=row.get("regime_key"),
                regime_trust_status=row.get("regime_trust_status"),
                hybrid_regimes=hybrid_regimes,
            ),
            axis=1,
        )
        headline_edges = pd.to_numeric(enriched["headline_edge"], errors="coerce")
        executable_edges = pd.to_numeric(enriched["executable_edge"], errors="coerce")
        enriched["interesting_headline_discrepancy"] = (
            headline_edges.fillna(0.0) >= interesting_edge_threshold
        )
        enriched["interesting_executable_discrepancy"] = (
            executable_edges.fillna(0.0) >= interesting_edge_threshold
        )
        enriched["interesting_opportunity_side"] = enriched["attractive_direction"]
        enriched["interesting_opportunity_executable"] = enriched[
            "attractive_side_executable"
        ].fillna(False)
        enriched["no_attractive_yes_but_attractive_no"] = enriched[
            "no_attractive_yes_but_attractive_no"
        ].fillna(False)
        enriched["no_real_edge_in_any_direction"] = enriched[
            "no_real_edge_in_any_direction"
        ].fillna(False)
        enriched["directional_edge_but_not_executable"] = enriched[
            "directional_edge_but_not_executable"
        ].fillna(False)
        return enriched

    def write_artifacts(
        self,
        *,
        frame: pd.DataFrame,
        report_path: str,
        latest_outcomes_path: str,
        history_path: str,
        history_summary_path: str,
    ) -> dict[str, Any]:
        report = self._report(frame=frame, history_path=history_path)
        report_file = Path(report_path)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

        latest_file = Path(latest_outcomes_path)
        latest_file.parent.mkdir(parents=True, exist_ok=True)
        output = frame.copy()
        if "pricing_reasons" in output.columns:
            output["pricing_reasons"] = output["pricing_reasons"].apply(json.dumps)
        output.to_csv(latest_file, index=False)

        history_file = Path(history_path)
        history_file.parent.mkdir(parents=True, exist_ok=True)
        self._append_history(frame=output, history_path=history_file)

        history_summary = self._history_summary(history_file)
        history_summary_file = Path(history_summary_path)
        history_summary_file.parent.mkdir(parents=True, exist_ok=True)
        history_summary_file.write_text(json.dumps(history_summary, indent=2), encoding="utf-8")
        return report

    @staticmethod
    def _edge(fair_probability: Any, market_price: Any) -> float | None:
        try:
            if fair_probability is None or market_price is None:
                return None
            return float(fair_probability) - float(market_price)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _regime_bucket(
        *,
        regime_key: Any,
        regime_trust_status: Any,
        hybrid_regimes: list[str],
    ) -> str:
        if str(regime_trust_status) == "trusted":
            return "trusted"
        if regime_key is not None and str(regime_key) in hybrid_regimes:
            return "hybrid_monitor"
        return "other"

    def _report(self, *, frame: pd.DataFrame, history_path: str) -> dict[str, Any]:
        if frame.empty:
            return {"status": "no_rows", "history_path": history_path}
        subset_trusted = frame[frame["regime_bucket"] == "trusted"]
        subset_hybrid = frame[frame["regime_bucket"] == "hybrid_monitor"]
        return {
            "status": "ok",
            "run_timestamp": str(frame["run_timestamp"].iloc[0]),
            "history_path": history_path,
            "overall": self._summary(frame),
            "trusted": self._summary(subset_trusted),
            "hybrid_monitor": self._summary(subset_hybrid),
            "by_regime_bucket": {
                bucket: self._summary(group)
                for bucket, group in frame.groupby("regime_bucket", dropna=False)
            },
            "bottleneck_counts": self._counter(frame, "bottleneck_category"),
            "blocked_reason_counts": self._counter(frame, "blocked_reason"),
            "fetch_status_counts": self._counter(frame, "fetch_status"),
            "directional_summary": self._directional_summary(frame),
        }

    def _summary(self, frame: pd.DataFrame) -> dict[str, Any]:
        if frame.empty:
            return {
                "row_count": 0,
                "market_count": 0,
                "regime_count": 0,
                "headline_available_count": 0,
                "execution_available_count": 0,
                "interesting_headline_discrepancy_count": 0,
                "interesting_executable_discrepancy_count": 0,
                "average_headline_edge": None,
                "average_executable_edge": None,
                "average_spread": None,
                "average_ask_depth": None,
                "no_attractive_yes_but_attractive_no_count": 0,
                "no_real_edge_in_any_direction_count": 0,
                "directional_edge_but_not_executable_count": 0,
            }
        headline_edges = frame["headline_edge"].dropna()
        executable_edges = frame["executable_edge"].dropna()
        spreads = frame["spread"].dropna()
        ask_depths = frame["ask_depth"].dropna()
        return {
            "row_count": len(frame),
            "market_count": int(frame["market_group_id"].nunique()),
            "regime_count": int(frame["regime_key"].nunique()),
            "headline_available_count": int(frame["headline_available"].fillna(False).sum()),
            "execution_available_count": int(frame["execution_available"].fillna(False).sum()),
            "interesting_headline_discrepancy_count": int(
                frame["interesting_headline_discrepancy"].fillna(False).sum()
            ),
            "interesting_executable_discrepancy_count": int(
                frame["interesting_executable_discrepancy"].fillna(False).sum()
            ),
            "average_headline_edge": None if headline_edges.empty else float(headline_edges.mean()),
            "average_executable_edge": (
                None if executable_edges.empty else float(executable_edges.mean())
            ),
            "average_spread": None if spreads.empty else float(spreads.mean()),
            "average_ask_depth": None if ask_depths.empty else float(ask_depths.mean()),
            "no_attractive_yes_but_attractive_no_count": int(
                frame["no_attractive_yes_but_attractive_no"].fillna(False).sum()
            ),
            "no_real_edge_in_any_direction_count": int(
                frame["no_real_edge_in_any_direction"].fillna(False).sum()
            ),
            "directional_edge_but_not_executable_count": int(
                frame["directional_edge_but_not_executable"].fillna(False).sum()
            ),
        }

    @staticmethod
    def _counter(frame: pd.DataFrame, column: str) -> dict[str, int]:
        if column not in frame.columns:
            return {}
        counts = frame[column].dropna().astype(str).value_counts().sort_index()
        return {str(key): int(value) for key, value in counts.items()}

    @staticmethod
    def _append_history(*, frame: pd.DataFrame, history_path: Path) -> None:
        if frame.empty:
            return
        if history_path.exists():
            existing = pd.read_csv(history_path)
            combined = pd.concat([existing, frame], ignore_index=True)
        else:
            combined = frame.copy()
        subset = ["run_timestamp", "market_group_id", "outcome_label", "regime_key"]
        combined = combined.drop_duplicates(subset=subset, keep="last")
        combined.to_csv(history_path, index=False)

    @staticmethod
    def _selected_executable_edge(row: pd.Series) -> float | None:
        direction = str(row.get("selected_direction") or "none")
        if direction == "buy_yes":
            return ResearchMonitorService._edge(
                row.get("fair_probability"),
                row.get("yes_executable_ask"),
            )
        if direction == "buy_no":
            return ResearchMonitorService._edge(
                row.get("fair_no_probability"),
                row.get("no_executable_ask"),
            )
        if bool(row.get("no_attractive_yes_but_attractive_no")):
            return ResearchMonitorService._edge(
                row.get("fair_no_probability"),
                row.get("no_executable_ask"),
            )
        return ResearchMonitorService._edge(
            row.get("fair_probability"),
            row.get("yes_executable_ask"),
        )

    @staticmethod
    def _directional_summary(frame: pd.DataFrame) -> dict[str, int]:
        if frame.empty:
            return {}
        return {
            "no_attractive_yes_but_attractive_no": int(
                frame["no_attractive_yes_but_attractive_no"].fillna(False).sum()
            ),
            "no_real_edge_in_any_direction": int(
                frame["no_real_edge_in_any_direction"].fillna(False).sum()
            ),
            "directional_edge_but_not_executable": int(
                frame["directional_edge_but_not_executable"].fillna(False).sum()
            ),
        }

    def _history_summary(self, history_path: Path) -> dict[str, Any]:
        if not history_path.exists():
            return {"status": "no_history"}
        frame = pd.read_csv(history_path)
        if frame.empty:
            return {"status": "no_history_rows"}
        by_run = (
            frame.groupby("run_timestamp", dropna=False)
            .agg(
                row_count=("outcome_label", "size"),
                market_count=("market_group_id", "nunique"),
                trusted_execution_available_count=("execution_available", "sum"),
                interesting_headline_discrepancy_count=(
                    "interesting_headline_discrepancy",
                    "sum",
                ),
                interesting_executable_discrepancy_count=(
                    "interesting_executable_discrepancy",
                    "sum",
                ),
            )
            .reset_index()
        )
        trusted = frame[frame["regime_bucket"] == "trusted"]
        return {
            "status": "ok",
            "snapshot_count": int(frame["run_timestamp"].nunique()),
            "unique_market_count": int(frame["market_group_id"].nunique()),
            "unique_trusted_regime_count": int(trusted["regime_key"].nunique()),
            "trusted_execution_available_rate": (
                None
                if trusted.empty
                else float(trusted["execution_available"].astype(float).mean())
            ),
            "runs": by_run.to_dict(orient="records"),
        }
