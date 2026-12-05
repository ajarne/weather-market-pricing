"""Fast dry-run market-making logic for the narrow trusted lanes."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from weather_polymarket_bot.domain.models import MarketSignal, OutcomeSignal
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)


@dataclass
class MarketSideContext:
    """Current market state for one outcome on one chosen token side."""

    market_side_key: str
    regime_key: str
    market_group_id: str
    question: str
    station_code: str
    city: str
    target_date: str
    lead_time_bucket: str
    outcome_label: str
    token_side: str
    token_id: str
    fair_probability: float
    best_bid: float | None
    best_ask: float | None
    market_spread: float | None
    base_hybrid_buffer: float
    maker_safety_margin: float
    final_quote_buffer: float
    uncertainty_std_c: float | None
    uncertainty_tier: str
    calibration_quality_flag: str
    model_confidence_flag: str
    trust_limitation_class: str
    probability_mode: str
    selected_model_variant: str
    station_trust_status: str
    regime_trust_status: str
    trust_failure_reason: str | None
    observed_max_so_far_c: float | None
    signal_timestamp: str


@dataclass
class QuotePairPlan:
    """Desired quote plan around fair value for one market side."""

    market_side_key: str
    regime_key: str
    market_group_id: str
    question: str
    station_code: str
    city: str
    target_date: str
    lead_time_bucket: str
    outcome_label: str
    token_side: str
    token_id: str
    fair_probability: float
    base_hybrid_buffer: float
    maker_safety_margin: float
    final_quote_buffer: float
    best_bid: float | None
    best_ask: float | None
    market_spread: float | None
    target_bid_quote: float
    target_ask_quote: float
    bid_quote: float
    ask_quote: float
    bid_size_usd: float
    ask_size_usd: float
    bid_edge_ex_rebate: float
    ask_edge_ex_rebate: float
    bid_rebate_estimate: float
    ask_rebate_estimate: float
    bid_edge_including_rebate: float
    ask_edge_including_rebate: float
    uncertainty_std_c: float | None
    uncertainty_tier: str
    probability_mode: str
    selected_model_variant: str
    calibration_quality_flag: str
    model_confidence_flag: str
    station_trust_status: str
    regime_trust_status: str
    trust_failure_reason: str | None
    trust_limitation_class: str
    observed_max_so_far_c: float | None
    inventory_outcome_usd: float
    inventory_lane_usd: float
    total_inventory_usd: float
    signal_timestamp: str
    quote_priority: float
    quote_mode: str
    quote_selection_reason: str | None
    bid_enabled: bool
    ask_enabled: bool
    bid_drop_reason: str | None
    ask_drop_reason: str | None
    quote_room_status: str
    bid_price_ok: bool
    ask_price_ok: bool
    bid_side_feasible: bool
    ask_side_feasible: bool
    both_sides_feasible: bool
    bid_size_ok: bool
    ask_size_ok: bool
    bid_clipped: bool
    ask_clipped: bool
    quote_block_reason: str | None = None


@dataclass
class FillEvent:
    """Simulated maker fill when the market trades through a resting quote."""

    iteration: int
    run_timestamp: str
    market_side_key: str
    regime_key: str
    market_group_id: str
    outcome_label: str
    token_side: str
    fill_side: str
    fill_price: float
    fill_size_usd: float
    reason: str


class MarketMakingService:
    """Build quote pairs, simulate fills, and reconcile place/update/cancel actions."""

    def __init__(
        self,
        *,
        allowed_regimes: list[str],
        quoting_style: str,
        lane_quote_preference_by_regime: dict[str, str],
        maker_safety_margin_default: float,
        maker_safety_margin_by_regime: dict[str, float],
        extreme_probability_low_threshold: float,
        extreme_probability_high_threshold: float,
        clean_two_sided_max_spread_default: float,
        clean_two_sided_max_spread_by_regime: dict[str, float],
        inventory_skew_fraction: float,
        fair_move_requote_threshold_default: float,
        fair_move_requote_threshold_by_regime: dict[str, float],
        buffer_move_requote_threshold_default: float,
        buffer_move_requote_threshold_by_regime: dict[str, float],
        tick_size: float,
        min_quote_price: float,
        max_quote_price: float,
        max_quote_size_usd: float,
        min_quote_size_usd: float,
        quote_edge_scale: float,
        estimated_maker_rebate_bps: float,
        max_inventory_per_outcome_usd: float,
        max_inventory_per_lane_usd: float,
        max_total_exposure_usd: float,
        max_live_quotes: int,
        size_uncertainty_shrink_high: float,
        size_uncertainty_shrink_medium: float,
        size_confidence_shrink_medium: float,
        size_confidence_shrink_low: float,
        max_spread: float,
    ) -> None:
        self.allowed_regimes = set(allowed_regimes)
        self.quoting_style = str(quoting_style or "flexible")
        self.lane_quote_preference_by_regime = dict(lane_quote_preference_by_regime)
        self.maker_safety_margin_default = max(0.0, maker_safety_margin_default)
        self.maker_safety_margin_by_regime = dict(maker_safety_margin_by_regime)
        self.extreme_probability_low_threshold = max(0.0, extreme_probability_low_threshold)
        self.extreme_probability_high_threshold = min(1.0, extreme_probability_high_threshold)
        self.clean_two_sided_max_spread_default = max(0.0, clean_two_sided_max_spread_default)
        self.clean_two_sided_max_spread_by_regime = dict(clean_two_sided_max_spread_by_regime)
        self.inventory_skew_fraction = max(0.0, min(1.0, inventory_skew_fraction))
        self.fair_move_requote_threshold_default = max(0.0, fair_move_requote_threshold_default)
        self.fair_move_requote_threshold_by_regime = dict(
            fair_move_requote_threshold_by_regime
        )
        self.buffer_move_requote_threshold_default = max(
            0.0, buffer_move_requote_threshold_default
        )
        self.buffer_move_requote_threshold_by_regime = dict(
            buffer_move_requote_threshold_by_regime
        )
        self.tick_size = max(0.0001, tick_size)
        self.min_quote_price = min_quote_price
        self.max_quote_price = max_quote_price
        self.max_quote_size_usd = max(0.0, max_quote_size_usd)
        self.min_quote_size_usd = max(0.0, min_quote_size_usd)
        self.quote_edge_scale = max(0.001, quote_edge_scale)
        self.estimated_maker_rebate_bps = max(0.0, estimated_maker_rebate_bps)
        self.max_inventory_per_outcome_usd = max(0.0, max_inventory_per_outcome_usd)
        self.max_inventory_per_lane_usd = max(0.0, max_inventory_per_lane_usd)
        self.max_total_exposure_usd = max(0.0, max_total_exposure_usd)
        self.max_live_quotes = max(0, max_live_quotes)
        self.size_uncertainty_shrink_high = max(0.0, min(1.0, size_uncertainty_shrink_high))
        self.size_uncertainty_shrink_medium = max(
            0.0, min(1.0, size_uncertainty_shrink_medium)
        )
        self.size_confidence_shrink_medium = max(
            0.0, min(1.0, size_confidence_shrink_medium)
        )
        self.size_confidence_shrink_low = max(0.0, min(1.0, size_confidence_shrink_low))
        self.max_spread = max(0.0, max_spread)
        self.live_quote_pairs: dict[str, QuotePairPlan] = {}
        self.inventory_by_market_side: dict[str, float] = {}
        self.inventory_by_lane: dict[str, float] = {}
        self.action_rows: list[dict[str, Any]] = []
        self.fill_rows: list[dict[str, Any]] = []
        self.iteration_rows: list[dict[str, Any]] = []
        self.context_rows: list[dict[str, Any]] = []

    def process_iteration(
        self,
        *,
        signals: list[MarketSignal],
        iteration: int,
        run_timestamp: datetime,
        kill_switch: bool = False,
    ) -> dict[str, Any]:
        contexts = {} if kill_switch else self._build_contexts(signals)
        fills = self._apply_fills(
            contexts=contexts,
            iteration=iteration,
            run_timestamp=run_timestamp,
        )
        desired_pairs: dict[str, QuotePairPlan] = {}
        blocked_rows: list[dict[str, Any]] = []
        if kill_switch:
            blocked_rows.append(
                {
                    "iteration": iteration,
                    "run_timestamp": run_timestamp.astimezone(UTC).isoformat(),
                    "action": "blocked",
                    "reason": "kill_switch_enabled",
                    "regime_key": None,
                    "market_group_id": None,
                    "question": None,
                    "station_code": None,
                    "city": None,
                    "target_date": None,
                    "lead_time_bucket": None,
                    "outcome_label": None,
                    "token_side": None,
                    "token_id": None,
                    "fair_probability": None,
                    "base_hybrid_buffer": None,
                    "maker_safety_margin": None,
                    "final_quote_buffer": None,
                    "best_bid": None,
                    "best_ask": None,
                    "bid_quote": None,
                    "ask_quote": None,
                    "bid_size_usd": None,
                    "ask_size_usd": None,
                    "inventory_outcome_usd": None,
                    "inventory_lane_usd": None,
                    "total_inventory_usd": None,
                    "probability_mode": None,
                    "selected_model_variant": None,
                    "calibration_quality_flag": None,
                    "model_confidence_flag": None,
                    "station_trust_status": None,
                    "regime_trust_status": None,
                    "trust_failure_reason": None,
                    "trust_limitation_class": None,
                    "uncertainty_std_c": None,
                    "uncertainty_tier": None,
                    "observed_max_so_far_c": None,
                    "signal_timestamp": None,
                }
            )
            self.context_rows.append(
                {
                    "iteration": iteration,
                    "run_timestamp": run_timestamp.astimezone(UTC).isoformat(),
                    "regime_key": None,
                    "market_group_id": None,
                    "station_code": None,
                    "city": None,
                    "target_date": None,
                    "lead_time_bucket": None,
                    "outcome_label": None,
                    "token_side": None,
                    "token_id": None,
                    "quote_room_status": "neither",
                    "context_block_reason": "kill_switch_enabled",
                    "quote_block_reason": None,
                }
            )
        else:
            desired_pairs, blocked_rows, context_rows = self._build_quote_pairs(
                contexts=contexts,
                iteration=iteration,
                run_timestamp=run_timestamp,
            )
            self.context_rows.extend(context_rows)
        pair_limit = max(0, self.max_live_quotes // 2)
        if pair_limit > 0 and len(desired_pairs) > pair_limit:
            ranked = sorted(
                desired_pairs.values(),
                key=lambda item: item.quote_priority,
                reverse=True,
            )
            allowed_keys = {item.market_side_key for item in ranked[:pair_limit]}
            trimmed_pairs: dict[str, QuotePairPlan] = {}
            for market_side_key, pair in desired_pairs.items():
                if market_side_key in allowed_keys:
                    trimmed_pairs[market_side_key] = pair
                else:
                    blocked_rows.append(
                        self._action_row(
                            iteration=iteration,
                            run_timestamp=run_timestamp,
                            action="blocked",
                            reason="max_live_quotes_exceeded",
                            pair=pair,
                            active_pair=None,
                        )
                    )
            desired_pairs = trimmed_pairs
        reconcile_rows = self._reconcile_quote_pairs(
            desired_pairs=desired_pairs,
            contexts=contexts,
            iteration=iteration,
            run_timestamp=run_timestamp,
            removed_pair_reason_override="kill_switch_enabled" if kill_switch else None,
        )
        self.action_rows.extend(blocked_rows)
        self.action_rows.extend(reconcile_rows)
        self.fill_rows.extend([asdict(fill) for fill in fills])
        summary = self._iteration_summary(
            iteration=iteration,
            run_timestamp=run_timestamp,
            contexts=contexts,
            desired_pairs=desired_pairs,
            blocked_rows=blocked_rows,
            fills=fills,
            reconcile_rows=reconcile_rows,
        )
        self.iteration_rows.append(summary)
        return summary

    def build_report(self) -> dict[str, Any]:
        lane_rows: dict[str, dict[str, Any]] = {}
        action_frame = pd.DataFrame(self.action_rows)
        fill_frame = pd.DataFrame(self.fill_rows)
        context_frame = pd.DataFrame(self.context_rows)
        for regime_key in sorted(self.allowed_regimes):
            lane_frame = (
                action_frame.loc[action_frame["regime_key"] == regime_key].copy()
                if not action_frame.empty
                else pd.DataFrame()
            )
            lane_fills = (
                fill_frame.loc[fill_frame["regime_key"] == regime_key].copy()
                if not fill_frame.empty
                else pd.DataFrame()
            )
            lane_contexts = (
                context_frame.loc[context_frame["regime_key"] == regime_key].copy()
                if not context_frame.empty
                else pd.DataFrame()
            )
            eligible_series = lane_contexts.get("pair_eligible", pd.Series(dtype=bool))
            quote_room_series = lane_contexts.get(
                "quote_room_status", pd.Series(dtype=object)
            )
            quote_mode_series = lane_contexts.get("quote_mode", pd.Series(dtype=object))
            lane_rows[regime_key] = {
                "context_count": len(lane_contexts),
                "eligible_context_count": int(eligible_series.sum())
                if not lane_contexts.empty and "pair_eligible" in lane_contexts
                else 0,
                "both_sides_feasible_count": int(
                    (quote_room_series == "both").sum()
                )
                if not lane_contexts.empty
                else 0,
                "one_sided_feasible_count": int(
                    quote_room_series.isin(["bid_only", "ask_only"]).sum()
                )
                if not lane_contexts.empty
                else 0,
                "neither_side_feasible_count": int(
                    (quote_room_series == "neither").sum()
                )
                if not lane_contexts.empty
                else 0,
                "quote_mode_counts": self._frame_value_counts(lane_contexts, "quote_mode"),
                "selected_two_sided_count": int((quote_mode_series == "two_sided").sum())
                if not lane_contexts.empty
                else 0,
                "selected_bid_only_count": int((quote_mode_series == "bid_only").sum())
                if not lane_contexts.empty
                else 0,
                "selected_ask_only_count": int((quote_mode_series == "ask_only").sum())
                if not lane_contexts.empty
                else 0,
                "selected_neither_count": int((quote_mode_series == "neither").sum())
                if not lane_contexts.empty
                else 0,
                "quote_action_count": len(lane_frame),
                "placed_pair_count": int((lane_frame["action"] == "place").sum())
                if not lane_frame.empty
                else 0,
                "updated_pair_count": int((lane_frame["action"] == "update").sum())
                if not lane_frame.empty
                else 0,
                "kept_pair_count": int((lane_frame["action"] == "keep").sum())
                if not lane_frame.empty
                else 0,
                "cancelled_pair_count": int((lane_frame["action"] == "cancel").sum())
                if not lane_frame.empty
                else 0,
                "blocked_pair_count": int((lane_frame["action"] == "blocked").sum())
                if not lane_frame.empty
                else 0,
                "fill_count": len(lane_fills),
                "signed_inventory_usd": float(self.inventory_by_lane.get(regime_key, 0.0)),
                "context_block_reason_counts": self._frame_value_counts(
                    lane_contexts, "context_block_reason"
                ),
                "quote_block_reason_counts": self._frame_value_counts(
                    lane_contexts, "quote_block_reason"
                ),
                "action_reason_counts": self._frame_value_counts(lane_frame, "reason"),
                "average_market_spread": self._frame_average(lane_contexts, "market_spread"),
                "average_base_hybrid_buffer": self._frame_average(
                    lane_contexts, "base_hybrid_buffer"
                ),
                "average_final_quote_buffer": self._frame_average(
                    lane_contexts, "final_quote_buffer"
                ),
                "average_bid_edge_ex_rebate": self._frame_average(
                    lane_contexts, "bid_edge_ex_rebate"
                ),
                "average_ask_edge_ex_rebate": self._frame_average(
                    lane_contexts, "ask_edge_ex_rebate"
                ),
                "average_bid_edge_including_rebate": self._frame_average(
                    lane_contexts, "bid_edge_including_rebate"
                ),
                "average_ask_edge_including_rebate": self._frame_average(
                    lane_contexts, "ask_edge_including_rebate"
                ),
            }
        live_pairs = [asdict(item) for item in self.live_quote_pairs.values()]
        return {
            "status": "ok",
            "allowed_regimes": sorted(self.allowed_regimes),
            "estimated_maker_rebate_bps": self.estimated_maker_rebate_bps,
            "context_count": len(self.context_rows),
            "eligible_context_count": sum(
                1 for row in self.context_rows if bool(row.get("pair_eligible"))
            ),
            "live_quote_pair_count": len(self.live_quote_pairs),
            "fill_count": len(self.fill_rows),
            "iteration_count": len(self.iteration_rows),
            "lane_summary": lane_rows,
            "context_block_reason_counts": self._value_counts(
                self.context_rows, "context_block_reason"
            ),
            "quote_block_reason_counts": self._value_counts(
                self.context_rows, "quote_block_reason"
            ),
            "quote_room_status_counts": self._value_counts(
                self.context_rows, "quote_room_status"
            ),
            "quote_mode_counts": self._value_counts(self.context_rows, "quote_mode"),
            "inventory_by_market_side": dict(sorted(self.inventory_by_market_side.items())),
            "inventory_by_lane": dict(sorted(self.inventory_by_lane.items())),
            "live_pairs": live_pairs,
        }

    def write_artifacts(self, *, output_dir: str) -> dict[str, str]:
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        action_frame = pd.DataFrame(self.action_rows)
        fill_frame = pd.DataFrame(self.fill_rows)
        iteration_frame = pd.DataFrame(self.iteration_rows)
        context_frame = pd.DataFrame(self.context_rows)
        live_frame = pd.DataFrame([asdict(item) for item in self.live_quote_pairs.values()])
        inventory_frame = pd.DataFrame(
            [
                {
                    "market_side_key": market_side_key,
                    "signed_inventory_usd": signed_inventory,
                }
                for market_side_key, signed_inventory in sorted(
                    self.inventory_by_market_side.items()
                )
            ]
        )
        report = self.build_report()
        plain_language = self._plain_language_report(report)
        paths = {
            "report": str(root / "market_maker_report.json"),
            "plain_language": str(root / "plain_language_report.md"),
            "quote_actions": str(root / "quote_actions.csv"),
            "fills": str(root / "fill_events.csv"),
            "iteration_summary": str(root / "iteration_summary.csv"),
            "quote_contexts": str(root / "quote_contexts.csv"),
            "live_quotes": str(root / "live_quotes.csv"),
            "inventory": str(root / "inventory_state.csv"),
        }
        Path(paths["report"]).write_text(json.dumps(report, indent=2), encoding="utf-8")
        Path(paths["plain_language"]).write_text(plain_language, encoding="utf-8")
        self._write_csv(action_frame, paths["quote_actions"])
        self._write_csv(fill_frame, paths["fills"])
        self._write_csv(iteration_frame, paths["iteration_summary"])
        self._write_csv(context_frame, paths["quote_contexts"])
        self._write_csv(live_frame, paths["live_quotes"])
        self._write_csv(inventory_frame, paths["inventory"])
        return paths

    def _build_contexts(self, signals: list[MarketSignal]) -> dict[str, MarketSideContext]:
        contexts: dict[str, MarketSideContext] = {}
        for signal in signals:
            regime_key = self._regime_key(signal)
            if regime_key not in self.allowed_regimes:
                continue
            for outcome in signal.outcomes:
                token_side = self._preferred_token_side(outcome)
                if token_side is None:
                    continue
                context = self._context_from_outcome(
                    signal=signal,
                    outcome=outcome,
                    regime_key=regime_key,
                    token_side=token_side,
                )
                if context is not None:
                    contexts[context.market_side_key] = context
        return contexts

    def _context_from_outcome(
        self,
        *,
        signal: MarketSignal,
        outcome: OutcomeSignal,
        regime_key: str,
        token_side: str,
    ) -> MarketSideContext | None:
        if token_side == "yes":  # noqa: S105
            token_id = outcome.yes_token_id
            fair_probability = outcome.fair_probability
            best_bid = outcome.yes_market_bid_probability
            best_ask = outcome.yes_market_ask_probability
            absolute_hurdle = outcome.buy_yes_uncertainty_hurdle
            relative_hurdle = outcome.buy_yes_relative_hurdle
        else:
            token_id = outcome.no_token_id
            fair_probability = outcome.fair_no_probability
            best_bid = outcome.no_market_bid_probability
            best_ask = outcome.no_market_ask_probability
            absolute_hurdle = outcome.buy_no_uncertainty_hurdle
            relative_hurdle = outcome.buy_no_relative_hurdle
        if token_id in (None, "") or fair_probability is None:
            return None
        absolute_floor = max(0.0, float(absolute_hurdle or 0.0))
        relative_floor = max(0.0, float(relative_hurdle or 0.0))
        base_hybrid_buffer = max(absolute_floor, float(fair_probability) * relative_floor)
        maker_safety_margin = self.maker_safety_margin_by_regime.get(
            regime_key,
            self.maker_safety_margin_default,
        )
        spread = None
        if best_bid is not None and best_ask is not None:
            spread = float(best_ask) - float(best_bid)
        return MarketSideContext(
            market_side_key=f"{signal.market_group_id}::{outcome.outcome_label}::{token_side}",
            regime_key=regime_key,
            market_group_id=signal.market_group_id,
            question=signal.question,
            station_code=signal.feature_snapshot.station_code,
            city=str(signal.feature_snapshot.metadata.get("city", "")),
            target_date=signal.feature_snapshot.target_date.isoformat(),
            lead_time_bucket=self._lead_time_bucket(signal),
            outcome_label=outcome.outcome_label,
            token_side=token_side,
            token_id=str(token_id),
            fair_probability=float(fair_probability),
            best_bid=self._float_or_none(best_bid),
            best_ask=self._float_or_none(best_ask),
            market_spread=self._float_or_none(spread),
            base_hybrid_buffer=base_hybrid_buffer,
            maker_safety_margin=maker_safety_margin,
            final_quote_buffer=base_hybrid_buffer + maker_safety_margin,
            uncertainty_std_c=self._float_or_none(outcome.uncertainty_std_c),
            uncertainty_tier=str(outcome.uncertainty_tier or "unknown"),
            calibration_quality_flag=str(
                signal.metadata.get("calibration_quality_flag", "unknown")
            ),
            model_confidence_flag=str(signal.metadata.get("model_confidence_flag", "low")),
            trust_limitation_class=str(signal.metadata.get("trust_limitation_class", "unknown")),
            probability_mode=str(signal.metadata.get("probability_mode", "fallback_distribution")),
            selected_model_variant=str(
                signal.metadata.get("selected_model_variant", "fallback_distribution")
            ),
            station_trust_status=str(signal.metadata.get("station_trust_status", "unknown")),
            regime_trust_status=str(signal.metadata.get("regime_trust_status", "unknown")),
            trust_failure_reason=self._str_or_none(signal.metadata.get("trust_failure_reason")),
            observed_max_so_far_c=self._float_or_none(
                signal.metadata.get("observed_max_so_far_c")
            ),
            signal_timestamp=signal.created_at.astimezone(UTC).isoformat(),
        )

    def _apply_fills(
        self,
        *,
        contexts: dict[str, MarketSideContext],
        iteration: int,
        run_timestamp: datetime,
    ) -> list[FillEvent]:
        fills: list[FillEvent] = []
        remaining_pairs: dict[str, QuotePairPlan] = {}
        for market_side_key, pair in self.live_quote_pairs.items():
            context = contexts.get(market_side_key)
            if context is None:
                remaining_pairs[market_side_key] = pair
                continue
            pair_filled = False
            if (
                pair.bid_enabled
                and context.best_ask is not None
                and pair.bid_quote >= context.best_ask
            ):
                fills.append(
                    FillEvent(
                        iteration=iteration,
                        run_timestamp=run_timestamp.astimezone(UTC).isoformat(),
                        market_side_key=market_side_key,
                        regime_key=pair.regime_key,
                        market_group_id=pair.market_group_id,
                        outcome_label=pair.outcome_label,
                        token_side=pair.token_side,
                        fill_side="bid",
                        fill_price=pair.bid_quote,
                        fill_size_usd=pair.bid_size_usd,
                        reason="market_traded_through_bid",
                    )
                )
                self._update_inventory(
                    market_side_key=market_side_key,
                    regime_key=pair.regime_key,
                    delta_usd=pair.bid_size_usd,
                )
                pair_filled = True
            if (
                pair.ask_enabled
                and context.best_bid is not None
                and pair.ask_quote <= context.best_bid
            ):
                fills.append(
                    FillEvent(
                        iteration=iteration,
                        run_timestamp=run_timestamp.astimezone(UTC).isoformat(),
                        market_side_key=market_side_key,
                        regime_key=pair.regime_key,
                        market_group_id=pair.market_group_id,
                        outcome_label=pair.outcome_label,
                        token_side=pair.token_side,
                        fill_side="ask",
                        fill_price=pair.ask_quote,
                        fill_size_usd=pair.ask_size_usd,
                        reason="market_traded_through_ask",
                    )
                )
                self._update_inventory(
                    market_side_key=market_side_key,
                    regime_key=pair.regime_key,
                    delta_usd=-pair.ask_size_usd,
                )
                pair_filled = True
            if not pair_filled:
                remaining_pairs[market_side_key] = pair
        self.live_quote_pairs = remaining_pairs
        return fills

    def _build_quote_pairs(
        self,
        *,
        contexts: dict[str, MarketSideContext],
        iteration: int,
        run_timestamp: datetime,
    ) -> tuple[dict[str, QuotePairPlan], list[dict[str, Any]], list[dict[str, Any]]]:
        desired_pairs: dict[str, QuotePairPlan] = {}
        blocked_rows: list[dict[str, Any]] = []
        context_rows: list[dict[str, Any]] = []
        for context in contexts.values():
            pair = self._pair_from_context(context)
            blocked_reason = self._pair_block_reason(context)
            context_rows.append(
                self._context_row(
                    iteration=iteration,
                    run_timestamp=run_timestamp,
                    context=context,
                    pair=pair,
                    context_block_reason=blocked_reason,
                    quote_block_reason=pair.quote_block_reason,
                )
            )
            if blocked_reason is not None:
                blocked_rows.append(
                    self._action_row(
                        iteration=iteration,
                        run_timestamp=run_timestamp,
                        action="blocked",
                        reason=blocked_reason,
                        pair=None,
                        active_pair=None,
                        context=context,
                    )
                )
                continue
            if pair.quote_block_reason is not None:
                blocked_rows.append(
                    self._action_row(
                        iteration=iteration,
                        run_timestamp=run_timestamp,
                        action="blocked",
                        reason=pair.quote_block_reason,
                        pair=pair,
                        active_pair=None,
                    )
                )
                continue
            desired_pairs[pair.market_side_key] = pair
        return desired_pairs, blocked_rows, context_rows

    def _pair_block_reason(self, context: MarketSideContext) -> str | None:
        if context.station_trust_status != "trusted":
            return "station_not_trusted_for_market_making"
        if context.regime_trust_status != "trusted":
            return "regime_not_trusted_for_market_making"
        if context.probability_mode == "fallback_distribution":
            return "fallback_probability_mode"
        if context.model_confidence_flag == "low":
            return "model_confidence_low"
        if context.trust_limitation_class in {
            "fallback_distribution",
            "unseen_station",
            "thin_station_lead_history",
        }:
            return "trust_too_weak_for_market_making"
        if context.uncertainty_tier == "high":
            return "model_uncertainty_too_high"
        if context.best_bid is None and context.best_ask is None:
            return "no_reference_book"
        if context.market_spread is not None and context.market_spread > self.max_spread:
            return "spread_too_wide"
        return None

    def _pair_from_context(self, context: MarketSideContext) -> QuotePairPlan:
        target_bid_quote = max(
            self.min_quote_price,
            min(
                context.fair_probability - context.final_quote_buffer,
                self.max_quote_price,
            ),
        )
        target_ask_quote = min(
            self.max_quote_price,
            max(
                context.fair_probability + context.final_quote_buffer,
                self.min_quote_price,
            ),
        )
        bid_quote = target_bid_quote
        ask_quote = target_ask_quote
        if context.best_ask is not None:
            bid_quote = min(bid_quote, max(self.min_quote_price, context.best_ask - self.tick_size))
        if context.best_bid is not None:
            ask_quote = max(ask_quote, min(self.max_quote_price, context.best_bid + self.tick_size))

        inventory_outcome = float(self.inventory_by_market_side.get(context.market_side_key, 0.0))
        inventory_lane = float(self.inventory_by_lane.get(context.regime_key, 0.0))
        total_inventory = float(sum(abs(value) for value in self.inventory_by_market_side.values()))

        bid_size = self._quote_size(
            quote_buffer=context.final_quote_buffer,
            uncertainty_tier=context.uncertainty_tier,
            model_confidence_flag=context.model_confidence_flag,
            same_side_inventory=max(0.0, inventory_outcome),
            lane_inventory=abs(inventory_lane),
            total_inventory=total_inventory,
        )
        ask_size = self._quote_size(
            quote_buffer=context.final_quote_buffer,
            uncertainty_tier=context.uncertainty_tier,
            model_confidence_flag=context.model_confidence_flag,
            same_side_inventory=max(0.0, -inventory_outcome),
            lane_inventory=abs(inventory_lane),
            total_inventory=total_inventory,
        )
        bid_edge_ex_rebate = max(0.0, context.fair_probability - bid_quote)
        ask_edge_ex_rebate = max(0.0, ask_quote - context.fair_probability)
        bid_rebate_estimate = self._estimated_rebate_value(
            price=bid_quote,
            size_usd=bid_size,
        )
        ask_rebate_estimate = self._estimated_rebate_value(
            price=ask_quote,
            size_usd=ask_size,
        )
        bid_edge_including_rebate = bid_edge_ex_rebate + bid_rebate_estimate
        ask_edge_including_rebate = ask_edge_ex_rebate + ask_rebate_estimate

        bid_price_ok = bid_quote < context.fair_probability
        ask_price_ok = ask_quote > context.fair_probability
        bid_size_ok = bid_size >= self.min_quote_size_usd
        ask_size_ok = ask_size >= self.min_quote_size_usd
        bid_side_feasible = bid_price_ok and bid_size_ok
        ask_side_feasible = ask_price_ok and ask_size_ok
        both_sides_feasible = bid_side_feasible and ask_side_feasible and bid_quote < ask_quote
        if both_sides_feasible:
            quote_room_status = "both"
        elif bid_side_feasible:
            quote_room_status = "bid_only"
        elif ask_side_feasible:
            quote_room_status = "ask_only"
        else:
            quote_room_status = "neither"

        (
            quote_mode,
            quote_selection_reason,
            bid_enabled,
            ask_enabled,
            bid_drop_reason,
            ask_drop_reason,
            block_reason,
        ) = self._select_quote_mode(
            context=context,
            inventory_outcome=inventory_outcome,
            bid_quote=bid_quote,
            ask_quote=ask_quote,
            bid_price_ok=bid_price_ok,
            ask_price_ok=ask_price_ok,
            bid_size_ok=bid_size_ok,
            ask_size_ok=ask_size_ok,
            bid_side_feasible=bid_side_feasible,
            ask_side_feasible=ask_side_feasible,
            both_sides_feasible=both_sides_feasible,
            bid_edge_ex_rebate=bid_edge_ex_rebate,
            ask_edge_ex_rebate=ask_edge_ex_rebate,
        )
        enabled_edge = (
            (bid_edge_ex_rebate if bid_enabled else 0.0)
            + (ask_edge_ex_rebate if ask_enabled else 0.0)
        )
        enabled_size = (bid_size if bid_enabled else 0.0) + (ask_size if ask_enabled else 0.0)
        return QuotePairPlan(
            market_side_key=context.market_side_key,
            regime_key=context.regime_key,
            market_group_id=context.market_group_id,
            question=context.question,
            station_code=context.station_code,
            city=context.city,
            target_date=context.target_date,
            lead_time_bucket=context.lead_time_bucket,
            outcome_label=context.outcome_label,
            token_side=context.token_side,
            token_id=context.token_id,
            fair_probability=context.fair_probability,
            base_hybrid_buffer=context.base_hybrid_buffer,
            maker_safety_margin=context.maker_safety_margin,
            final_quote_buffer=context.final_quote_buffer,
            best_bid=context.best_bid,
            best_ask=context.best_ask,
            market_spread=context.market_spread,
            target_bid_quote=target_bid_quote,
            target_ask_quote=target_ask_quote,
            bid_quote=bid_quote,
            ask_quote=ask_quote,
            bid_size_usd=bid_size,
            ask_size_usd=ask_size,
            bid_edge_ex_rebate=bid_edge_ex_rebate,
            ask_edge_ex_rebate=ask_edge_ex_rebate,
            bid_rebate_estimate=bid_rebate_estimate,
            ask_rebate_estimate=ask_rebate_estimate,
            bid_edge_including_rebate=bid_edge_including_rebate,
            ask_edge_including_rebate=ask_edge_including_rebate,
            uncertainty_std_c=context.uncertainty_std_c,
            uncertainty_tier=context.uncertainty_tier,
            probability_mode=context.probability_mode,
            selected_model_variant=context.selected_model_variant,
            calibration_quality_flag=context.calibration_quality_flag,
            model_confidence_flag=context.model_confidence_flag,
            station_trust_status=context.station_trust_status,
            regime_trust_status=context.regime_trust_status,
            trust_failure_reason=context.trust_failure_reason,
            trust_limitation_class=context.trust_limitation_class,
            observed_max_so_far_c=context.observed_max_so_far_c,
            inventory_outcome_usd=inventory_outcome,
            inventory_lane_usd=inventory_lane,
            total_inventory_usd=total_inventory,
            signal_timestamp=context.signal_timestamp,
            quote_priority=enabled_edge * enabled_size,
            quote_mode=quote_mode,
            quote_selection_reason=quote_selection_reason,
            bid_enabled=bid_enabled,
            ask_enabled=ask_enabled,
            bid_drop_reason=bid_drop_reason,
            ask_drop_reason=ask_drop_reason,
            quote_room_status=quote_room_status,
            bid_price_ok=bid_price_ok,
            ask_price_ok=ask_price_ok,
            bid_side_feasible=bid_side_feasible,
            ask_side_feasible=ask_side_feasible,
            both_sides_feasible=both_sides_feasible,
            bid_size_ok=bid_size_ok,
            ask_size_ok=ask_size_ok,
            bid_clipped=abs(bid_quote - target_bid_quote) >= self.tick_size,
            ask_clipped=abs(ask_quote - target_ask_quote) >= self.tick_size,
            quote_block_reason=block_reason,
        )

    def _select_quote_mode(
        self,
        *,
        context: MarketSideContext,
        inventory_outcome: float,
        bid_quote: float,
        ask_quote: float,
        bid_price_ok: bool,
        ask_price_ok: bool,
        bid_size_ok: bool,
        ask_size_ok: bool,
        bid_side_feasible: bool,
        ask_side_feasible: bool,
        both_sides_feasible: bool,
        bid_edge_ex_rebate: float,
        ask_edge_ex_rebate: float,
    ) -> tuple[str, str | None, bool, bool, str | None, str | None, str | None]:
        bid_unavailable_reason = self._single_side_unavailable_reason(
            side="bid",
            bid_quote=bid_quote,
            ask_quote=ask_quote,
            price_ok=bid_price_ok,
            size_ok=bid_size_ok,
        )
        ask_unavailable_reason = self._single_side_unavailable_reason(
            side="ask",
            bid_quote=bid_quote,
            ask_quote=ask_quote,
            price_ok=ask_price_ok,
            size_ok=ask_size_ok,
        )
        if self.quoting_style == "strict_two_sided":
            if both_sides_feasible:
                return ("two_sided", "strict_two_sided_mode", True, True, None, None, None)
            return (
                "neither",
                "strict_two_sided_requires_both_sides",
                False,
                False,
                bid_unavailable_reason,
                ask_unavailable_reason,
                "strict_two_sided_requires_both_sides",
            )

        lane_preference = self.lane_quote_preference_by_regime.get(
            context.regime_key,
            "two_sided_preferred",
        )
        clean_spread_limit = self.clean_two_sided_max_spread_by_regime.get(
            context.regime_key,
            self.clean_two_sided_max_spread_default,
        )
        extreme_low = context.fair_probability <= self.extreme_probability_low_threshold
        extreme_high = context.fair_probability >= self.extreme_probability_high_threshold
        extreme_boundary = extreme_low or extreme_high
        trust_uncertainty_soft_limit = (
            context.model_confidence_flag != "high" or context.uncertainty_tier != "low"
        )
        if lane_preference == "two_sided_preferred":
            two_sided_ready = (
                context.market_spread is None or context.market_spread >= clean_spread_limit
            )
        else:
            two_sided_ready = (
                context.market_spread is not None
                and context.market_spread <= clean_spread_limit
            )
        unusually_clean_two_sided = (
            both_sides_feasible
            and not extreme_boundary
            and not trust_uncertainty_soft_limit
            and two_sided_ready
        )

        selected_side, selection_reason = self._preferred_single_side(
            context=context,
            inventory_outcome=inventory_outcome,
            bid_side_feasible=bid_side_feasible,
            ask_side_feasible=ask_side_feasible,
            bid_edge_ex_rebate=bid_edge_ex_rebate,
            ask_edge_ex_rebate=ask_edge_ex_rebate,
            extreme_low=extreme_low,
            extreme_high=extreme_high,
            trust_uncertainty_soft_limit=trust_uncertainty_soft_limit,
            lane_preference=lane_preference,
        )

        if lane_preference == "two_sided_preferred":
            if unusually_clean_two_sided:
                return ("two_sided", "two_sided_clean_context", True, True, None, None, None)
            if selected_side == "bid":
                return (
                    "bid_only",
                    selection_reason,
                    True,
                    False,
                    None,
                    ask_unavailable_reason or selection_reason,
                    None,
                )
            if selected_side == "ask":
                return (
                    "ask_only",
                    selection_reason,
                    False,
                    True,
                    bid_unavailable_reason or selection_reason,
                    None,
                    None,
                )
        else:
            if unusually_clean_two_sided:
                return (
                    "two_sided",
                    "unusually_clean_context_allows_two_sided",
                    True,
                    True,
                    None,
                    None,
                    None,
                )
            if selected_side == "bid":
                return (
                    "bid_only",
                    selection_reason or "same_day_adverse_selection_risk",
                    True,
                    False,
                    None,
                    ask_unavailable_reason or selection_reason or "same_day_adverse_selection_risk",
                    None,
                )
            if selected_side == "ask":
                return (
                    "ask_only",
                    selection_reason or "same_day_adverse_selection_risk",
                    False,
                    True,
                    bid_unavailable_reason or selection_reason or "same_day_adverse_selection_risk",
                    None,
                    None,
                )

        return (
            "neither",
            selection_reason,
            False,
            False,
            bid_unavailable_reason,
            ask_unavailable_reason,
            bid_unavailable_reason or ask_unavailable_reason or "no_quote_side_selected",
        )

    def _preferred_single_side(
        self,
        *,
        context: MarketSideContext,
        inventory_outcome: float,
        bid_side_feasible: bool,
        ask_side_feasible: bool,
        bid_edge_ex_rebate: float,
        ask_edge_ex_rebate: float,
        extreme_low: bool,
        extreme_high: bool,
        trust_uncertainty_soft_limit: bool,
        lane_preference: str,
    ) -> tuple[str | None, str | None]:
        inventory_skew_threshold = self.max_inventory_per_outcome_usd * self.inventory_skew_fraction
        if inventory_outcome >= inventory_skew_threshold and ask_side_feasible:
            return "ask", "inventory_skew"
        if inventory_outcome <= -inventory_skew_threshold and bid_side_feasible:
            return "bid", "inventory_skew"
        if extreme_high and bid_side_feasible:
            return "bid", "extreme_probability_boundary"
        if extreme_low and ask_side_feasible:
            return "ask", "extreme_probability_boundary"
        if bid_side_feasible and not ask_side_feasible:
            return "bid", "no_safe_room_on_ask_side"
        if ask_side_feasible and not bid_side_feasible:
            return "ask", "no_safe_room_on_bid_side"
        if bid_side_feasible and ask_side_feasible:
            if trust_uncertainty_soft_limit:
                return (
                    "bid" if bid_edge_ex_rebate >= ask_edge_ex_rebate else "ask",
                    "trust_or_uncertainty_not_good_enough",
                )
            if lane_preference == "one_sided_preferred":
                return (
                    "bid" if bid_edge_ex_rebate >= ask_edge_ex_rebate else "ask",
                    "same_day_adverse_selection_risk",
                )
            return (
                "bid" if bid_edge_ex_rebate >= ask_edge_ex_rebate else "ask",
                "spread_too_tight_for_two_sided_quote",
            )
        return None, "no_quote_side_selected"

    @staticmethod
    def _single_side_unavailable_reason(
        *,
        side: str,
        bid_quote: float,
        ask_quote: float,
        price_ok: bool,
        size_ok: bool,
    ) -> str | None:
        if not price_ok:
            return f"no_safe_room_on_{side}_side"
        if not size_ok:
            return f"{side}_side_size_below_minimum"
        return None

    def _quote_size(
        self,
        *,
        quote_buffer: float,
        uncertainty_tier: str,
        model_confidence_flag: str,
        same_side_inventory: float,
        lane_inventory: float,
        total_inventory: float,
    ) -> float:
        edge_factor = min(1.0, max(0.0, quote_buffer) / self.quote_edge_scale)
        uncertainty_factor = 1.0
        if uncertainty_tier == "high":
            uncertainty_factor = self.size_uncertainty_shrink_high
        elif uncertainty_tier == "medium":
            uncertainty_factor = self.size_uncertainty_shrink_medium
        confidence_factor = 1.0
        if model_confidence_flag == "low":
            confidence_factor = self.size_confidence_shrink_low
        elif model_confidence_flag == "medium":
            confidence_factor = self.size_confidence_shrink_medium
        outcome_room_factor = max(
            0.0,
            1.0 - (same_side_inventory / max(self.max_inventory_per_outcome_usd, 0.001)),
        )
        lane_room_factor = max(
            0.0,
            1.0 - (lane_inventory / max(self.max_inventory_per_lane_usd, 0.001)),
        )
        total_room_factor = max(
            0.0,
            1.0 - (total_inventory / max(self.max_total_exposure_usd, 0.001)),
        )
        requested = (
            self.max_quote_size_usd
            * edge_factor
            * uncertainty_factor
            * confidence_factor
            * outcome_room_factor
            * lane_room_factor
            * total_room_factor
        )
        return max(0.0, min(self.max_quote_size_usd, requested))

    def _reconcile_quote_pairs(
        self,
        *,
        desired_pairs: dict[str, QuotePairPlan],
        contexts: dict[str, MarketSideContext],
        iteration: int,
        run_timestamp: datetime,
        removed_pair_reason_override: str | None = None,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        next_live_pairs: dict[str, QuotePairPlan] = {}
        existing_keys = set(self.live_quote_pairs)
        desired_keys = set(desired_pairs)

        for market_side_key in sorted(existing_keys - desired_keys):
            active_pair = self.live_quote_pairs[market_side_key]
            context = contexts.get(market_side_key)
            reason = removed_pair_reason_override or "regime_not_eligible"
            if removed_pair_reason_override is None and context is not None:
                reason = self._pair_block_reason(context) or "quote_pair_removed"
            rows.append(
                self._action_row(
                    iteration=iteration,
                    run_timestamp=run_timestamp,
                    action="cancel",
                    reason=reason,
                    pair=None,
                    active_pair=active_pair,
                    context=context,
                )
            )

        for market_side_key in sorted(desired_keys):
            pair = desired_pairs[market_side_key]
            active_pair = self.live_quote_pairs.get(market_side_key)
            if active_pair is None:
                rows.append(
                    self._action_row(
                        iteration=iteration,
                        run_timestamp=run_timestamp,
                        action="place",
                        reason="new_quote_pair",
                        pair=pair,
                        active_pair=None,
                    )
                )
                next_live_pairs[market_side_key] = pair
                continue

            update_reasons = self._update_reasons(active_pair=active_pair, pair=pair)
            if update_reasons:
                rows.append(
                    self._action_row(
                        iteration=iteration,
                        run_timestamp=run_timestamp,
                        action="update",
                        reason=";".join(update_reasons),
                        pair=pair,
                        active_pair=active_pair,
                    )
                )
            else:
                rows.append(
                    self._action_row(
                        iteration=iteration,
                        run_timestamp=run_timestamp,
                        action="keep",
                        reason="quote_pair_stable",
                        pair=pair,
                        active_pair=active_pair,
                    )
                )
            next_live_pairs[market_side_key] = pair

        self.live_quote_pairs = next_live_pairs
        return rows

    def _update_reasons(
        self,
        *,
        active_pair: QuotePairPlan,
        pair: QuotePairPlan,
    ) -> list[str]:
        reasons: list[str] = []
        fair_threshold = self.fair_move_requote_threshold_by_regime.get(
            pair.regime_key,
            self.fair_move_requote_threshold_default,
        )
        buffer_threshold = self.buffer_move_requote_threshold_by_regime.get(
            pair.regime_key,
            self.buffer_move_requote_threshold_default,
        )
        if abs(pair.fair_probability - active_pair.fair_probability) >= fair_threshold:
            reasons.append("fair_value_moved")
        if abs(pair.final_quote_buffer - active_pair.final_quote_buffer) >= buffer_threshold:
            reasons.append("quote_buffer_changed")
        if pair.best_bid != active_pair.best_bid or pair.best_ask != active_pair.best_ask:
            reasons.append("orderbook_changed")
        if pair.quote_mode != active_pair.quote_mode:
            reasons.append("quote_mode_changed")
        if (
            pair.bid_enabled != active_pair.bid_enabled
            or pair.ask_enabled != active_pair.ask_enabled
        ):
            reasons.append("enabled_side_changed")
        if abs(pair.bid_quote - active_pair.bid_quote) >= self.tick_size or abs(
            pair.ask_quote - active_pair.ask_quote
        ) >= self.tick_size:
            reasons.append("quote_price_changed")
        if abs(pair.bid_size_usd - active_pair.bid_size_usd) >= 1.0 or abs(
            pair.ask_size_usd - active_pair.ask_size_usd
        ) >= 1.0:
            reasons.append("quote_size_changed")
        if pair.observed_max_so_far_c != active_pair.observed_max_so_far_c:
            reasons.append("observation_changed")
        if (
            pair.station_trust_status != active_pair.station_trust_status
            or pair.regime_trust_status != active_pair.regime_trust_status
        ):
            reasons.append("trust_state_changed")
        return reasons

    def _iteration_summary(
        self,
        *,
        iteration: int,
        run_timestamp: datetime,
        contexts: dict[str, MarketSideContext],
        desired_pairs: dict[str, QuotePairPlan],
        blocked_rows: list[dict[str, Any]],
        fills: list[FillEvent],
        reconcile_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        blocked_reason_counts = self._value_counts(blocked_rows, "reason")
        action_counts = self._value_counts(reconcile_rows, "action")
        return {
            "iteration": iteration,
            "run_timestamp": run_timestamp.astimezone(UTC).isoformat(),
            "context_count": len(contexts),
            "desired_pair_count": len(desired_pairs),
            "blocked_pair_count": len(blocked_rows),
            "fill_count": len(fills),
            "live_pair_count": len(self.live_quote_pairs),
            "blocked_reason_counts": blocked_reason_counts,
            "action_counts": action_counts,
            "inventory_total_abs_usd": float(
                sum(abs(value) for value in self.inventory_by_market_side.values())
            ),
        }

    def _context_row(
        self,
        *,
        iteration: int,
        run_timestamp: datetime,
        context: MarketSideContext,
        pair: QuotePairPlan,
        context_block_reason: str | None,
        quote_block_reason: str | None,
    ) -> dict[str, Any]:
        pair_eligible = context_block_reason is None and quote_block_reason is None
        return {
            "iteration": iteration,
            "run_timestamp": run_timestamp.astimezone(UTC).isoformat(),
            "market_side_key": context.market_side_key,
            "regime_key": context.regime_key,
            "market_group_id": context.market_group_id,
            "question": context.question,
            "station_code": context.station_code,
            "city": context.city,
            "target_date": context.target_date,
            "lead_time_bucket": context.lead_time_bucket,
            "outcome_label": context.outcome_label,
            "token_side": context.token_side,
            "token_id": context.token_id,
            "fair_probability": context.fair_probability,
            "best_bid": context.best_bid,
            "best_ask": context.best_ask,
            "market_spread": context.market_spread,
            "base_hybrid_buffer": context.base_hybrid_buffer,
            "maker_safety_margin": context.maker_safety_margin,
            "final_quote_buffer": context.final_quote_buffer,
            "target_bid_quote": pair.target_bid_quote,
            "target_ask_quote": pair.target_ask_quote,
            "bid_quote": pair.bid_quote,
            "ask_quote": pair.ask_quote,
            "bid_size_usd": pair.bid_size_usd,
            "ask_size_usd": pair.ask_size_usd,
            "bid_edge_ex_rebate": pair.bid_edge_ex_rebate,
            "ask_edge_ex_rebate": pair.ask_edge_ex_rebate,
            "bid_rebate_estimate": pair.bid_rebate_estimate,
            "ask_rebate_estimate": pair.ask_rebate_estimate,
            "bid_edge_including_rebate": pair.bid_edge_including_rebate,
            "ask_edge_including_rebate": pair.ask_edge_including_rebate,
            "estimated_maker_rebate_bps": self.estimated_maker_rebate_bps,
            "quoting_style": self.quoting_style,
            "lane_quote_preference": self.lane_quote_preference_by_regime.get(
                context.regime_key,
                "two_sided_preferred",
            ),
            "extreme_probability_low_threshold": self.extreme_probability_low_threshold,
            "extreme_probability_high_threshold": self.extreme_probability_high_threshold,
            "clean_two_sided_max_spread": self.clean_two_sided_max_spread_by_regime.get(
                context.regime_key,
                self.clean_two_sided_max_spread_default,
            ),
            "quote_mode": pair.quote_mode,
            "quote_selection_reason": pair.quote_selection_reason,
            "bid_enabled": pair.bid_enabled,
            "ask_enabled": pair.ask_enabled,
            "bid_drop_reason": pair.bid_drop_reason,
            "ask_drop_reason": pair.ask_drop_reason,
            "quote_room_status": pair.quote_room_status,
            "bid_price_ok": pair.bid_price_ok,
            "ask_price_ok": pair.ask_price_ok,
            "bid_side_feasible": pair.bid_side_feasible,
            "ask_side_feasible": pair.ask_side_feasible,
            "both_sides_feasible": pair.both_sides_feasible,
            "bid_size_ok": pair.bid_size_ok,
            "ask_size_ok": pair.ask_size_ok,
            "bid_clipped": pair.bid_clipped,
            "ask_clipped": pair.ask_clipped,
            "pair_eligible": pair_eligible,
            "context_block_reason": context_block_reason,
            "quote_block_reason": quote_block_reason,
            "probability_mode": context.probability_mode,
            "selected_model_variant": context.selected_model_variant,
            "calibration_quality_flag": context.calibration_quality_flag,
            "model_confidence_flag": context.model_confidence_flag,
            "station_trust_status": context.station_trust_status,
            "regime_trust_status": context.regime_trust_status,
            "trust_failure_reason": context.trust_failure_reason,
            "trust_limitation_class": context.trust_limitation_class,
            "uncertainty_std_c": context.uncertainty_std_c,
            "uncertainty_tier": context.uncertainty_tier,
            "observed_max_so_far_c": context.observed_max_so_far_c,
            "signal_timestamp": context.signal_timestamp,
        }

    def _action_row(
        self,
        *,
        iteration: int,
        run_timestamp: datetime,
        action: str,
        reason: str,
        pair: QuotePairPlan | None,
        active_pair: QuotePairPlan | None,
        context: MarketSideContext | None = None,
    ) -> dict[str, Any]:
        source = pair or active_pair
        fair_probability = None
        base_hybrid_buffer = None
        maker_safety_margin = None
        final_quote_buffer = None
        best_bid = None
        best_ask = None
        bid_quote = None
        ask_quote = None
        bid_size_usd = None
        ask_size_usd = None
        if pair is not None:
            fair_probability = pair.fair_probability
            base_hybrid_buffer = pair.base_hybrid_buffer
            maker_safety_margin = pair.maker_safety_margin
            final_quote_buffer = pair.final_quote_buffer
            best_bid = pair.best_bid
            best_ask = pair.best_ask
            bid_quote = pair.bid_quote
            ask_quote = pair.ask_quote
            bid_size_usd = pair.bid_size_usd
            ask_size_usd = pair.ask_size_usd
        elif context is not None:
            fair_probability = context.fair_probability
            base_hybrid_buffer = context.base_hybrid_buffer
            maker_safety_margin = context.maker_safety_margin
            final_quote_buffer = context.final_quote_buffer
            best_bid = context.best_bid
            best_ask = context.best_ask
        return {
            "iteration": iteration,
            "run_timestamp": run_timestamp.astimezone(UTC).isoformat(),
            "action": action,
            "reason": reason,
            "market_side_key": (
                None
                if pair is None and active_pair is None and context is None
                else (
                    pair.market_side_key
                    if pair is not None
                    else active_pair.market_side_key
                    if active_pair is not None
                    else context.market_side_key
                )
            ),
            "regime_key": None if source is None else source.regime_key,
            "market_group_id": None if source is None else source.market_group_id,
            "question": None if source is None else source.question,
            "station_code": None if source is None else source.station_code,
            "city": None if source is None else source.city,
            "target_date": None if source is None else source.target_date,
            "lead_time_bucket": None if source is None else source.lead_time_bucket,
            "outcome_label": None if source is None else source.outcome_label,
            "token_side": None if source is None else source.token_side,
            "token_id": None if source is None else source.token_id,
            "fair_probability": fair_probability,
            "base_hybrid_buffer": base_hybrid_buffer,
            "maker_safety_margin": maker_safety_margin,
            "final_quote_buffer": final_quote_buffer,
            "best_bid": best_bid,
            "best_ask": best_ask,
            "market_spread": None if pair is None else pair.market_spread,
            "target_bid_quote": None if pair is None else pair.target_bid_quote,
            "target_ask_quote": None if pair is None else pair.target_ask_quote,
            "bid_quote": bid_quote,
            "ask_quote": ask_quote,
            "bid_size_usd": bid_size_usd,
            "ask_size_usd": ask_size_usd,
            "bid_edge_ex_rebate": None if pair is None else pair.bid_edge_ex_rebate,
            "ask_edge_ex_rebate": None if pair is None else pair.ask_edge_ex_rebate,
            "bid_rebate_estimate": None if pair is None else pair.bid_rebate_estimate,
            "ask_rebate_estimate": None if pair is None else pair.ask_rebate_estimate,
            "bid_edge_including_rebate": (
                None if pair is None else pair.bid_edge_including_rebate
            ),
            "ask_edge_including_rebate": (
                None if pair is None else pair.ask_edge_including_rebate
            ),
            "quote_mode": None if pair is None else pair.quote_mode,
            "quote_selection_reason": None if pair is None else pair.quote_selection_reason,
            "bid_enabled": None if pair is None else pair.bid_enabled,
            "ask_enabled": None if pair is None else pair.ask_enabled,
            "bid_drop_reason": None if pair is None else pair.bid_drop_reason,
            "ask_drop_reason": None if pair is None else pair.ask_drop_reason,
            "quote_room_status": None if pair is None else pair.quote_room_status,
            "bid_price_ok": None if pair is None else pair.bid_price_ok,
            "ask_price_ok": None if pair is None else pair.ask_price_ok,
            "bid_side_feasible": None if pair is None else pair.bid_side_feasible,
            "ask_side_feasible": None if pair is None else pair.ask_side_feasible,
            "bid_size_ok": None if pair is None else pair.bid_size_ok,
            "ask_size_ok": None if pair is None else pair.ask_size_ok,
            "estimated_maker_rebate_bps": self.estimated_maker_rebate_bps,
            "inventory_outcome_usd": None if pair is None else pair.inventory_outcome_usd,
            "inventory_lane_usd": None if pair is None else pair.inventory_lane_usd,
            "total_inventory_usd": None if pair is None else pair.total_inventory_usd,
            "probability_mode": None if source is None else source.probability_mode,
            "selected_model_variant": None if source is None else source.selected_model_variant,
            "calibration_quality_flag": (
                None if source is None else source.calibration_quality_flag
            ),
            "model_confidence_flag": None if source is None else source.model_confidence_flag,
            "station_trust_status": None if source is None else source.station_trust_status,
            "regime_trust_status": None if source is None else source.regime_trust_status,
            "trust_failure_reason": None if source is None else source.trust_failure_reason,
            "trust_limitation_class": None if source is None else source.trust_limitation_class,
            "uncertainty_std_c": None if source is None else source.uncertainty_std_c,
            "uncertainty_tier": None if source is None else source.uncertainty_tier,
            "observed_max_so_far_c": None if source is None else source.observed_max_so_far_c,
            "signal_timestamp": None if source is None else source.signal_timestamp,
        }

    def _estimated_rebate_value(self, *, price: float, size_usd: float) -> float:
        if self.estimated_maker_rebate_bps <= 0.0 or price <= 0.0 or size_usd <= 0.0:
            return 0.0
        shares = size_usd / price
        notional = shares * price
        return notional * self.estimated_maker_rebate_bps / 10_000.0 / max(shares, 1.0)

    def _update_inventory(
        self,
        *,
        market_side_key: str,
        regime_key: str,
        delta_usd: float,
    ) -> None:
        self.inventory_by_market_side[market_side_key] = (
            self.inventory_by_market_side.get(market_side_key, 0.0) + delta_usd
        )
        self.inventory_by_lane[regime_key] = (
            self.inventory_by_lane.get(regime_key, 0.0) + delta_usd
        )

    def _plain_language_report(self, report: dict[str, Any]) -> str:
        lane_summary = report.get("lane_summary", {})
        strongest_lane = None
        strongest_count = -1
        for regime_key, lane in lane_summary.items():
            count = int(lane.get("placed_pair_count", 0))
            if count > strongest_count:
                strongest_lane = regime_key
                strongest_count = count
        lines = [
            "# Market-Making Dry Run",
            "",
            f"Allowed regimes: {', '.join(report.get('allowed_regimes', [])) or 'none'}.",
            (
                "Eligible quote contexts: "
                f"{report.get('eligible_context_count', 0)} / {report.get('context_count', 0)}."
            ),
            f"Live quote pairs: {report.get('live_quote_pair_count', 0)}.",
            f"Simulated fills: {report.get('fill_count', 0)}.",
            (
                "Maker EV is reported excluding rebates and with optional estimated rebate upside. "
                "Rebates are reporting-only and are not required for quote eligibility."
            ),
            "",
            (
                f"Stronger maker lane right now: `{strongest_lane}`."
                if strongest_lane
                else "No active maker lane."
            ),
            "",
            "## Lane View",
        ]
        for regime_key, lane in lane_summary.items():
            blockers = lane.get("context_block_reason_counts", {}) or lane.get(
                "quote_block_reason_counts", {}
            )
            lines.append(
                f"- {regime_key}: {lane.get('eligible_context_count', 0)} eligible contexts, "
                f"quote modes {lane.get('quote_mode_counts', {})}, "
                f"{lane.get('placed_pair_count', 0)} placed pairs, "
                f"{lane.get('updated_pair_count', 0)} updates, "
                f"{lane.get('fill_count', 0)} simulated fills, "
                f"blockers {blockers}, "
                f"signed inventory {lane.get('signed_inventory_usd', 0.0):.2f} USD."
            )
        return "\n".join(lines) + "\n"

    @staticmethod
    def _write_csv(frame: pd.DataFrame, path_str: str) -> None:
        path = Path(path_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        if frame.empty:
            path.write_text("", encoding="utf-8")
            return
        frame.to_csv(path, index=False)

    @staticmethod
    def _value_counts(rows: list[dict[str, Any]], column: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in rows:
            value = row.get(column)
            if value in (None, ""):
                continue
            key = str(value)
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    @staticmethod
    def _frame_value_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
        if frame.empty or column not in frame:
            return {}
        counts = (
            frame.loc[frame[column].notna(), column]
            .astype(str)
            .value_counts()
            .sort_values(ascending=False)
        )
        return {str(index): int(value) for index, value in counts.items()}

    @staticmethod
    def _frame_average(frame: pd.DataFrame, column: str) -> float | None:
        if frame.empty or column not in frame:
            return None
        numeric = pd.to_numeric(frame[column], errors="coerce").dropna()
        if numeric.empty:
            return None
        return float(numeric.mean())

    @staticmethod
    def _lead_time_bucket(signal: MarketSignal) -> str:
        lead_time_hours = signal.feature_snapshot.features.get("lead_time_hours", 0.0)
        return BucketProbabilityModel.lead_time_bucket_label(lead_time_hours)

    def _regime_key(self, signal: MarketSignal) -> str:
        return f"{signal.feature_snapshot.station_code}|{self._lead_time_bucket(signal)}"

    @staticmethod
    def _preferred_token_side(outcome: OutcomeSignal) -> str | None:
        if outcome.selected_direction == "buy_yes":
            return "yes"
        if outcome.selected_direction == "buy_no":
            return "no"

        yes_available = outcome.yes_token_id not in (None, "") and (
            outcome.yes_market_bid_probability is not None
            or outcome.yes_market_ask_probability is not None
        )
        no_available = outcome.no_token_id not in (None, "") and (
            outcome.no_market_bid_probability is not None
            or outcome.no_market_ask_probability is not None
        )
        if yes_available and not no_available:
            return "yes"
        if no_available and not yes_available:
            return "no"
        if not yes_available and not no_available:
            return None

        yes_spread = MarketMakingService._quoted_spread(
            outcome.yes_market_bid_probability,
            outcome.yes_market_ask_probability,
        )
        no_spread = MarketMakingService._quoted_spread(
            outcome.no_market_bid_probability,
            outcome.no_market_ask_probability,
        )
        if yes_spread is None and no_spread is None:
            return "yes"
        if yes_spread is None:
            return "no"
        if no_spread is None:
            return "yes"
        return "yes" if yes_spread <= no_spread else "no"

    @staticmethod
    def _float_or_none(value: Any) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _str_or_none(value: Any) -> str | None:
        if value in (None, ""):
            return None
        return str(value)

    @staticmethod
    def _quoted_spread(best_bid: Any, best_ask: Any) -> float | None:
        bid = MarketMakingService._float_or_none(best_bid)
        ask = MarketMakingService._float_or_none(best_ask)
        if bid is None or ask is None:
            return None
        return ask - bid
