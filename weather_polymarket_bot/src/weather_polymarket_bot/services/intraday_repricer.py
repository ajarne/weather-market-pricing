"""Intraday re-pricing loop with position tracking and unwind logic.

WHY THIS MATTERS:
- Weather markets move fast, especially same-day. A morning observation of 28°C
  kills the "<27°C" bucket and reshuffles all remaining probabilities.
- The current batch pipeline prices once and walks away. This service re-evaluates
  open positions on a configurable interval, incorporating new observations and
  updated forecasts as they become available.
- Critically, it can *unwind* positions when the edge disappears or inverts — e.g.,
  you bought "25-27°C" at $0.40, it's now $0.65 with no remaining edge → sell.
- Without this, the bot leaves money on the table by not exiting profitable
  positions and eats losses by not cutting losing positions as new data arrives.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from weather_polymarket_bot.domain.enums import ExecutionMode, SignalAction
from weather_polymarket_bot.domain.models import (
    MarketSignal,
    OutcomeSignal,
    WeatherMarket,
)
from weather_polymarket_bot.utils.clock import utc_now

logger = logging.getLogger(__name__)


@dataclass
class OpenPosition:
    """Tracked open position from a prior pricing cycle."""

    market_group_id: str
    outcome_label: str
    token_id: str
    direction: str  # "buy_yes" or "buy_no"
    entry_price: float
    size_usd: float
    fair_probability_at_entry: float
    entered_at: datetime
    cycles_held: int = 0
    last_evaluated_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RepricingAction:
    """Decision from one re-pricing evaluation."""

    market_group_id: str
    outcome_label: str
    action: str  # "hold", "unwind", "add"
    reason: str
    current_fair_probability: float
    current_market_price: float | None
    edge_remaining: float
    unrealized_pnl: float
    position: OpenPosition | None = None


@dataclass
class RepricingCycleResult:
    """Output of one full re-pricing pass."""

    cycle_timestamp: datetime
    positions_evaluated: int = 0
    positions_held: int = 0
    positions_unwound: int = 0
    positions_added: int = 0
    actions: list[RepricingAction] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class IntradayRepricer:
    """Re-evaluate open positions and new opportunities on a recurring basis.

    This service maintains an in-memory position book and, on each cycle:
    1. Re-prices all open positions with current fair probabilities.
    2. Unwinds positions where edge has evaporated or inverted.
    3. Identifies new opportunities from fresh signals.
    """

    def __init__(
        self,
        *,
        min_edge_to_hold: float = 0.01,
        unwind_edge_threshold: float = -0.02,
        max_cycles_to_hold: int = 48,
        profit_take_multiple: float = 2.5,
        execution_mode: ExecutionMode = ExecutionMode.PAPER,
    ) -> None:
        self.min_edge_to_hold = min_edge_to_hold
        self.unwind_edge_threshold = unwind_edge_threshold
        self.max_cycles_to_hold = max_cycles_to_hold
        self.profit_take_multiple = profit_take_multiple
        self.execution_mode = execution_mode
        self.positions: dict[str, OpenPosition] = {}  # key: "{group_id}|{label}"

    @property
    def open_position_count(self) -> int:
        return len(self.positions)

    @property
    def total_exposure_usd(self) -> float:
        return sum(p.size_usd for p in self.positions.values())

    def register_entry(self, signal: MarketSignal) -> list[OpenPosition]:
        """Register new positions from an executed signal."""
        new_positions: list[OpenPosition] = []
        for outcome in signal.outcomes:
            if outcome.action != SignalAction.BUY or outcome.size_usd <= 0:
                continue
            key = f"{signal.market_group_id}|{outcome.outcome_label}"
            if key in self.positions:
                continue
            entry_price = (
                outcome.selected_market_ask_probability
                or outcome.market_ask_probability
                or 0.0
            )
            if entry_price <= 0:
                logger.warning(
                    "Skipping position %s: invalid entry_price (%.4f)",
                    key,
                    entry_price,
                )
                continue
            position = OpenPosition(
                market_group_id=signal.market_group_id,
                outcome_label=outcome.outcome_label,
                token_id=outcome.selected_token_id or outcome.token_id,
                direction=outcome.selected_direction,
                entry_price=entry_price,
                size_usd=outcome.size_usd,
                fair_probability_at_entry=outcome.fair_probability,
                entered_at=signal.created_at,
            )
            self.positions[key] = position
            new_positions.append(position)
            logger.info(
                "Registered position %s @ %.3f ($%.2f)",
                key,
                position.entry_price,
                position.size_usd,
            )
        return new_positions

    def run_cycle(
        self,
        current_signals: dict[str, MarketSignal],
    ) -> RepricingCycleResult:
        """Run one re-pricing cycle across all open positions.

        Args:
            current_signals: Mapping of market_group_id → fresh MarketSignal
                            with updated fair probabilities and market prices.
        """
        now = utc_now()
        actions: list[RepricingAction] = []
        unwound = 0
        held = 0

        for key, position in list(self.positions.items()):
            position.cycles_held += 1
            position.last_evaluated_at = now

            signal = current_signals.get(position.market_group_id)
            if signal is None:
                actions.append(
                    RepricingAction(
                        market_group_id=position.market_group_id,
                        outcome_label=position.outcome_label,
                        action="hold",
                        reason="no_fresh_signal",
                        current_fair_probability=position.fair_probability_at_entry,
                        current_market_price=None,
                        edge_remaining=0.0,
                        unrealized_pnl=0.0,
                        position=position,
                    )
                )
                held += 1
                continue

            outcome_signal = self._find_outcome(signal, position.outcome_label)
            action = self._evaluate_position(position, outcome_signal)
            actions.append(action)

            if action.action == "unwind":
                del self.positions[key]
                unwound += 1
                logger.info(
                    "Unwinding %s: %s (edge=%.4f, unrealized=%.2f)",
                    key,
                    action.reason,
                    action.edge_remaining,
                    action.unrealized_pnl,
                )
            else:
                held += 1

        # Check for new opportunities from signals not already held.
        added = 0
        for market_id, signal in current_signals.items():
            for outcome in signal.outcomes:
                if outcome.action != SignalAction.BUY or outcome.size_usd <= 0:
                    continue
                key = f"{market_id}|{outcome.outcome_label}"
                if key in self.positions:
                    continue
                actions.append(
                    RepricingAction(
                        market_group_id=market_id,
                        outcome_label=outcome.outcome_label,
                        action="add",
                        reason="new_opportunity",
                        current_fair_probability=outcome.fair_probability,
                        current_market_price=outcome.market_ask_probability,
                        edge_remaining=outcome.edge_buy,
                        unrealized_pnl=0.0,
                    )
                )
                added += 1

        return RepricingCycleResult(
            cycle_timestamp=now,
            positions_evaluated=len(actions),
            positions_held=held,
            positions_unwound=unwound,
            positions_added=added,
            actions=actions,
            metadata={
                "total_exposure_usd": self.total_exposure_usd,
                "execution_mode": self.execution_mode.value,
            },
        )

    def _evaluate_position(
        self,
        position: OpenPosition,
        outcome: OutcomeSignal | None,
    ) -> RepricingAction:
        if outcome is None:
            return RepricingAction(
                market_group_id=position.market_group_id,
                outcome_label=position.outcome_label,
                action="hold",
                reason="outcome_not_in_signal",
                current_fair_probability=position.fair_probability_at_entry,
                current_market_price=None,
                edge_remaining=0.0,
                unrealized_pnl=0.0,
                position=position,
            )

        current_fair = outcome.fair_probability
        current_bid = (
            outcome.selected_market_bid_probability
            or outcome.market_bid_probability
        )
        current_ask = (
            outcome.selected_market_ask_probability
            or outcome.market_ask_probability
        )
        market_price = current_bid or current_ask or position.entry_price
        edge_remaining = current_fair - position.entry_price
        unrealized_pnl = (market_price - position.entry_price) * (
            position.size_usd / position.entry_price
        ) if position.entry_price > 0 else 0.0

        # Rule 1: Edge inverted beyond threshold → unwind.
        if edge_remaining < self.unwind_edge_threshold:
            return RepricingAction(
                market_group_id=position.market_group_id,
                outcome_label=position.outcome_label,
                action="unwind",
                reason="edge_inverted",
                current_fair_probability=current_fair,
                current_market_price=market_price,
                edge_remaining=edge_remaining,
                unrealized_pnl=unrealized_pnl,
                position=position,
            )

        # Rule 2: Held too long → unwind.
        if position.cycles_held >= self.max_cycles_to_hold:
            return RepricingAction(
                market_group_id=position.market_group_id,
                outcome_label=position.outcome_label,
                action="unwind",
                reason="max_holding_period_exceeded",
                current_fair_probability=current_fair,
                current_market_price=market_price,
                edge_remaining=edge_remaining,
                unrealized_pnl=unrealized_pnl,
                position=position,
            )

        # Rule 3: Profit take — market moved enough in our favor.
        if (
            current_bid is not None
            and position.entry_price > 0
            and current_bid >= position.entry_price * self.profit_take_multiple
        ):
            return RepricingAction(
                market_group_id=position.market_group_id,
                outcome_label=position.outcome_label,
                action="unwind",
                reason="profit_take",
                current_fair_probability=current_fair,
                current_market_price=market_price,
                edge_remaining=edge_remaining,
                unrealized_pnl=unrealized_pnl,
                position=position,
            )

        # Rule 4: Edge too thin — not worth holding.
        if edge_remaining < self.min_edge_to_hold and unrealized_pnl <= 0:
            return RepricingAction(
                market_group_id=position.market_group_id,
                outcome_label=position.outcome_label,
                action="unwind",
                reason="edge_evaporated",
                current_fair_probability=current_fair,
                current_market_price=market_price,
                edge_remaining=edge_remaining,
                unrealized_pnl=unrealized_pnl,
                position=position,
            )

        return RepricingAction(
            market_group_id=position.market_group_id,
            outcome_label=position.outcome_label,
            action="hold",
            reason="edge_sufficient",
            current_fair_probability=current_fair,
            current_market_price=market_price,
            edge_remaining=edge_remaining,
            unrealized_pnl=unrealized_pnl,
            position=position,
        )

    @staticmethod
    def _find_outcome(
        signal: MarketSignal,
        outcome_label: str,
    ) -> OutcomeSignal | None:
        for outcome in signal.outcomes:
            if outcome.outcome_label == outcome_label:
                return outcome
        return None
