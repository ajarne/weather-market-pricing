"""Pricing service that converts calibrated station forecasts into market signals."""

from __future__ import annotations

from math import isfinite
from weather_polymarket_bot.domain.enums import ExecutionMode, SignalAction
from weather_polymarket_bot.domain.models import (
    ContinuousDistribution,
    FeatureSnapshot,
    MarketSignal,
    OrderBookSnapshot,
    OutcomeSignal,
    WeatherMarket,
)
from weather_polymarket_bot.integrations.polymarket.clob_client import ClobClient
from weather_polymarket_bot.models.calibration.bucket_probability_model import (
    BucketProbabilityModel,
)
from weather_polymarket_bot.models.calibration.guarded_hybrid_selector import (
    GuardedHybridSelector,
)
from weather_polymarket_bot.models.risk.edge_policy import evaluate_edge_filter
from weather_polymarket_bot.models.risk.filters import trade_rejection_reasons
from weather_polymarket_bot.models.risk.limits import RiskLimits
from weather_polymarket_bot.models.sizing.kelly import FractionalKellySizer, shrink_probability
from weather_polymarket_bot.utils.clock import utc_now


class PricingService:
    """Price grouped weather markets against executable order books."""

    def __init__(self, *, clob_client: ClobClient | None = None) -> None:
        self.clob_client = clob_client

    def price_market(
        self,
        *,
        market: WeatherMarket,
        feature_snapshot: FeatureSnapshot,
        probability_model: BucketProbabilityModel | GuardedHybridSelector | None,
        risk_limits: RiskLimits,
        consensus_shrink: float,
        fee_bps: float,
        slippage_bps: float,
        execution_mode: ExecutionMode,
    ) -> MarketSignal:
        if self.clob_client is None:
            raise RuntimeError("PricingService.price_market requires a configured CLOB client")
        snapshot = self.clob_client.build_market_snapshot(market)
        return self.price_with_snapshot(
            market=market,
            feature_snapshot=feature_snapshot,
            orderbook_snapshot=snapshot,
            probability_model=probability_model,
            risk_limits=risk_limits,
            consensus_shrink=consensus_shrink,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            execution_mode=execution_mode,
        )

    def price_with_snapshot(
        self,
        *,
        market: WeatherMarket,
        feature_snapshot: FeatureSnapshot,
        orderbook_snapshot: OrderBookSnapshot,
        probability_model: BucketProbabilityModel | GuardedHybridSelector | None,
        risk_limits: RiskLimits,
        consensus_shrink: float,
        fee_bps: float,
        slippage_bps: float,
        execution_mode: ExecutionMode,
    ) -> MarketSignal:
        if market.parsed_rules is None:
            raise ValueError("Market must have parsed rules before pricing")
        probability_mode = self.probability_mode_name(probability_model)
        regime_metadata = self._regime_metadata(probability_model, feature_snapshot)
        distribution = self._predict_distribution(probability_model, feature_snapshot)
        fair_probabilities = (
            probability_model.bucket_probabilities(
                distribution,
                market.parsed_rules.buckets,
                rounding=market.parsed_rules.rounding,
            )
            if probability_model is not None and probability_model.is_fitted
            else self._fallback_probabilities(market, distribution)
        )
        observed_max_so_far_c = self._observed_max_so_far_c(feature_snapshot)
        fair_probabilities, eliminated_labels = self._apply_observation_constraints(
            market=market,
            fair_probabilities=fair_probabilities,
            observed_max_so_far_c=observed_max_so_far_c,
        )
        minutes_to_resolution = self._minutes_to_resolution(market)
        market_probabilities: dict[str, float | None] = {}
        signals: list[OutcomeSignal] = []
        market_data_details: dict[str, dict[str, object]] = {}
        for contract in market.contracts:
            label = contract.bucket_label or contract.title
            yes_book = self._side_book(orderbook_snapshot, label, side="yes")
            no_book = self._side_book(orderbook_snapshot, label, side="no")
            yes_diagnostic = self._side_diagnostic(orderbook_snapshot, label, side="yes")
            no_diagnostic = self._side_diagnostic(orderbook_snapshot, label, side="no")
            market_probability = self._yes_market_probability(yes_book)
            market_probabilities[label] = market_probability
            fair_probability = fair_probabilities.get(label, 0.0)
            fair_no_probability = max(0.0, min(1.0, 1.0 - fair_probability))
            yes_evaluation = self._evaluate_side(
                side="yes",
                contract=contract,
                book=yes_book,
                diagnostic=yes_diagnostic,
                fair_probability=fair_probability,
                risk_limits=risk_limits,
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                consensus_shrink=consensus_shrink,
                distribution=distribution,
                minutes_to_resolution=minutes_to_resolution,
                calibration_quality_flag=str(
                    regime_metadata.get("calibration_quality_flag", "unknown")
                ),
                model_confidence_flag=str(regime_metadata.get("model_confidence_flag", "low")),
                below_minimum_history_threshold=bool(
                    regime_metadata.get("below_minimum_history_threshold", True)
                ),
                uncertainty_fallback_level=str(
                    regime_metadata.get("uncertainty_fallback_level", "fallback_distribution")
                ),
                forced_reasons=["eliminated_by_observation"] if label in eliminated_labels else [],
            )
            no_evaluation = self._evaluate_side(
                side="no",
                contract=contract,
                book=no_book,
                diagnostic=no_diagnostic,
                fair_probability=fair_no_probability,
                risk_limits=risk_limits,
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                consensus_shrink=consensus_shrink,
                distribution=distribution,
                minutes_to_resolution=minutes_to_resolution,
                calibration_quality_flag=str(
                    regime_metadata.get("calibration_quality_flag", "unknown")
                ),
                model_confidence_flag=str(regime_metadata.get("model_confidence_flag", "low")),
                below_minimum_history_threshold=bool(
                    regime_metadata.get("below_minimum_history_threshold", True)
                ),
                uncertainty_fallback_level=str(
                    regime_metadata.get("uncertainty_fallback_level", "fallback_distribution")
                ),
                forced_reasons=[],
            )
            attractive_side = self._best_side(
                [yes_evaluation, no_evaluation],
                predicate=lambda item: bool(item["edge_attractive"]),
            )
            executable_side = self._best_side(
                [yes_evaluation, no_evaluation],
                predicate=lambda item: bool(item["executable"]) and float(item["size_usd"]) > 0.0,
            )
            reference_side = (
                executable_side
                or attractive_side
                or self._best_side(
                    [yes_evaluation, no_evaluation],
                    predicate=lambda item: item["edge_buy"] is not None,
                    allow_negative_edge=True,
                )
            )
            action = SignalAction.BUY if executable_side is not None else SignalAction.SKIP
            size_usd = 0.0 if executable_side is None else float(executable_side["size_usd"])
            kelly_fraction = (
                0.0 if executable_side is None else float(executable_side["kelly_fraction"])
            )
            reasons = self._selected_reasons(
                executable_side=executable_side,
                attractive_side=attractive_side,
                reference_side=reference_side,
                yes_evaluation=yes_evaluation,
                no_evaluation=no_evaluation,
            )
            selected_direction = (
                "none" if reference_side is None else f"buy_{reference_side['side']}"
            )
            market_data_details[label] = {
                "yes": self._compact_side_detail(yes_evaluation),
                "no": self._compact_side_detail(no_evaluation),
                "selected_direction": selected_direction,
                "selected_side_executable": executable_side is not None,
                "selected_edge_policy": None
                if reference_side is None
                else reference_side["edge_policy_name"],
                "attractive_direction": (
                    "none" if attractive_side is None else f"buy_{attractive_side['side']}"
                ),
                "attractive_side_executable": bool(
                    attractive_side is not None and attractive_side["executable"]
                ),
            }
            signals.append(
                OutcomeSignal(
                    outcome_label=label,
                    market_id=contract.market_id,
                    token_id=(
                        "" if reference_side is None else str(reference_side["token_id"] or "")
                    ),
                    fair_probability=fair_probability,
                    market_bid_probability=(
                        None
                        if reference_side is None
                        else self._optional_float(reference_side["bid_probability"])
                    ),
                    market_ask_probability=(
                        None
                        if reference_side is None
                        else self._optional_float(reference_side["ask_probability"])
                    ),
                    edge_buy=(
                        0.0
                        if reference_side is None or reference_side["edge_buy"] is None
                        else float(reference_side["edge_buy"])
                    ),
                    edge_sell=(
                        0.0
                        if reference_side is None or reference_side["edge_sell"] is None
                        else float(reference_side["edge_sell"])
                    ),
                    yes_token_id=self._optional_str(yes_evaluation["token_id"]),
                    no_token_id=self._optional_str(no_evaluation["token_id"]),
                    yes_market_bid_probability=self._optional_float(
                        yes_evaluation["bid_probability"]
                    ),
                    yes_market_ask_probability=self._optional_float(
                        yes_evaluation["ask_probability"]
                    ),
                    no_market_bid_probability=self._optional_float(
                        no_evaluation["bid_probability"]
                    ),
                    no_market_ask_probability=self._optional_float(
                        no_evaluation["ask_probability"]
                    ),
                    fair_no_probability=fair_no_probability,
                    buy_yes_edge=self._optional_float(yes_evaluation["edge_buy"]),
                    buy_no_edge=self._optional_float(no_evaluation["edge_buy"]),
                    buy_yes_relative_edge=self._optional_float(yes_evaluation["relative_edge"]),
                    buy_no_relative_edge=self._optional_float(no_evaluation["relative_edge"]),
                    buy_yes_net_ev=self._optional_float(yes_evaluation["net_ev"]),
                    buy_no_net_ev=self._optional_float(no_evaluation["net_ev"]),
                    buy_yes_net_relative_edge=self._optional_float(
                        yes_evaluation["net_relative_edge"]
                    ),
                    buy_no_net_relative_edge=self._optional_float(
                        no_evaluation["net_relative_edge"]
                    ),
                    buy_yes_uncertainty_hurdle=self._optional_float(
                        yes_evaluation["uncertainty_adjusted_hurdle"]
                    ),
                    buy_no_uncertainty_hurdle=self._optional_float(
                        no_evaluation["uncertainty_adjusted_hurdle"]
                    ),
                    buy_yes_relative_hurdle=self._optional_float(
                        yes_evaluation["relative_edge_hurdle"]
                    ),
                    buy_no_relative_hurdle=self._optional_float(
                        no_evaluation["relative_edge_hurdle"]
                    ),
                    buy_yes_reasons=list(yes_evaluation["reasons"]),
                    buy_no_reasons=list(no_evaluation["reasons"]),
                    buy_yes_edge_attractive=bool(yes_evaluation["edge_attractive"]),
                    buy_no_edge_attractive=bool(no_evaluation["edge_attractive"]),
                    buy_yes_executable=bool(yes_evaluation["executable"]),
                    buy_no_executable=bool(no_evaluation["executable"]),
                    buy_yes_edge_policy_passed=bool(yes_evaluation["edge_policy_passed"]),
                    buy_no_edge_policy_passed=bool(no_evaluation["edge_policy_passed"]),
                    edge_policy_name=self._optional_str(yes_evaluation.get("edge_policy_name")),
                    uncertainty_std_c=self._optional_float(yes_evaluation["uncertainty_std_c"]),
                    uncertainty_tier=self._optional_str(yes_evaluation["uncertainty_tier"]),
                    uncertainty_fallback_level=str(
                        regime_metadata.get("uncertainty_fallback_level", "fallback_distribution")
                    ),
                    selected_direction=selected_direction,
                    selected_token_id=(
                        None
                        if reference_side is None
                        else self._optional_str(reference_side["token_id"])
                    ),
                    selected_fair_probability=(
                        None
                        if reference_side is None
                        else self._optional_float(reference_side["fair_probability"])
                    ),
                    selected_market_bid_probability=(
                        None
                        if reference_side is None
                        else self._optional_float(reference_side["bid_probability"])
                    ),
                    selected_market_ask_probability=(
                        None
                        if reference_side is None
                        else self._optional_float(reference_side["ask_probability"])
                    ),
                    selected_edge=(
                        None
                        if reference_side is None
                        else self._optional_float(reference_side["edge_buy"])
                    ),
                    selected_relative_edge=(
                        None
                        if reference_side is None
                        else self._optional_float(reference_side["relative_edge"])
                    ),
                    selected_net_ev=(
                        None
                        if reference_side is None
                        else self._optional_float(reference_side["net_ev"])
                    ),
                    selected_net_relative_edge=(
                        None
                        if reference_side is None
                        else self._optional_float(reference_side["net_relative_edge"])
                    ),
                    selected_uncertainty_hurdle=(
                        None
                        if reference_side is None
                        else self._optional_float(reference_side["uncertainty_adjusted_hurdle"])
                    ),
                    selected_relative_hurdle=(
                        None
                        if reference_side is None
                        else self._optional_float(reference_side["relative_edge_hurdle"])
                    ),
                    selected_effective_ask_probability=(
                        None
                        if reference_side is None
                        else self._optional_float(reference_side["effective_ask"])
                    ),
                    selected_side_executable=executable_side is not None,
                    attractive_direction=(
                        "none" if attractive_side is None else f"buy_{attractive_side['side']}"
                    ),
                    attractive_side_executable=bool(
                        attractive_side is not None and attractive_side["executable"]
                    ),
                    action=action,
                    kelly_fraction=kelly_fraction,
                    size_usd=size_usd,
                    reasons=reasons,
                )
            )
        return MarketSignal(
            market_group_id=market.market_group_id,
            question=market.question,
            created_at=utc_now(),
            mode=execution_mode,
            distribution=distribution,
            fair_probabilities=fair_probabilities,
            market_probabilities=market_probabilities,
            feature_snapshot=feature_snapshot,
            outcomes=signals,
            metadata={
                "orderbook_timestamp": orderbook_snapshot.timestamp.isoformat(),
                "observed_max_so_far_c": observed_max_so_far_c,
                "eliminated_outcomes": sorted(eliminated_labels),
                "probability_mode": probability_mode,
                "edge_policy_name": risk_limits.edge_policy,
                "market_data_summary": self._market_data_summary(orderbook_snapshot),
                "market_data_details": market_data_details,
                **regime_metadata,
            },
        )

    def _predict_distribution(
        self,
        probability_model: BucketProbabilityModel | GuardedHybridSelector | None,
        feature_snapshot: FeatureSnapshot,
    ) -> ContinuousDistribution:
        if probability_model is not None and probability_model.is_fitted:
            context = {
                **feature_snapshot.features,
                "station_code": feature_snapshot.station_code,
                "month": float(feature_snapshot.target_date.month),
                "lead_time_hours": feature_snapshot.features.get("lead_time_hours", 0.0),
            }
            context["lead_time_bucket"] = probability_model.lead_time_bucket_label(
                context["lead_time_hours"]
            )
            return probability_model.predict_distribution(context)
        return ContinuousDistribution(
            mean=feature_snapshot.features.get("forecast_max_temp_c", 0.0),
            std=2.0,
        )

    def _regime_metadata(
        self,
        probability_model: BucketProbabilityModel | GuardedHybridSelector | None,
        feature_snapshot: FeatureSnapshot,
    ) -> dict[str, object]:
        if probability_model is None or not probability_model.is_fitted:
            return {
                "coverage_count": 0,
                "calibration_quality_flag": "fallback_distribution",
                "model_confidence_flag": "low",
                "below_minimum_history_threshold": True,
                "uncertainty_fallback_level": "fallback_distribution",
                "station_history_count": 0,
                "station_lead_history_count": 0,
                "station_month_lead_history_count": 0,
                "station_trust_status": "unknown",
                "station_trust_failure_reason": "fallback_distribution",
                "regime_trust_status": "unknown",
                "regime_trust_failure_reason": "fallback_distribution",
                "trust_limitation_class": "fallback_distribution",
                "station_row_count": 0,
                "station_unique_dates": 0,
                "regime_row_count": 0,
                "regime_unique_dates": 0,
                "station_rows_needed_for_trust": 0,
                "station_unique_dates_needed_for_trust": 0,
                "regime_rows_needed_for_trust": 0,
                "regime_unique_dates_needed_for_trust": 0,
                "trust_failure_reason": "fallback_distribution",
                "selected_model_variant": "fallback_distribution",
                "selection_reason": "fallback_distribution",
                "hybrid_eligible": False,
                "fallback_to_baseline": True,
            }
        context = {
            **feature_snapshot.features,
            "station_code": feature_snapshot.station_code,
            "target_date": feature_snapshot.target_date.isoformat(),
            "month": float(feature_snapshot.target_date.month),
            "lead_time_hours": feature_snapshot.features.get("lead_time_hours", 0.0),
            "city": feature_snapshot.metadata.get("city"),
        }
        context["lead_time_bucket"] = probability_model.lead_time_bucket_label(
            context["lead_time_hours"]
        )
        inspection = probability_model.inspect_regime(context)
        return {
            "coverage_count": int(inspection.get("coverage_count", 0)),
            "calibration_quality_flag": str(inspection.get("calibration_quality_flag", "unknown")),
            "model_confidence_flag": str(inspection.get("model_confidence_flag", "low")),
            "below_minimum_history_threshold": bool(
                inspection.get("below_minimum_history_threshold", True)
            ),
            "uncertainty_fallback_level": str(
                inspection.get("selected_level", "fallback_distribution")
            ),
            "station_history_count": int(inspection.get("station_history_count", 0)),
            "station_lead_history_count": int(inspection.get("station_lead_history_count", 0)),
            "station_month_lead_history_count": int(
                inspection.get("station_month_lead_history_count", 0)
            ),
            "station_trust_status": str(inspection.get("station_trust_status", "unknown")),
            "station_trust_failure_reason": inspection.get("station_trust_failure_reason"),
            "regime_trust_status": str(inspection.get("regime_trust_status", "unknown")),
            "regime_trust_failure_reason": inspection.get("regime_trust_failure_reason"),
            "trust_limitation_class": str(inspection.get("trust_limitation_class", "unknown")),
            "station_row_count": int(inspection.get("oos_station_rows") or 0),
            "station_unique_dates": int(inspection.get("oos_station_unique_dates") or 0),
            "regime_row_count": int(inspection.get("oos_regime_rows") or 0),
            "regime_unique_dates": int(inspection.get("oos_regime_unique_dates") or 0),
            "station_rows_needed_for_trust": int(
                inspection.get("station_rows_needed_for_trust") or 0
            ),
            "station_unique_dates_needed_for_trust": int(
                inspection.get("station_unique_dates_needed_for_trust") or 0
            ),
            "regime_rows_needed_for_trust": int(
                inspection.get("regime_rows_needed_for_trust") or 0
            ),
            "regime_unique_dates_needed_for_trust": int(
                inspection.get("regime_unique_dates_needed_for_trust") or 0
            ),
            "trust_failure_reason": (
                inspection.get("regime_trust_failure_reason")
                or inspection.get("station_trust_failure_reason")
            ),
            "selected_model_variant": str(
                inspection.get(
                    "selected_model_variant",
                    getattr(probability_model, "model_variant", "unknown"),
                )
            ),
            "selection_reason": str(inspection.get("selection_reason", "single_model_default")),
            "hybrid_eligible": bool(inspection.get("hybrid_eligible", False)),
            "fallback_to_baseline": bool(inspection.get("fallback_to_baseline", False)),
        }

    def _fallback_probabilities(
        self,
        market: WeatherMarket,
        distribution: ContinuousDistribution,
    ) -> dict[str, float]:
        if market.parsed_rules is None:
            return {}
        temp_model = BucketProbabilityModel()
        temp_model.feature_columns = []
        return temp_model.bucket_probabilities(
            distribution,
            market.parsed_rules.buckets,
            rounding=market.parsed_rules.rounding,
        )

    @staticmethod
    def probability_mode_name(
        probability_model: BucketProbabilityModel | GuardedHybridSelector | None,
    ) -> str:
        if probability_model is None or not probability_model.is_fitted:
            return "fallback_distribution"
        return probability_model.mode_name

    @staticmethod
    def _observed_max_so_far_c(feature_snapshot: FeatureSnapshot) -> float | None:
        observed_feature = feature_snapshot.features.get("observed_max_so_far_c")
        if observed_feature is not None:
            observed_value = float(observed_feature)
            if isfinite(observed_value):
                return observed_value
        if feature_snapshot.observed_max_temperature_c is None:
            return None
        observed_value = float(feature_snapshot.observed_max_temperature_c)
        return observed_value if isfinite(observed_value) else None

    def _apply_observation_constraints(
        self,
        *,
        market: WeatherMarket,
        fair_probabilities: dict[str, float],
        observed_max_so_far_c: float | None,
    ) -> tuple[dict[str, float], set[str]]:
        if market.parsed_rules is None or observed_max_so_far_c is None:
            return fair_probabilities, set()

        constrained = dict(fair_probabilities)
        eliminated_labels: set[str] = set()
        for bucket in market.parsed_rules.buckets:
            observed_value = self._temperature_from_celsius(
                observed_max_so_far_c,
                bucket.unit.value,
            )
            if bucket.can_still_resolve(observed_value, market.parsed_rules.rounding):
                continue
            constrained[bucket.display_label] = 0.0
            eliminated_labels.add(bucket.display_label)

        remaining_total = sum(
            probability
            for label, probability in constrained.items()
            if label not in eliminated_labels
        )
        if remaining_total <= 0:
            return fair_probabilities, set()

        renormalized = {}
        for label, probability in constrained.items():
            if label in eliminated_labels:
                renormalized[label] = 0.0
            else:
                renormalized[label] = probability / remaining_total
        return renormalized, eliminated_labels

    @staticmethod
    def _temperature_from_celsius(value_c: float, target_unit: str) -> float:
        if target_unit.upper() == "F":
            return (value_c * 9.0 / 5.0) + 32.0
        return value_c

    @staticmethod
    def _minutes_to_resolution(market: WeatherMarket) -> float:
        deadline = next(
            (
                contract.resolution_time or contract.end_time
                for contract in market.contracts
                if contract.resolution_time or contract.end_time
            ),
            None,
        )
        if deadline is None:
            return 999_999.0
        return max((deadline - utc_now()).total_seconds() / 60.0, 0.0)

    @staticmethod
    def _market_data_rejection_reasons(
        *,
        contract,
        diagnostic: dict[str, object],
        book,
        ask_probability: float | None,
    ) -> list[str]:
        if contract.closed or not contract.accepting_orders:
            return ["contract_inactive"]
        fetch_status = str(diagnostic.get("fetch_status", "unknown"))
        if fetch_status == "missing_token_id":
            return ["unsupported_outcome_mapping"]
        if fetch_status == "orderbook_disabled":
            return ["orderbook_disabled"]
        if fetch_status == "no_book":
            return ["no_orderbook"]
        if fetch_status in {"http_error", "request_error"}:
            return ["orderbook_fetch_error"]
        if book is None:
            return ["missing_orderbook"]
        book_state = str(diagnostic.get("book_state", "unknown"))
        if ask_probability is None:
            if book_state == "missing_best_ask":
                return ["missing_best_ask"]
            if book_state == "empty_book":
                return ["empty_orderbook"]
            return ["missing_orderbook"]
        return []

    @staticmethod
    def _market_data_summary(orderbook_snapshot: OrderBookSnapshot) -> dict[str, object]:
        summary = PricingService._single_side_market_data_summary(
            orderbook_snapshot.yes_diagnostics or orderbook_snapshot.diagnostics
        )
        summary["yes_side"] = PricingService._single_side_market_data_summary(
            orderbook_snapshot.yes_diagnostics or orderbook_snapshot.diagnostics
        )
        summary["no_side"] = PricingService._single_side_market_data_summary(
            orderbook_snapshot.no_diagnostics
        )
        return summary

    @staticmethod
    def _single_side_market_data_summary(
        diagnostics_map: dict[str, dict[str, object]],
    ) -> dict[str, object]:
        diagnostics = diagnostics_map.values()
        summary = {
            "contract_count": len(diagnostics_map),
            "book_count": sum(1 for item in diagnostics if str(item.get("fetch_status")) == "ok"),
            "fetch_status_counts": {},
            "book_state_counts": {},
            "average_bid_depth": None,
            "average_ask_depth": None,
            "average_spread": None,
        }
        if not diagnostics:
            return summary
        fetch_status_counts: dict[str, int] = {}
        book_state_counts: dict[str, int] = {}
        bid_depths: list[float] = []
        ask_depths: list[float] = []
        spreads: list[float] = []
        for item in diagnostics:
            fetch_status = str(item.get("fetch_status", "unknown"))
            fetch_status_counts[fetch_status] = fetch_status_counts.get(fetch_status, 0) + 1
            book_state = item.get("book_state")
            if book_state is not None:
                book_state_key = str(book_state)
                book_state_counts[book_state_key] = book_state_counts.get(book_state_key, 0) + 1
            bid_depth = item.get("bid_depth")
            ask_depth = item.get("ask_depth")
            best_bid = item.get("best_bid")
            best_ask = item.get("best_ask")
            if isinstance(bid_depth, (int, float)):
                bid_depths.append(float(bid_depth))
            if isinstance(ask_depth, (int, float)):
                ask_depths.append(float(ask_depth))
            if isinstance(best_bid, (int, float)) and isinstance(best_ask, (int, float)):
                spreads.append(float(best_ask) - float(best_bid))
        summary["fetch_status_counts"] = dict(sorted(fetch_status_counts.items()))
        summary["book_state_counts"] = dict(sorted(book_state_counts.items()))
        if bid_depths:
            summary["average_bid_depth"] = sum(bid_depths) / len(bid_depths)
        if ask_depths:
            summary["average_ask_depth"] = sum(ask_depths) / len(ask_depths)
        if spreads:
            summary["average_spread"] = sum(spreads) / len(spreads)
        return summary

    def _evaluate_side(
        self,
        *,
        side: str,
        contract,
        book,
        diagnostic: dict[str, object],
        fair_probability: float,
        risk_limits: RiskLimits,
        fee_bps: float,
        slippage_bps: float,
        consensus_shrink: float,
        distribution: ContinuousDistribution,
        minutes_to_resolution: float,
        calibration_quality_flag: str,
        model_confidence_flag: str,
        below_minimum_history_threshold: bool,
        uncertainty_fallback_level: str,
        forced_reasons: list[str],
    ) -> dict[str, object]:
        token_id = diagnostic.get("token_id")
        ask_probability = None if book is None else book.best_ask
        bid_probability = None if book is None else book.best_bid
        consensus_probability = (
            ask_probability
            if ask_probability is not None
            else bid_probability
            if bid_probability is not None
            else 0.5
        )
        shrunk_probability = shrink_probability(
            fair_probability,
            consensus_probability,
            consensus_shrink,
        )
        edge_buy = (
            None if ask_probability is None else float(shrunk_probability) - float(ask_probability)
        )
        edge_sell = (
            None if bid_probability is None else float(bid_probability) - float(shrunk_probability)
        )
        reasons = list(forced_reasons)
        edge_filter = evaluate_edge_filter(
            fair_probability=shrunk_probability,
            ask_probability=ask_probability,
            model_std_c=distribution.std,
            risk_limits=risk_limits,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            below_minimum_history_threshold=below_minimum_history_threshold,
            calibration_quality_flag=calibration_quality_flag,
            model_confidence_flag=model_confidence_flag,
            uncertainty_fallback_level=uncertainty_fallback_level,
        )
        if not reasons:
            reasons.extend(
                self._market_data_rejection_reasons(
                    contract=contract,
                    diagnostic=diagnostic,
                    book=book,
                    ask_probability=ask_probability,
                )
            )
        if (
            not reasons
            and book is not None
            and ask_probability is not None
            and edge_buy is not None
        ):
            reasons.extend(
                trade_rejection_reasons(
                    book=book,
                    edge_filter=edge_filter,
                    model_std_c=distribution.std,
                    minutes_to_resolution=minutes_to_resolution,
                    risk_limits=risk_limits,
                )
            )
        elif not reasons:
            reasons.append("missing_orderbook")
        kelly_fraction = 0.0
        size_usd = 0.0
        executable = False
        if not reasons and ask_probability is not None and token_id is not None:
            requested_size = FractionalKellySizer(
                fraction=risk_limits.kelly_fraction,
                max_fraction=risk_limits.max_kelly_fraction,
            ).suggested_size_usd(
                bankroll_usd=risk_limits.bankroll_usd,
                fair_probability=shrunk_probability,
                ask_probability=ask_probability,
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
            )
            size_usd = risk_limits.capped_position_size(requested_size)
            kelly_fraction = (
                0.0 if risk_limits.bankroll_usd <= 0 else size_usd / risk_limits.bankroll_usd
            )
            executable = size_usd > 0
        return {
            "side": side,
            "token_id": token_id,
            "book": book,
            "diagnostic": diagnostic,
            "fair_probability": fair_probability,
            "shrunk_probability": shrunk_probability,
            "ask_probability": ask_probability,
            "bid_probability": bid_probability,
            "edge_buy": edge_buy,
            "edge_sell": edge_sell,
            "relative_edge": edge_filter.relative_edge,
            "net_ev": edge_filter.net_ev,
            "net_relative_edge": edge_filter.net_relative_edge,
            "effective_ask": edge_filter.effective_ask,
            "uncertainty_std_c": edge_filter.uncertainty_std_c,
            "uncertainty_tier": edge_filter.uncertainty_tier,
            "uncertainty_adjusted_hurdle": edge_filter.uncertainty_adjusted_hurdle,
            "relative_edge_hurdle": edge_filter.relative_edge_hurdle,
            "edge_policy_name": edge_filter.policy_name,
            "edge_policy_passed": edge_filter.passed,
            "reasons": reasons,
            "edge_attractive": (
                edge_filter.passed and "eliminated_by_observation" not in forced_reasons
            ),
            "executable": executable,
            "kelly_fraction": kelly_fraction,
            "size_usd": size_usd,
        }

    @staticmethod
    def _best_side(
        evaluations: list[dict[str, object]],
        *,
        predicate,
        allow_negative_edge: bool = False,
    ) -> dict[str, object] | None:
        candidates = [
            item
            for item in evaluations
            if predicate(item)
            and item.get("edge_buy") is not None
            and (allow_negative_edge or float(item["edge_buy"]) >= 0.0)
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda item: float(item["edge_buy"]))

    @staticmethod
    def _selected_reasons(
        *,
        executable_side: dict[str, object] | None,
        attractive_side: dict[str, object] | None,
        reference_side: dict[str, object] | None,
        yes_evaluation: dict[str, object],
        no_evaluation: dict[str, object],
    ) -> list[str]:
        if executable_side is not None:
            return []
        if attractive_side is not None:
            return list(attractive_side["reasons"])
        for candidate in [reference_side, yes_evaluation, no_evaluation]:
            if candidate is None:
                continue
            reasons = list(candidate["reasons"])
            if reasons and not all(reason == "edge_below_threshold" for reason in reasons):
                return reasons
        for candidate in [reference_side, yes_evaluation, no_evaluation]:
            if candidate is not None and candidate.get("ask_probability") is not None:
                return ["no_directional_edge"]
        return ["no_directional_edge"]

    @staticmethod
    def _side_book(
        orderbook_snapshot: OrderBookSnapshot,
        label: str,
        *,
        side: str,
    ):
        if side == "yes":
            return (orderbook_snapshot.yes_books or orderbook_snapshot.books).get(label)
        return orderbook_snapshot.no_books.get(label)

    @staticmethod
    def _side_diagnostic(
        orderbook_snapshot: OrderBookSnapshot,
        label: str,
        *,
        side: str,
    ) -> dict[str, object]:
        if side == "yes":
            diagnostics = orderbook_snapshot.yes_diagnostics or orderbook_snapshot.diagnostics
            diagnostic = diagnostics.get(label, {})
            if diagnostic:
                return diagnostic
            book = (orderbook_snapshot.yes_books or orderbook_snapshot.books).get(label)
            if book is None:
                return {}
            return {
                "token_id": book.token_id,
                "mapping_method": "legacy_yes_book_snapshot",
                "fetch_status": "ok",
                **PricingService._book_diagnostic_from_book(book),
            }
        diagnostic = orderbook_snapshot.no_diagnostics.get(label, {})
        if diagnostic:
            return diagnostic
        book = orderbook_snapshot.no_books.get(label)
        if book is None:
            return {}
        return {
            "token_id": book.token_id,
            "mapping_method": "legacy_no_book_snapshot",
            "fetch_status": "ok",
            **PricingService._book_diagnostic_from_book(book),
        }

    @staticmethod
    def _yes_market_probability(book) -> float | None:
        if book is None:
            return None
        if book.best_ask is not None:
            return book.best_ask
        if book.best_bid is not None:
            return book.best_bid
        return None

    @staticmethod
    def _optional_float(value: object) -> float | None:
        if value is None:
            return None
        return float(value)

    @staticmethod
    def _optional_str(value: object) -> str | None:
        if value in (None, ""):
            return None
        return str(value)

    @staticmethod
    def _compact_side_detail(evaluation: dict[str, object]) -> dict[str, object]:
        diagnostic = dict(evaluation["diagnostic"])
        diagnostic.pop("payload", None)
        return {
            "side": evaluation["side"],
            "token_id": evaluation["token_id"],
            "fair_probability": evaluation["fair_probability"],
            "shrunk_probability": evaluation["shrunk_probability"],
            "bid_probability": evaluation["bid_probability"],
            "ask_probability": evaluation["ask_probability"],
            "edge_buy": evaluation["edge_buy"],
            "edge_sell": evaluation["edge_sell"],
            "relative_edge": evaluation["relative_edge"],
            "net_ev": evaluation["net_ev"],
            "net_relative_edge": evaluation["net_relative_edge"],
            "effective_ask": evaluation["effective_ask"],
            "uncertainty_std_c": evaluation["uncertainty_std_c"],
            "uncertainty_tier": evaluation["uncertainty_tier"],
            "uncertainty_adjusted_hurdle": evaluation["uncertainty_adjusted_hurdle"],
            "relative_edge_hurdle": evaluation["relative_edge_hurdle"],
            "edge_policy_name": evaluation["edge_policy_name"],
            "edge_policy_passed": evaluation["edge_policy_passed"],
            "edge_attractive": evaluation["edge_attractive"],
            "executable": evaluation["executable"],
            "kelly_fraction": evaluation["kelly_fraction"],
            "size_usd": evaluation["size_usd"],
            "reasons": list(evaluation["reasons"]),
            "diagnostic": diagnostic,
        }

    @staticmethod
    def _book_diagnostic_from_book(book) -> dict[str, object]:
        best_bid = book.best_bid
        best_ask = book.best_ask
        book_state = "two_sided"
        if best_bid is None and best_ask is None:
            book_state = "empty_book"
        elif best_ask is None:
            book_state = "missing_best_ask"
        elif best_bid is None:
            book_state = "missing_best_bid"
        return {
            "book_state": book_state,
            "best_bid": best_bid,
            "best_ask": best_ask,
            "bid_depth": book.bid_depth,
            "ask_depth": book.ask_depth,
            "book_timestamp": None if book.timestamp is None else book.timestamp.isoformat(),
            "snapshot_age_seconds": None,
        }
