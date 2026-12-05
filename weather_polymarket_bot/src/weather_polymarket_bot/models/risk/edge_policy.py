"""Edge-filter policies that combine absolute, relative, and uncertainty-aware hurdles."""

from __future__ import annotations

from dataclasses import dataclass, field

from weather_polymarket_bot.models.risk.limits import RiskLimits


@dataclass(frozen=True)
class EdgeFilterResult:
    """Structured edge evaluation for one executable side."""

    policy_name: str
    absolute_edge: float | None = None
    relative_edge: float | None = None
    net_ev: float | None = None
    net_relative_edge: float | None = None
    effective_ask: float | None = None
    uncertainty_std_c: float | None = None
    uncertainty_tier: str = "unknown"
    coarse_uncertainty: bool = False
    uncertainty_adjusted_hurdle: float | None = None
    relative_edge_hurdle: float | None = None
    passed: bool = False
    reasons: list[str] = field(default_factory=list)


def evaluate_edge_filter(
    *,
    fair_probability: float,
    ask_probability: float | None,
    model_std_c: float,
    risk_limits: RiskLimits,
    fee_bps: float,
    slippage_bps: float,
    below_minimum_history_threshold: bool = False,
    calibration_quality_flag: str | None = None,
    model_confidence_flag: str | None = None,
    uncertainty_fallback_level: str | None = None,
) -> EdgeFilterResult:
    """Evaluate one side of an outcome under the configured edge policy."""

    policy_name = str(risk_limits.edge_policy or "flat_absolute")
    if ask_probability is None:
        return EdgeFilterResult(
            policy_name=policy_name,
            uncertainty_std_c=model_std_c,
            reasons=["no_ask"],
        )

    absolute_edge = float(fair_probability) - float(ask_probability)
    effective_ask = float(ask_probability) + (fee_bps + slippage_bps) / 10_000.0
    net_ev = float(fair_probability) - effective_ask
    price_denominator = max(float(ask_probability), 0.001)
    effective_denominator = max(effective_ask, 0.001)
    relative_edge = absolute_edge / price_denominator
    net_relative_edge = net_ev / effective_denominator

    uncertainty_tier, uncertainty_multiplier = _uncertainty_profile(
        model_std_c=model_std_c,
        risk_limits=risk_limits,
        below_minimum_history_threshold=below_minimum_history_threshold,
        calibration_quality_flag=calibration_quality_flag,
        model_confidence_flag=model_confidence_flag,
        uncertainty_fallback_level=uncertainty_fallback_level,
    )
    cheap_tail = float(ask_probability) <= risk_limits.cheap_tail_price_cutoff
    absolute_floor = (
        risk_limits.cheap_tail_absolute_edge_floor
        if cheap_tail
        else risk_limits.standard_absolute_edge_floor
    )
    relative_floor = (
        risk_limits.cheap_tail_min_relative_edge_threshold
        if cheap_tail
        else risk_limits.min_relative_edge_threshold
    )
    uncertainty_adjusted_hurdle = absolute_floor * uncertainty_multiplier
    relative_edge_hurdle = relative_floor * uncertainty_multiplier

    base_payload = {
        "policy_name": policy_name,
        "absolute_edge": absolute_edge,
        "relative_edge": relative_edge,
        "net_ev": net_ev,
        "net_relative_edge": net_relative_edge,
        "effective_ask": effective_ask,
        "uncertainty_std_c": model_std_c,
        "uncertainty_tier": uncertainty_tier,
        "coarse_uncertainty": uncertainty_multiplier > 1.0
        and (
            below_minimum_history_threshold
            or calibration_quality_flag in {"coarse_uncertainty_fallback", "thin_station_lead_history"}
            or model_confidence_flag == "low"
        ),
        "uncertainty_adjusted_hurdle": uncertainty_adjusted_hurdle,
        "relative_edge_hurdle": relative_edge_hurdle,
    }

    reasons: list[str] = []
    if net_ev <= risk_limits.min_net_ev_threshold:
        reasons.append("net_ev_non_positive")

    if policy_name == "flat_absolute":
        if absolute_edge < risk_limits.min_edge_threshold:
            reasons.append("edge_below_threshold")
        return EdgeFilterResult(**base_payload, passed=not reasons, reasons=reasons)

    if policy_name == "relative_only":
        if net_relative_edge < relative_edge_hurdle:
            reasons.append("relative_edge_below_threshold")
        return EdgeFilterResult(**base_payload, passed=not reasons, reasons=reasons)

    if policy_name == "uncertainty_only":
        if absolute_edge < uncertainty_adjusted_hurdle:
            reasons.append("uncertainty_adjusted_edge_below_threshold")
        return EdgeFilterResult(**base_payload, passed=not reasons, reasons=reasons)

    if absolute_edge < uncertainty_adjusted_hurdle:
        reasons.append("uncertainty_adjusted_edge_below_threshold")
    if net_relative_edge < relative_edge_hurdle:
        reasons.append("relative_edge_below_threshold")
    return EdgeFilterResult(**base_payload, passed=not reasons, reasons=reasons)


def _uncertainty_profile(
    *,
    model_std_c: float,
    risk_limits: RiskLimits,
    below_minimum_history_threshold: bool,
    calibration_quality_flag: str | None,
    model_confidence_flag: str | None,
    uncertainty_fallback_level: str | None,
) -> tuple[str, float]:
    coarse_multiplier = 1.0
    if below_minimum_history_threshold:
        coarse_multiplier = max(coarse_multiplier, risk_limits.coarse_uncertainty_multiplier)
    if calibration_quality_flag in {
        "coarse_uncertainty_fallback",
        "thin_station_lead_history",
        "unseen_station",
    }:
        coarse_multiplier = max(coarse_multiplier, risk_limits.coarse_uncertainty_multiplier)
    if model_confidence_flag == "low":
        coarse_multiplier = max(coarse_multiplier, risk_limits.coarse_uncertainty_multiplier)
    if uncertainty_fallback_level in {"lead_time_bucket", "month", "global", "fallback_distribution"}:
        coarse_multiplier = max(coarse_multiplier, risk_limits.coarse_uncertainty_multiplier)

    if model_std_c <= risk_limits.low_uncertainty_std_c:
        return "low", coarse_multiplier
    if model_std_c <= risk_limits.medium_uncertainty_std_c:
        return "medium", risk_limits.medium_uncertainty_multiplier * coarse_multiplier
    return "high", risk_limits.high_uncertainty_multiplier * coarse_multiplier
