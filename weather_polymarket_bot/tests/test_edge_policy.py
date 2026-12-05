from weather_polymarket_bot.models.risk.edge_policy import evaluate_edge_filter
from weather_polymarket_bot.models.risk.limits import RiskLimits


def test_hybrid_edge_filter_allows_cheap_tail_with_strong_relative_edge() -> None:
    flat = evaluate_edge_filter(
        fair_probability=0.03,
        ask_probability=0.02,
        model_std_c=1.0,
        risk_limits=RiskLimits(edge_policy="flat_absolute"),
        fee_bps=10.0,
        slippage_bps=20.0,
    )
    hybrid = evaluate_edge_filter(
        fair_probability=0.03,
        ask_probability=0.02,
        model_std_c=1.0,
        risk_limits=RiskLimits(edge_policy="hybrid"),
        fee_bps=10.0,
        slippage_bps=20.0,
    )

    assert flat.passed is False
    assert "edge_below_threshold" in flat.reasons
    assert hybrid.passed is True
    assert hybrid.net_relative_edge is not None and hybrid.net_relative_edge > 0.25


def test_hybrid_edge_filter_rejects_same_tail_when_uncertainty_is_high() -> None:
    hybrid = evaluate_edge_filter(
        fair_probability=0.03,
        ask_probability=0.02,
        model_std_c=3.5,
        risk_limits=RiskLimits(edge_policy="hybrid"),
        fee_bps=10.0,
        slippage_bps=20.0,
    )

    assert hybrid.passed is False
    assert hybrid.uncertainty_tier == "high"
    assert "uncertainty_adjusted_edge_below_threshold" in hybrid.reasons
