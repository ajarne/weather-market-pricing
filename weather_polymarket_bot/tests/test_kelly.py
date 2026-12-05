from weather_polymarket_bot.models.sizing.kelly import (
    FractionalKellySizer,
    kelly_fraction_for_buy,
    shrink_probability,
)


def test_kelly_fraction_and_shrink_are_conservative() -> None:
    shrunk = shrink_probability(0.62, 0.50, 0.25)
    assert round(shrunk, 4) == 0.59

    raw = kelly_fraction_for_buy(fair_probability=0.59, ask_probability=0.45)
    assert raw > 0

    sizer = FractionalKellySizer(fraction=0.10, max_fraction=0.25)
    size_fraction = sizer.suggested_fraction(fair_probability=0.59, ask_probability=0.45)
    assert 0 < size_fraction <= 0.25
