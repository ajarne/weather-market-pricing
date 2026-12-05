"""Shared enums for the trading bot domain."""

from __future__ import annotations

from enum import Enum


class TemperatureUnit(str, Enum):
    """Temperature units seen in market rules and observations."""

    CELSIUS = "C"
    FAHRENHEIT = "F"


class ForecastSource(str, Enum):
    """Forecast backbone source selector."""

    MOCK_GRAPHCAST = "mock_graphcast"
    LOCAL_FILE = "local_file"
    GRAPHCAST_REPO = "graphcast_repo"
    GRAPHCAST_GFS = "graphcast_gfs"
    GENCAST = "gencast"


class DistributionFamily(str, Enum):
    """Supported continuous uncertainty families."""

    NORMAL = "normal"
    SKEW_NORMAL = "skew_normal"
    EMPIRICAL_BOOTSTRAP = "empirical_bootstrap"


class ExecutionMode(str, Enum):
    """Trade execution mode."""

    DRY_RUN = "dry_run"
    PAPER = "paper"
    LIVE = "live"


class OrderSide(str, Enum):
    """Order side."""

    BUY = "buy"
    SELL = "sell"


class SignalAction(str, Enum):
    """Pricing decision outcome."""

    BUY = "buy"
    SKIP = "skip"


class MarketStatus(str, Enum):
    """Lifecycle status for grouped weather markets."""

    DISCOVERED = "discovered"
    PARSED = "parsed"
    FORECASTED = "forecasted"
    PRICED = "priced"
    SETTLED = "settled"
