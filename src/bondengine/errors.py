"""Explicit domain exceptions for the bond pricing engine.

Invalid inputs, market-data anomalies, and solver failures raise clear
typed errors rather than silently returning bad prices.
"""


class BondEngineError(Exception):
    """Base exception for all bondengine domain errors."""


class ValidationError(BondEngineError):
    """Raised when bond terms, schedules, or parameters fail validation."""


class MarketDataError(BondEngineError):
    """Raised when yield curves or holiday calendars are invalid or stale."""


class ConvergenceError(BondEngineError):
    """Raised when an iterative solver (YTM or Z-spread) fails to converge."""


class ElasticityError(BondEngineError):
    """Raised when order/demand data is insufficient or degenerate."""
