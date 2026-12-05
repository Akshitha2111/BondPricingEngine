"""High-Precision Bond Pricing Engine."""

from bondengine.errors import (
    BondEngineError,
    ConvergenceError,
    ElasticityError,
    MarketDataError,
    ValidationError,
)

__all__ = [
    "BondEngineError",
    "ConvergenceError",
    "ElasticityError",
    "MarketDataError",
    "ValidationError",
    "__version__",
]

__version__ = "0.1.0"
