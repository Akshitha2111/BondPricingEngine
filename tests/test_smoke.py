"""Baseline smoke tests verifying package structure and error hierarchy."""

import bondengine
from bondengine.errors import (
    BondEngineError,
    ConvergenceError,
    ElasticityError,
    MarketDataError,
    ValidationError,
)


def test_version_defined() -> None:
    assert bondengine.__version__ == "0.1.0"


def test_error_hierarchy() -> None:
    for exc_cls in (ValidationError, MarketDataError, ConvergenceError, ElasticityError):
        assert issubclass(exc_cls, BondEngineError)
