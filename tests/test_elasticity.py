"""Tests for constant-elasticity demand regression, bootstrap CI, and error cases."""

import math
from pathlib import Path
import random

import pytest

from bondengine.elasticity import (
    estimate_demand_elasticity,
    estimate_demand_elasticity_from_csv,
)
from bondengine.errors import ElasticityError


def test_exact_noiseless_elasticity_recovery() -> None:
    # Q = 1_000_000 * P^(-1.8)
    true_k = 1_000_000.0
    true_e = 1.8
    prices = [95.0, 98.0, 100.0, 102.0, 105.0, 108.0]
    quantities = [true_k * (p ** (-true_e)) for p in prices]

    res = estimate_demand_elasticity(prices, quantities, seed=123, n_bootstrap=300)
    assert math.isclose(res.elasticity, true_e, abs_tol=1e-10)
    assert math.isclose(res.scale_k, true_k, rel_tol=1e-9)
    assert math.isclose(res.r_squared, 1.0, abs_tol=1e-12)
    assert res.standard_error < 1e-10
    assert res.revenue_maximizing_price is None
    assert res.market_clearing_price is None


def test_seeded_synthetic_data_bootstrap_ci_contains_true_elasticity() -> None:
    """Invariant: on seeded synthetic log-normal demand data, bootstrap CI contains truth."""
    rng = random.Random(2026)
    true_k = 500_000.0
    true_e = 1.45
    prices = [94.0 + 0.5 * i for i in range(30)]
    quantities = [
        true_k * (p ** (-true_e)) * math.exp(rng.gauss(0.0, 0.02))
        for p in prices
    ]

    res1 = estimate_demand_elasticity(prices, quantities, seed=42, n_bootstrap=1000)
    res2 = estimate_demand_elasticity(prices, quantities, seed=42, n_bootstrap=1000)

    # Determinism check
    assert res1 == res2
    assert res1.ci_low <= true_e <= res1.ci_high
    assert res1.r_squared > 0.85


def test_market_clearing_price_reported_only_when_supported() -> None:
    true_k = 2_000_000.0
    true_e = 2.0
    prices = [96.0, 98.0, 100.0, 102.0, 104.0]
    quantities = [true_k * (p ** (-true_e)) for p in prices]

    # At P = 100, Q = 2_000_000 / 10_000 = 200 -> within observed [96, 104]
    res_in = estimate_demand_elasticity(
        prices, quantities, seed=7, n_bootstrap=200, target_supply=200.0
    )
    assert res_in.market_clearing_price is not None
    assert math.isclose(res_in.market_clearing_price, 100.0, rel_tol=1e-9)
    assert res_in.revenue_maximizing_price is None

    # Target supply requiring P = 50 (far outside observed [96, 104]) -> omitted
    res_out = estimate_demand_elasticity(
        prices, quantities, seed=7, n_bootstrap=200, target_supply=800.0
    )
    assert res_out.market_clearing_price is None


def test_insufficient_and_degenerate_demand_data_raise_elasticity_error(tmp_path: Path) -> None:
    # Too few observations
    with pytest.raises(ElasticityError):
        estimate_demand_elasticity([100.0, 101.0], [500.0, 480.0])

    # Zero price variance
    with pytest.raises(ElasticityError):
        estimate_demand_elasticity([100.0, 100.0, 100.0], [500.0, 490.0, 480.0])

    # Zero quantity variance
    with pytest.raises(ElasticityError):
        estimate_demand_elasticity([98.0, 100.0, 102.0], [500.0, 500.0, 500.0])

    # Non-positive price or quantity
    with pytest.raises(ElasticityError):
        estimate_demand_elasticity([98.0, 0.0, 102.0], [500.0, 480.0, 450.0])
    with pytest.raises(ElasticityError):
        estimate_demand_elasticity([98.0, 100.0, 102.0], [500.0, -10.0, 450.0])

    # CSV loading
    csv_path = tmp_path / "orders.csv"
    csv_path.write_text("price,quantity\n98,1200\n100,1000\n102,840\n", encoding="utf-8")
    csv_res = estimate_demand_elasticity_from_csv(csv_path, seed=11, n_bootstrap=200)
    assert csv_res.n_obs == 3
    assert csv_res.elasticity > 0.0
