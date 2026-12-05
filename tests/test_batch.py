"""Tests for NumPy vectorized batch pricing, YTM solving, and multiprocessing determinism."""

from datetime import date
from decimal import Decimal
import hashlib
import json

import pytest

from bondengine.batch import (
    BatchRequest,
    pack_batch_matrices,
    price_and_risk_matrices,
    price_portfolio_batch,
    price_portfolio_naive,
)
from bondengine.daycount import DayCountConvention
from bondengine.errors import ConvergenceError, ValidationError
from bondengine.instruments import AmortizingBond, FixedRateBond, Frequency, StubType, ZeroCouponBond
from bondengine.pricing import price_from_yield_decimal


def _sample_requests(count: int = 40) -> list[BatchRequest]:
    requests: list[BatchRequest] = []
    for i in range(count):
        kind = i % 3
        if kind == 0:
            bond = FixedRateBond(
                bond_id=f"FIX_{i:04d}",
                face_value=Decimal("1000"),
                coupon_rate=Decimal(f"0.0{3 + (i % 6)}"),
                issue_date=date(2023, 1, 15),
                maturity_date=date(2028 + (i % 5), 1, 15),
                frequency=Frequency.SEMI_ANNUAL if i % 2 == 0 else Frequency.QUARTERLY,
                day_count=DayCountConvention.ACT_ACT_ICMA,
                stub_type=StubType.SHORT_FIRST,
            )
        elif kind == 1:
            bond = ZeroCouponBond(
                bond_id=f"ZCB_{i:04d}",
                face_value=Decimal("1000"),
                issue_date=date(2023, 1, 15),
                maturity_date=date(2029 + (i % 4), 1, 15),
                day_count=DayCountConvention.ACT_ACT_ISDA,
            )
        else:
            bond = AmortizingBond(
                bond_id=f"AMORT_{i:04d}",
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0.065"),
                issue_date=date(2023, 1, 15),
                maturity_date=date(2027 + (i % 3), 1, 15),
                frequency=Frequency.ANNUAL,
                day_count=DayCountConvention.THIRTY_360_BOND_BASIS,
            )

        if i % 4 == 0:
            # Exercise batch YTM solver from clean price
            settle = date(2024, 6, 15)
            p_ref = price_from_yield_decimal(bond, settle, Decimal("0.055"))
            requests.append(BatchRequest(bond=bond, market_price=float(p_ref.clean_price), is_clean=True))
        else:
            ytm = -0.01 if i % 7 == 0 else 0.04 + 0.005 * (i % 10)
            requests.append(BatchRequest(bond=bond, ytm=ytm))
    return requests


def _hash_results(results: list) -> str:
    payload = [
        {
            "bond_id": r.bond_id,
            "settlement_date": r.settlement_date.isoformat(),
            "ytm": f"{r.ytm:.12f}",
            "dirty_price": f"{r.dirty_price:.8f}",
            "clean_price": f"{r.clean_price:.8f}",
            "accrued_interest": f"{r.accrued_interest:.8f}",
            "macaulay_duration": f"{r.macaulay_duration:.10f}",
            "modified_duration": f"{r.modified_duration:.10f}",
            "convexity": f"{r.convexity:.10f}",
            "dv01": f"{r.dv01:.10f}",
        }
        for r in results
    ]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def test_batch_matches_naive_and_decimal_reference() -> None:
    settle = date(2024, 6, 15)
    reqs = _sample_requests(24)
    naive = price_portfolio_naive(reqs, settle)
    batch = price_portfolio_batch(reqs, settle, workers=1, chunk_size=7)

    assert len(naive) == len(batch) == len(reqs)
    for n_res, b_res, req in zip(naive, batch, reqs):
        assert n_res.bond_id == b_res.bond_id
        assert abs(n_res.ytm - b_res.ytm) < 1e-11
        assert abs(n_res.dirty_price - b_res.dirty_price) < 1e-9
        assert abs(n_res.clean_price - b_res.clean_price) < 1e-9
        assert abs(n_res.accrued_interest - b_res.accrued_interest) < 1e-10
        assert abs(n_res.macaulay_duration - b_res.macaulay_duration) < 1e-9
        assert abs(n_res.modified_duration - b_res.modified_duration) < 1e-9
        assert abs(n_res.convexity - b_res.convexity) < 1e-8
        assert abs(n_res.dv01 - b_res.dv01) < 1e-9

        dec_res = price_from_yield_decimal(req.bond, settle, Decimal(repr(b_res.ytm)))
        assert abs(float(dec_res.dirty_price) - b_res.dirty_price) < 1e-7


def test_multiprocessing_hash_identical_to_single_process() -> None:
    """Invariant: 1 worker and multi-worker batch produce identical SHA-256 output hash."""
    settle = date(2024, 6, 15)
    reqs = _sample_requests(40)

    res_1 = price_portfolio_batch(reqs, settle, workers=1, chunk_size=10)
    res_2 = price_portfolio_batch(reqs, settle, workers=2, chunk_size=10)
    res_4 = price_portfolio_batch(reqs, settle, workers=4, chunk_size=10)

    assert res_1 == res_2 == res_4
    assert _hash_results(res_1) == _hash_results(res_2) == _hash_results(res_4)


def test_batch_validation_errors() -> None:
    bond = FixedRateBond(
        bond_id="B1",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
    )
    with pytest.raises(ValidationError):
        BatchRequest(bond=bond)
    with pytest.raises(ValidationError):
        BatchRequest(bond=bond, ytm=0.05, market_price=100.0)
    with pytest.raises(ValidationError):
        price_portfolio_batch([BatchRequest(bond=bond, ytm=0.05)], date(2024, 6, 1), workers=0)

    matrices = pack_batch_matrices([bond], date(2024, 6, 1))
    with pytest.raises(ValidationError):
        price_and_risk_matrices(matrices, yields=[-2.0])  # type: ignore[arg-type]

    # Verify solver raises ConvergenceError cleanly in batch path
    from bondengine.batch import solve_ytm_matrices
    with pytest.raises(ConvergenceError):
        solve_ytm_matrices(matrices, target_prices=[85.0], max_iter=1)  # type: ignore[arg-type]
