"""Tests for analytic Macaulay/modified duration, convexity, DV01, and finite-diff parity."""

from datetime import date
from decimal import Decimal
import math

import pytest

from bondengine.daycount import DayCountConvention
from bondengine.errors import ValidationError
from bondengine.instruments import AmortizingBond, FixedRateBond, Frequency, ZeroCouponBond
from bondengine.pricing import price_from_yield_float
from bondengine.risk import compute_risk_metrics, finite_difference_risk


def test_zero_coupon_closed_form_duration_and_convexity() -> None:
    """Textbook check: annual zero-coupon bond has D_mac = T, D_mod = T/(1+y), C = T(T+1)/(1+y)^2."""
    zcb = ZeroCouponBond(
        bond_id="ZCB_5Y",
        face_value=Decimal("1000"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.THIRTY_360_BOND_BASIS,
    )
    y = 0.05
    r = compute_risk_metrics(zcb, date(2024, 1, 15), y)
    assert math.isclose(r.macaulay_duration, 5.0, abs_tol=1e-12)
    assert math.isclose(r.modified_duration, 5.0 / 1.05, abs_tol=1e-12)
    assert math.isclose(r.convexity, 5.0 * 6.0 / (1.05**2), abs_tol=1e-12)
    assert math.isclose(r.dv01, r.modified_duration * r.dirty_price * 1e-4, abs_tol=1e-12)


@pytest.mark.parametrize("ytm", [-0.02, 0.04, 0.12])
def test_analytic_risk_matches_finite_difference_bumps(ytm: float) -> None:
    """Invariant: analytic duration, convexity, DV01 match central finite differences."""
    bonds = [
        FixedRateBond(
            bond_id="BULLET_7Y",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.055"),
            issue_date=date(2024, 1, 15),
            maturity_date=date(2031, 1, 15),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
        ),
        AmortizingBond(
            bond_id="AMORT_4Y",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            issue_date=date(2024, 1, 15),
            maturity_date=date(2028, 1, 15),
            frequency=Frequency.QUARTERLY,
            day_count=DayCountConvention.ACT_365F,
        ),
    ]
    settle = date(2024, 9, 10)
    for b in bonds:
        analytic = compute_risk_metrics(b, settle, ytm)
        fd_mod, fd_conv, fd_dv01 = finite_difference_risk(b, settle, ytm, bump=1e-5)

        assert analytic.convexity >= 0.0
        assert math.isclose(analytic.modified_duration, fd_mod, rel_tol=1e-6, abs_tol=1e-6)
        assert math.isclose(analytic.convexity, fd_conv, rel_tol=1e-4, abs_tol=1e-4)
        assert math.isclose(analytic.dv01, fd_dv01, rel_tol=1e-6, abs_tol=1e-6)


def test_price_strictly_decreases_as_yield_rises() -> None:
    """Invariant: positive cash flows imply strictly falling price as yield increases."""
    bond = FixedRateBond(
        bond_id="MONO",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
    )
    yields = [-0.03, 0.0, 0.02, 0.05, 0.10, 0.25]
    prices = [price_from_yield_float(bond, date(2024, 6, 1), y).dirty_price for y in yields]
    assert all(prices[i] > prices[i + 1] for i in range(len(prices) - 1))

    with pytest.raises(ValidationError):
        finite_difference_risk(bond, date(2024, 6, 1), 0.05, bump=0.0)
