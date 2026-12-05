"""Tests for Decimal/float64 bond pricing, accrued interest, and YTM solver."""

from datetime import date
from decimal import Decimal
import math

import pytest

from bondengine.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.daycount import DayCountConvention
from bondengine.errors import ConvergenceError, ValidationError
from bondengine.instruments import (
    AmortizingBond,
    FixedRateBond,
    Frequency,
    StubType,
    ZeroCouponBond,
)
from bondengine.pricing import (
    accrued_interest_decimal,
    price_from_yield_decimal,
    price_from_yield_float,
    yield_to_maturity_decimal,
    yield_to_maturity_float,
)


def test_textbook_bond_price_hand_worked() -> None:
    """Hand-worked textbook check: 2-year 6% semi-annual 100-par bond at 8% YTM.

    Cash flows: 3, 3, 3, 103 at t = 1, 2, 3, 4 semi-annual periods.
    Discount rate per period r = 0.08 / 2 = 0.04.
    PV = 3/1.04 + 3/1.04^2 + 3/1.04^3 + 103/1.04^4 = 96.37010478...
    """
    bond = FixedRateBond(
        bond_id="TEXTBOOK_2Y",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360_BOND_BASIS,
    )
    expected = (
        3.0 / 1.04
        + 3.0 / (1.04**2)
        + 3.0 / (1.04**3)
        + 103.0 / (1.04**4)
    )
    res_dec = price_from_yield_decimal(bond, date(2024, 1, 15), Decimal("0.08"))
    res_f64 = price_from_yield_float(bond, date(2024, 1, 15), 0.08)

    assert res_dec.accrued_interest == Decimal("0.00000000")
    assert res_dec.dirty_price == res_dec.clean_price
    assert abs(float(res_dec.clean_price) - expected) < 1e-8
    assert abs(res_f64.clean_price - expected) < 1e-12


def test_par_at_coupon_date_when_yield_equals_coupon() -> None:
    """Invariant: regular fixed bond at a coupon date with yield == coupon prices at par."""
    for dc in (DayCountConvention.THIRTY_360_BOND_BASIS, DayCountConvention.ACT_ACT_ICMA):
        bond = FixedRateBond(
            bond_id="PAR_TEST",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.055"),
            issue_date=date(2022, 6, 15),
            maturity_date=date(2027, 6, 15),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=dc,
        )
        # Settle on an interior coupon date: 2024-12-15
        settle = date(2024, 12, 15)
        res = price_from_yield_decimal(bond, settle, Decimal("0.055"))
        assert res.accrued_interest == Decimal("0.00000000")
        assert res.dirty_price == Decimal("1000.00000000")
        assert res.clean_price == Decimal("1000.00000000")


def test_dirty_equals_clean_plus_accrued_between_coupons() -> None:
    """Invariant: dirty = clean + accrued across instruments and conventions."""
    bond = FixedRateBond(
        bond_id="ACCRUED",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.08"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    # 45 days into [2024-01-15, 2024-07-15] (182 days total):
    # accrued = 1000 * 0.08 * (45 / (2 * 182)) = 3600 / 364 = 9.89010989...
    settle = date(2024, 2, 29)
    res_dec = price_from_yield_decimal(bond, settle, Decimal("0.06"))
    expected_accrued = Decimal("1000") * Decimal("0.08") * Decimal(45) / Decimal(364)

    assert abs(res_dec.accrued_interest - expected_accrued) < Decimal("1e-8")
    assert res_dec.dirty_price == res_dec.clean_price + res_dec.accrued_interest


@pytest.mark.parametrize("ytm_str", ["-0.025", "0.0", "0.05", "0.50", "2.00"])
def test_decimal_and_float_paths_agree_across_yields(ytm_str: str) -> None:
    """Decimal reference path and float64 fast path agree within 1e-7 on 1000-face bonds."""
    bonds = [
        FixedRateBond(
            bond_id="FIX_STUB",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            issue_date=date(2024, 3, 1),
            maturity_date=date(2029, 7, 15),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            stub_type=StubType.LONG_FIRST,
        ),
        ZeroCouponBond(
            bond_id="ZCB_10Y",
            face_value=Decimal("1000"),
            issue_date=date(2024, 1, 15),
            maturity_date=date(2034, 1, 15),
            day_count=DayCountConvention.ACT_ACT_ISDA,
        ),
        AmortizingBond(
            bond_id="AMORT_4Y",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.07"),
            issue_date=date(2024, 1, 15),
            maturity_date=date(2028, 1, 15),
            frequency=Frequency.QUARTERLY,
            day_count=DayCountConvention.ACT_365F,
        ),
    ]
    settle = date(2024, 6, 10)
    ytm_dec = Decimal(ytm_str)
    ytm_f64 = float(ytm_str)

    for b in bonds:
        d_res = price_from_yield_decimal(b, settle, ytm_dec)
        f_res = price_from_yield_float(b, settle, ytm_f64)
        assert abs(float(d_res.dirty_price) - f_res.dirty_price) < 1e-7
        assert abs(float(d_res.clean_price) - f_res.clean_price) < 1e-7
        assert abs(float(d_res.accrued_interest) - f_res.accrued_interest) < 1e-7


@pytest.mark.parametrize("true_ytm", [-0.03, 0.0, 0.0475, 0.25, 1.5])
def test_price_yield_price_round_trip(true_ytm: float) -> None:
    """Invariant: price -> yield -> price round-trip matches within 1e-9."""
    bond = FixedRateBond(
        bond_id="ROUNDTRIP",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    settle = date(2025, 3, 20)
    priced = price_from_yield_float(bond, settle, true_ytm)
    solved_y = yield_to_maturity_float(bond, settle, priced.clean_price, is_clean=True)
    repriced = price_from_yield_float(bond, settle, solved_y)

    assert abs(solved_y - true_ytm) < 1e-10
    assert abs(repriced.clean_price - priced.clean_price) < 1e-9

    # Also verify Decimal solver
    solved_y_dec = yield_to_maturity_decimal(
        bond, settle, Decimal(repr(priced.clean_price)), is_clean=True
    )
    assert abs(float(solved_y_dec) - true_ytm) < 1e-10


def test_edge_cases_one_cash_flow_long_maturity_and_zcb_ytm() -> None:
    # One cash flow left: 5Y semi-annual settled 2 months before maturity
    bond = FixedRateBond(
        bond_id="ONE_CF",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        issue_date=date(2021, 1, 15),
        maturity_date=date(2026, 1, 15),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360_BOND_BASIS,
    )
    settle = date(2025, 11, 15)
    p = price_from_yield_float(bond, settle, 0.04)
    y = yield_to_maturity_float(bond, settle, p.dirty_price, is_clean=False)
    assert math.isclose(y, 0.04, rel_tol=0, abs_tol=1e-11)

    # Very long 50-year maturity
    long_bond = FixedRateBond(
        bond_id="50Y",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.045"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2074, 1, 15),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360_BOND_BASIS,
    )
    p50 = price_from_yield_float(long_bond, date(2024, 1, 15), 0.07)
    y50 = yield_to_maturity_float(long_bond, date(2024, 1, 15), p50.clean_price)
    assert math.isclose(y50, 0.07, abs_tol=1e-11)

    # Zero-coupon bond exact YTM: 100 face, 5Y semi-annual, price = 100 / 1.03^10 -> 6% YTM
    zcb = ZeroCouponBond(
        bond_id="ZCB_YTM",
        face_value=Decimal("100"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360_BOND_BASIS,
    )
    target_zcb = 100.0 / (1.03**10)
    zcb_y = yield_to_maturity_float(zcb, date(2024, 1, 15), target_zcb)
    assert math.isclose(zcb_y, 0.06, abs_tol=1e-12)


def test_pricing_validation_and_convergence_errors() -> None:
    bond = FixedRateBond(
        bond_id="ERR",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        frequency=Frequency.SEMI_ANNUAL,
    )
    # Settlement at maturity
    with pytest.raises(ValidationError):
        price_from_yield_float(bond, date(2026, 1, 15), 0.05)

    # Settlement after maturity
    with pytest.raises(ValidationError):
        accrued_interest_decimal(bond, date(2026, 2, 1))

    # Settlement before issue
    with pytest.raises(ValidationError):
        price_from_yield_decimal(bond, date(2024, 1, 14), Decimal("0.05"))

    # Yield below compounding domain (-200% for semi-annual)
    with pytest.raises(ValidationError):
        price_from_yield_float(bond, date(2024, 6, 1), -2.0)

    # Non-positive target dirty price
    with pytest.raises(ValidationError):
        yield_to_maturity_float(bond, date(2024, 6, 1), -5.0, is_clean=False)

    # Forced solver non-convergence
    with pytest.raises(ConvergenceError):
        yield_to_maturity_float(bond, date(2024, 6, 1), 85.0, max_iter=1)

    # Holiday-adjusted payment date after maturity still raises when settlement >= maturity
    cal = HolidayCalendar.from_dates([date(2026, 1, 15)])
    hol_bond = FixedRateBond(
        bond_id="HOL_MAT",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        business_day_convention=BusinessDayConvention.FOLLOWING,
    )
    with pytest.raises(ValidationError):
        price_from_yield_float(hol_bond, date(2026, 1, 15), 0.05, calendar=cal)
