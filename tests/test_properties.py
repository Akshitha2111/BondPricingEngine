"""Property-based invariant tests using Hypothesis."""

from datetime import date, timedelta
from decimal import Decimal
import math

from hypothesis import given, settings, strategies as st

from bondengine.daycount import DayCountConvention
from bondengine.instruments import AmortizingBond, FixedRateBond, Frequency
from bondengine.pricing import price_from_yield_decimal, price_from_yield_float, yield_to_maturity_float
from bondengine.risk import compute_risk_metrics
from bondengine.schedule import generate_schedule


@settings(max_examples=40)
@given(
    coupon_bp=st.integers(min_value=0, max_value=1500),
    years=st.integers(min_value=1, max_value=20),
    freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]),
    dc=st.sampled_from(
        [
            DayCountConvention.THIRTY_360_BOND_BASIS,
            DayCountConvention.THIRTY_E_360,
            DayCountConvention.ACT_360,
            DayCountConvention.ACT_365F,
            DayCountConvention.ACT_ACT_ISDA,
            DayCountConvention.ACT_ACT_ICMA,
        ]
    ),
    offset_days=st.integers(min_value=0, max_value=300),
    y1_bp=st.integers(min_value=-300, max_value=800),
    delta_bp=st.integers(min_value=1, max_value=600),
)
def test_property_monotonicity_convexity_accounting_and_roundtrip(
    coupon_bp: int,
    years: int,
    freq: Frequency,
    dc: DayCountConvention,
    offset_days: int,
    y1_bp: int,
    delta_bp: int,
) -> None:
    issue = date(2024, 1, 15)
    maturity = date(2024 + years, 1, 15)
    settle = issue + timedelta(days=min(offset_days, (maturity - issue).days - 1))

    bond = FixedRateBond(
        bond_id="PROP_FIX",
        face_value=Decimal("1000"),
        coupon_rate=Decimal(coupon_bp) / Decimal("10000"),
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        day_count=dc,
    )
    y1 = y1_bp / 10000.0
    y2 = (y1_bp + delta_bp) / 10000.0

    p1 = price_from_yield_float(bond, settle, y1)
    p2 = price_from_yield_float(bond, settle, y2)
    # 1. Price strictly falls as yield rises
    assert p1.dirty_price > p2.dirty_price

    # 2. Accounting identity dirty == clean + accrued
    assert math.isclose(p1.dirty_price, p1.clean_price + p1.accrued_interest, abs_tol=1e-9)

    # 3. Decimal vs float64 agreement
    p1_dec = price_from_yield_decimal(bond, settle, Decimal(coupon_bp) / Decimal("10000") if y1 == coupon_bp / 10000.0 else Decimal(f"{y1:.6f}"))
    assert abs(float(p1_dec.dirty_price) - p1.dirty_price) < 1e-6
    assert p1_dec.dirty_price == p1_dec.clean_price + p1_dec.accrued_interest

    # 4. Convexity >= 0
    risk = compute_risk_metrics(bond, settle, y1)
    assert risk.convexity >= 0.0

    # 5. Price -> YTM -> Price round trip
    y_solved = yield_to_maturity_float(bond, settle, p1.clean_price, is_clean=True)
    assert math.isclose(y_solved, y1, abs_tol=1e-9)


@settings(max_examples=30)
@given(
    face=st.integers(min_value=100, max_value=100_000),
    years=st.integers(min_value=1, max_value=10),
    freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]),
)
def test_property_amortizing_principal_sums_to_face(
    face: int,
    years: int,
    freq: Frequency,
) -> None:
    bond = AmortizingBond(
        bond_id="PROP_AMORT",
        face_value=Decimal(face),
        coupon_rate=Decimal("0.05"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2024 + years, 1, 15),
        frequency=freq,
    )
    sched = generate_schedule(bond)
    assert sched.total_principal == bond.face_value
