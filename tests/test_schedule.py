"""Tests for bond instruments, validation, and cash-flow schedule generation."""

from datetime import date
from decimal import Decimal

import pytest

from bondengine.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.daycount import DayCountConvention
from bondengine.errors import ValidationError
from bondengine.instruments import (
    AmortizingBond,
    FixedRateBond,
    Frequency,
    StubType,
    ZeroCouponBond,
)
from bondengine.schedule import compute_settlement_date, generate_schedule


@pytest.mark.parametrize(
    ("freq", "expected_periods"),
    [
        (Frequency.ANNUAL, 2),
        (Frequency.SEMI_ANNUAL, 4),
        (Frequency.QUARTERLY, 8),
        (Frequency.MONTHLY, 24),
    ],
)
def test_regular_schedules_across_frequencies(freq: Frequency, expected_periods: int) -> None:
    bond = FixedRateBond(
        bond_id="REG",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.06"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        frequency=freq,
        day_count=DayCountConvention.THIRTY_360_BOND_BASIS,
    )
    sched = generate_schedule(bond)
    assert len(sched.periods) == expected_periods
    assert sched.total_principal == Decimal("1000")
    assert all(not p.is_stub for p in sched.periods)
    # 30/360 regular period coupon = 1000 * 0.06 / freq
    expected_coupon = Decimal("1000") * Decimal("0.06") / Decimal(int(freq))
    assert all(p.coupon_amount == expected_coupon for p in sched.periods)


def test_eom_rule_vs_non_eom_no_day_drift() -> None:
    # EOM True: Feb 28, 2025 backward -> Aug 31, 2024 -> Feb 29, 2024
    eom_bond = FixedRateBond(
        bond_id="EOM",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        issue_date=date(2024, 2, 29),
        maturity_date=date(2025, 2, 28),
        frequency=Frequency.SEMI_ANNUAL,
        eom_rule=True,
    )
    sched_eom = generate_schedule(eom_bond)
    assert [(p.accrual_start, p.accrual_end) for p in sched_eom.periods] == [
        (date(2024, 2, 29), date(2024, 8, 31)),
        (date(2024, 8, 31), date(2025, 2, 28)),
    ]

    # Non-EOM from Jan 31 -> Apr 30 -> Jul 31 (no drift to 30th on Jul!)
    non_eom = FixedRateBond(
        bond_id="NO_EOM",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.04"),
        issue_date=date(2024, 1, 31),
        maturity_date=date(2024, 7, 31),
        frequency=Frequency.QUARTERLY,
        eom_rule=False,
    )
    sched_no_eom = generate_schedule(non_eom)
    assert [(p.accrual_start, p.accrual_end) for p in sched_no_eom.periods] == [
        (date(2024, 1, 31), date(2024, 4, 30)),
        (date(2024, 4, 30), date(2024, 7, 31)),
    ]


def test_short_and_long_first_and_last_stubs() -> None:
    # Implicit short first stub: 2024-03-01 to 2025-07-15 (semi-annual -> Jan 15, Jul 15)
    short_first = FixedRateBond(
        bond_id="SF",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        issue_date=date(2024, 3, 1),
        maturity_date=date(2025, 7, 15),
        frequency=Frequency.SEMI_ANNUAL,
        stub_type=StubType.SHORT_FIRST,
    )
    sf_sched = generate_schedule(short_first)
    assert [(p.accrual_start, p.accrual_end, p.stub_kind) for p in sf_sched.periods] == [
        (date(2024, 3, 1), date(2024, 7, 15), "short_first"),
        (date(2024, 7, 15), date(2025, 1, 15), None),
        (date(2025, 1, 15), date(2025, 7, 15), None),
    ]

    # Implicit long first stub: merges [2024-03-01, 2024-07-15] and [2024-07-15, 2025-01-15]
    long_first = FixedRateBond(
        bond_id="LF",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        issue_date=date(2024, 3, 1),
        maturity_date=date(2025, 7, 15),
        frequency=Frequency.SEMI_ANNUAL,
        stub_type=StubType.LONG_FIRST,
    )
    lf_sched = generate_schedule(long_first)
    assert [(p.accrual_start, p.accrual_end, p.stub_kind) for p in lf_sched.periods] == [
        (date(2024, 3, 1), date(2025, 1, 15), "long_first"),
        (date(2025, 1, 15), date(2025, 7, 15), None),
    ]

    # Short last stub (forward from issue)
    short_last = FixedRateBond(
        bond_id="SL",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 3, 1),
        frequency=Frequency.SEMI_ANNUAL,
        stub_type=StubType.SHORT_LAST,
    )
    sl_sched = generate_schedule(short_last)
    assert [(p.accrual_start, p.accrual_end, p.stub_kind) for p in sl_sched.periods] == [
        (date(2024, 1, 15), date(2024, 7, 15), None),
        (date(2024, 7, 15), date(2025, 1, 15), None),
        (date(2025, 1, 15), date(2025, 3, 1), "short_last"),
    ]

    # Long last stub (explicit penultimate coupon)
    long_last = FixedRateBond(
        bond_id="LL",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 10, 15),
        frequency=Frequency.SEMI_ANNUAL,
        penultimate_coupon_date=date(2025, 1, 15),
    )
    ll_sched = generate_schedule(long_last)
    assert [(p.accrual_start, p.accrual_end, p.stub_kind) for p in ll_sched.periods] == [
        (date(2024, 1, 15), date(2024, 7, 15), None),
        (date(2024, 7, 15), date(2025, 1, 15), None),
        (date(2025, 1, 15), date(2025, 10, 15), "long_last"),
    ]


def test_holiday_adjusted_payment_dates_and_settlement_lag() -> None:
    cal = HolidayCalendar.from_dates([date(2025, 7, 15)])
    bond = FixedRateBond(
        bond_id="HOL",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        issue_date=date(2024, 7, 15),
        maturity_date=date(2025, 7, 15),
        frequency=Frequency.ANNUAL,
        business_day_convention=BusinessDayConvention.FOLLOWING,
        settlement_lag=2,
    )
    sched = generate_schedule(bond, cal)
    assert sched.periods[0].accrual_end == date(2025, 7, 15)
    assert sched.periods[0].payment_date == date(2025, 7, 16)
    assert compute_settlement_date(date(2025, 7, 11), bond.settlement_lag, cal) == date(2025, 7, 16)


def test_zero_coupon_and_amortizing_principal_invariant() -> None:
    zcb = ZeroCouponBond(
        bond_id="ZCB",
        face_value=Decimal("1000"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
    )
    zcb_sched = generate_schedule(zcb)
    assert len(zcb_sched.periods) == 1
    assert zcb_sched.total_coupons == Decimal("0")
    assert zcb_sched.total_principal == Decimal("1000")

    # Amortizing bond with unequal-divisible principal (1000 / 3) sums strictly to 1000
    amort = AmortizingBond(
        bond_id="AMORT",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.06"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2027, 1, 1),
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.THIRTY_360_BOND_BASIS,
    )
    a_sched = generate_schedule(amort)
    assert len(a_sched.periods) == 3
    assert a_sched.total_principal == Decimal("1000")
    # Coupon declines as outstanding principal amortizes
    assert a_sched.periods[0].coupon_amount > a_sched.periods[1].coupon_amount > a_sched.periods[2].coupon_amount


def test_invalid_bond_inputs_raise_validation_error() -> None:
    with pytest.raises(ValidationError):
        FixedRateBond(
            bond_id="",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            issue_date=date(2024, 1, 1),
            maturity_date=date(2025, 1, 1),
        )

    with pytest.raises(ValidationError):
        FixedRateBond(
            bond_id="BAD_DATES",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            issue_date=date(2025, 1, 1),
            maturity_date=date(2024, 1, 1),
        )

    with pytest.raises(ValidationError):
        FixedRateBond(
            bond_id="NEG_CPN",
            face_value=Decimal("100"),
            coupon_rate=Decimal("-0.01"),
            issue_date=date(2024, 1, 1),
            maturity_date=date(2025, 1, 1),
        )

    with pytest.raises(ValidationError):
        FixedRateBond(
            bond_id="FLOAT_INPUT",
            face_value=100.0,  # type: ignore[arg-type]
            coupon_rate=Decimal("0.05"),
            issue_date=date(2024, 1, 1),
            maturity_date=date(2025, 1, 1),
        )

    with pytest.raises(ValidationError):
        AmortizingBond(
            bond_id="BAD_AMORT",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            issue_date=date(2024, 1, 1),
            maturity_date=date(2026, 1, 1),
            frequency=Frequency.ANNUAL,
            principal_repayments=(Decimal("40"), Decimal("50")),
        )

    with pytest.raises(ValidationError):
        Frequency.parse(3)
