"""Tests for CallableBond validation, Yield-to-Call, and Yield-to-Worst."""

from datetime import date
from decimal import Decimal
import math

import pytest

from bondengine.daycount import DayCountConvention
from bondengine.errors import ValidationError
from bondengine.instruments import CallableBond, Frequency
from bondengine.pricing import yield_to_call, yield_to_worst


def test_callable_bond_premium_vs_discount_yield_to_worst() -> None:
    bond = CallableBond(
        bond_id="CALL_10NC2",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.07"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        call_schedule=(
            (date(2026, 1, 15), Decimal("100")),
            (date(2028, 1, 15), Decimal("100")),
        ),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360_BOND_BASIS,
    )
    settle = date(2024, 1, 15)

    # Premium bond (price = 105 > 100 call): earliest par call is worst for investor
    prem = yield_to_worst(bond, settle, 105.0, is_clean=True)
    assert prem.yield_to_worst < prem.ytm
    assert prem.worst_workout_date == date(2026, 1, 15)
    assert prem.worst_workout_label == "call@2026-01-15"

    # Discount bond (price = 92 < 100 call): maturity is worst for investor
    disc = yield_to_worst(bond, settle, 92.0, is_clean=True)
    assert math.isclose(disc.yield_to_worst, disc.ytm, abs_tol=1e-12)
    assert disc.worst_workout_date == date(2034, 1, 15)
    assert disc.worst_workout_label == "maturity"


def test_callable_bond_after_first_call_and_validation() -> None:
    bond = CallableBond(
        bond_id="CALL_MID",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        call_schedule=(
            (date(2025, 1, 15), Decimal("102")),
            (date(2027, 1, 15), Decimal("100")),
        ),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360_BOND_BASIS,
    )
    # Settle on 2025-07-15: first call (2025-01-15) already passed, only 2027-01-15 active
    res = yield_to_worst(bond, date(2025, 7, 15), 104.0)
    assert len(res.call_yields) == 1
    assert res.call_yields[0][0] == date(2027, 1, 15)

    with pytest.raises(ValidationError):
        yield_to_call(bond, date(2025, 7, 15), 104.0, date(2025, 1, 15), Decimal("102"))

    with pytest.raises(ValidationError):
        CallableBond(
            bond_id="BAD_CALL",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            call_schedule=((date(2029, 1, 15), Decimal("100")),),
        )
