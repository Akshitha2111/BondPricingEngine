"""Tests for day-count conventions against ISDA 2006 / ICMA Rule 251 reference cases."""

from datetime import date
from decimal import Decimal

import pytest

from bondengine.daycount import (
    DayCountConvention,
    add_months,
    year_fraction,
    year_fraction_decimal,
)
from bondengine.errors import ValidationError


def test_30_360_bond_basis_isda_4_16_f() -> None:
    """ISDA 2006 Section 4.16(f) '30/360' / Bond Basis worked checks."""
    # D1 = 31 -> 30, D2 = 31 -> 30 because D1 became 30: (30*2 + 0) / 360 = 1/6
    assert year_fraction_decimal(
        date(2024, 1, 31), date(2024, 3, 31), DayCountConvention.THIRTY_360_BOND_BASIS
    ) == Decimal(60) / Decimal(360)

    # D1 = 29 (not 30/31), so D2 = 31 is NOT clamped to 30 in Bond Basis:
    # 30*(3-2) + (31-29) = 32 days
    assert year_fraction_decimal(
        date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_360_BOND_BASIS
    ) == Decimal(32) / Decimal(360)

    # D1 = 30, D2 = 31 -> D2 becomes 30: 30*(4-3) + (30-30) = 30 days
    assert year_fraction_decimal(
        date(2024, 3, 30), date(2024, 4, 30), DayCountConvention.THIRTY_360_BOND_BASIS
    ) == Decimal(30) / Decimal(360)


def test_30e_360_eurobond_isda_4_16_g() -> None:
    """ISDA 2006 Section 4.16(g) 30E/360 Eurobond Basis checks."""
    # D1 = 29, D2 = 31 -> D2 clamped unconditionally to 30: 30*(3-2) + (30-29) = 31
    assert year_fraction_decimal(
        date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_E_360
    ) == Decimal(31) / Decimal(360)

    # 2024-01-31 to 2024-02-29: D1 = 30, D2 = 29 -> 30 + (29-30) = 29 days
    assert year_fraction_decimal(
        date(2024, 1, 31), date(2024, 2, 29), DayCountConvention.THIRTY_E_360
    ) == Decimal(29) / Decimal(360)


def test_act_360_and_act_365f() -> None:
    # 2024-02-28 to 2024-03-01 crosses Feb 29 (2 days)
    d1, d2 = date(2024, 2, 28), date(2024, 3, 1)
    assert year_fraction_decimal(d1, d2, DayCountConvention.ACT_360) == Decimal(2) / Decimal(360)
    assert year_fraction_decimal(d1, d2, DayCountConvention.ACT_365F) == Decimal(2) / Decimal(365)


def test_act_act_isda_cross_year_leap_split() -> None:
    """ISDA 2006 Section 4.16(b) / ISDA Actual-Actual example across 2003 (365) and 2004 (366)."""
    # 2003-11-01 to 2004-05-01:
    # 2003: Nov (30) + Dec (31) = 61 days / 365
    # 2004: Jan (31) + Feb (29) + Mar (31) + Apr (30) = 121 days / 366
    expected = Decimal(61) / Decimal(365) + Decimal(121) / Decimal(366)
    actual = year_fraction_decimal(
        date(2003, 11, 1), date(2004, 5, 1), DayCountConvention.ACT_ACT_ISDA
    )
    assert actual == expected

    # Full leap year = exactly 1.0
    assert year_fraction_decimal(
        date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_ACT_ISDA
    ) == Decimal(1)


def test_act_act_icma_regular_short_and_long_stubs() -> None:
    """ICMA Rule 251 / ISDA 2006 Section 4.16(c) regular, short stub, and long stub checks."""
    # Regular semi-annual EOM period: 2024-02-29 to 2024-08-31 = 184 days
    # Full period fraction = 184 / (2 * 184) = 0.5
    assert year_fraction_decimal(
        date(2024, 2, 29),
        date(2024, 8, 31),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2024, 2, 29),
        ref_end=date(2024, 8, 31),
        frequency=2,
    ) == Decimal("0.5")

    # Partial accrual inside regular period: 2024-02-29 to 2024-05-15 = 76 days -> 76 / 368
    assert year_fraction_decimal(
        date(2024, 2, 29),
        date(2024, 5, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2024, 2, 29),
        ref_end=date(2024, 8, 31),
        frequency=2,
    ) == Decimal(76) / Decimal(368)

    # Short first stub: 2024-07-01 to 2024-10-15 (semi-annual).
    # Notional regular period = [2024-04-15, 2024-10-15] = 183 days; stub = 106 days.
    assert year_fraction_decimal(
        date(2024, 7, 1),
        date(2024, 10, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2024, 7, 1),
        ref_end=date(2024, 10, 15),
        frequency=2,
        stub_direction="short_first",
    ) == Decimal(106) / Decimal(366)

    # Long first stub: 2024-01-15 to 2024-10-15 (semi-annual, 9 months).
    # Notional periods backward from 2024-10-15:
    #   [2024-04-15, 2024-10-15] = 183 days (full -> 183 / 366 = 0.5)
    #   [2023-10-15, 2024-04-15] = 183 days (overlap [2024-01-15, 2024-04-15] = 91 days -> 91 / 366)
    expected_long_first = Decimal(91) / Decimal(366) + Decimal(183) / Decimal(366)
    assert year_fraction_decimal(
        date(2024, 1, 15),
        date(2024, 10, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2024, 1, 15),
        ref_end=date(2024, 10, 15),
        frequency=2,
        stub_direction="long_first",
    ) == expected_long_first


def test_act_act_icma_long_last_stub() -> None:
    """Long last stub forward notional splitting under ICMA Rule 251."""
    # Semi-annual from 2024-01-15 to 2024-10-15 (forward):
    # Notional 1: [2024-01-15, 2024-07-15] = 182 days -> 182 / 364 = 0.5
    # Notional 2: [2024-07-15, 2025-01-15] = 184 days (overlap [2024-07-15, 2024-10-15] = 92 days -> 92 / 368)
    expected = Decimal(182) / Decimal(364) + Decimal(92) / Decimal(368)
    assert year_fraction_decimal(
        date(2024, 1, 15),
        date(2024, 10, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2024, 1, 15),
        ref_end=date(2024, 10, 15),
        frequency=2,
        stub_direction="long_last",
    ) == expected


def test_daycount_edge_cases_and_validation() -> None:
    assert year_fraction(date(2024, 5, 1), date(2024, 5, 1), DayCountConvention.ACT_365F) == 0.0

    with pytest.raises(ValidationError):
        year_fraction_decimal(date(2024, 5, 2), date(2024, 5, 1), DayCountConvention.ACT_360)

    with pytest.raises(ValidationError):
        year_fraction_decimal(date(2024, 1, 1), date(2024, 7, 1), DayCountConvention.ACT_ACT_ICMA)

    with pytest.raises(ValidationError):
        DayCountConvention.parse("30/999")


def test_add_months_eom_and_leap_day() -> None:
    assert add_months(date(2024, 2, 29), 6, eom_rule=True) == date(2024, 8, 31)
    assert add_months(date(2024, 2, 29), 12, eom_rule=True) == date(2025, 2, 28)
    assert add_months(date(2024, 2, 29), 12, eom_rule=False) == date(2025, 2, 28)
    assert add_months(date(2025, 2, 28), -12, eom_rule=True) == date(2024, 2, 29)
