"""Day-count conventions for bond accrual and schedule year fractions.

Supported conventions:
- 30/360 Bond Basis (ISDA 2006 Section 4.16(f))
- 30E/360 (Eurobond Basis, ISDA 2006 Section 4.16(g))
- ACT/360
- ACT/365F (Actual/365 Fixed)
- ACT/ACT ISDA (ISDA 2006 Section 4.16(b))
- ACT/ACT ICMA (ICMA Rule 251 / ISDA 2006 Section 4.16(c), regular and stub periods)
"""

from __future__ import annotations

import calendar as std_calendar
from datetime import date
from decimal import Decimal
from enum import Enum

from bondengine.errors import ValidationError


class DayCountConvention(str, Enum):
    """Supported bond day-count conventions."""

    THIRTY_360_BOND_BASIS = "30/360 Bond Basis"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"

    @classmethod
    def parse(cls, value: str) -> DayCountConvention:
        normalized = " ".join(value.strip().upper().split())
        aliases = {
            "30/360": cls.THIRTY_360_BOND_BASIS,
            "30/360 BOND BASIS": cls.THIRTY_360_BOND_BASIS,
            "30/360 ISDA": cls.THIRTY_360_BOND_BASIS,
            "30E/360": cls.THIRTY_E_360,
            "30E/360 EUROBOND": cls.THIRTY_E_360,
            "EUROBOND BASIS": cls.THIRTY_E_360,
            "ACT/360": cls.ACT_360,
            "ACTUAL/360": cls.ACT_360,
            "ACT/365F": cls.ACT_365F,
            "ACT/365 FIXED": cls.ACT_365F,
            "ACTUAL/365F": cls.ACT_365F,
            "ACTUAL/365 FIXED": cls.ACT_365F,
            "ACT/ACT ISDA": cls.ACT_ACT_ISDA,
            "ACTUAL/ACTUAL ISDA": cls.ACT_ACT_ISDA,
            "ACT/ACT ICMA": cls.ACT_ACT_ICMA,
            "ACTUAL/ACTUAL ICMA": cls.ACT_ACT_ICMA,
        }
        if normalized not in aliases:
            raise ValidationError(f"Unsupported day-count convention: {value!r}")
        return aliases[normalized]


def is_leap_year(year: int) -> bool:
    """Return True if `year` is a Gregorian leap year."""
    return std_calendar.isleap(year)


def days_in_month(year: int, month: int) -> int:
    """Return number of days in the given calendar month."""
    return std_calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if `d` is the last calendar day of its month."""
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, months: int, eom_rule: bool = True) -> date:
    """Shift `d` by `months` (positive or negative), preserving EOM if enabled.

    When `eom_rule` is True and `d` is the last day of its month, the target
    date is pinned to the last day of the target month. Otherwise the day is
    clamped to the target month's length.
    """
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year, zero_based_month = divmod(total_months, 12)
    target_month = zero_based_month + 1
    if target_year < 1 or target_year > 9999:
        raise ValidationError(f"Date shift out of Gregorian range: year={target_year}")

    max_day = days_in_month(target_year, target_month)
    if eom_rule and is_end_of_month(d):
        target_day = max_day
    else:
        target_day = min(d.day, max_day)
    return date(target_year, target_month, target_day)


def _thirty_360_days(d1: int, m1: int, y1: int, d2: int, m2: int, y2: int) -> int:
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def _icma_notional_subperiods(
    ref_start: date,
    ref_end: date,
    frequency: int,
    stub_direction: str,
    eom_rule: bool,
) -> list[tuple[date, date, date, date]]:
    """Build ICMA Rule 251 notional regular sub-periods for a coupon period.

    Each returned tuple is:
      (clip_start, clip_end, notional_start, notional_end)
    where [clip_start, clip_end] partitions [ref_start, ref_end] and
    [notional_start, notional_end] is the exact 1/frequency-year notional period
    providing the denominator f * days(notional_start, notional_end).
    """
    step_months = 12 // frequency
    # Regular period check: stepping backward from ref_end (or forward from ref_start)
    # lands exactly on the other boundary.
    if stub_direction in {"backward", "first", "short_first", "long_first", "regular"}:
        if add_months(ref_end, -step_months, eom_rule=eom_rule) == ref_start:
            return [(ref_start, ref_end, ref_start, ref_end)]

        # Step backward from ref_end in k * (12/f)-month increments to avoid
        # clamping drift on month-ends when eom_rule is False.
        subperiods: list[tuple[date, date, date, date]] = []
        cur_end = ref_end
        k = 1
        while cur_end > ref_start:
            notional_start = add_months(ref_end, -k * step_months, eom_rule=eom_rule)
            clip_start = max(ref_start, notional_start)
            subperiods.append((clip_start, cur_end, notional_start, cur_end))
            cur_end = notional_start
            k += 1
        subperiods.reverse()
        return subperiods

    if stub_direction in {"forward", "last", "short_last", "long_last"}:
        if add_months(ref_start, step_months, eom_rule=eom_rule) == ref_end:
            return [(ref_start, ref_end, ref_start, ref_end)]

        subperiods = []
        cur_start = ref_start
        k = 1
        while cur_start < ref_end:
            notional_end = add_months(ref_start, k * step_months, eom_rule=eom_rule)
            clip_end = min(ref_end, notional_end)
            subperiods.append((cur_start, clip_end, cur_start, notional_end))
            cur_start = notional_end
            k += 1
        return subperiods

    raise ValidationError(f"Invalid ICMA stub_direction: {stub_direction!r}")


def year_fraction_decimal(
    start: date,
    end: date,
    convention: DayCountConvention,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
    stub_direction: str = "backward",
    eom_rule: bool = True,
) -> Decimal:
    """Compute exact Decimal year fraction between `start` and `end` (start <= end).

    For ACT/ACT ICMA, `ref_start`, `ref_end`, and `frequency` (1, 2, 4, or 12)
    must be supplied. Stub periods (short/long first or last) are handled via
    ICMA Rule 251 notional regular periods.
    """
    if end < start:
        raise ValidationError(f"End date {end} precedes start date {start}")
    if end == start:
        return Decimal("0")

    if convention == DayCountConvention.THIRTY_360_BOND_BASIS:
        d1, m1, y1 = start.day, start.month, start.year
        d2, m2, y2 = end.day, end.month, end.year
        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 == 30:
            d2 = 30
        days = _thirty_360_days(d1, m1, y1, d2, m2, y2)
        return Decimal(days) / Decimal(360)

    if convention == DayCountConvention.THIRTY_E_360:
        d1, m1, y1 = start.day, start.month, start.year
        d2, m2, y2 = end.day, end.month, end.year
        if d1 == 31:
            d1 = 30
        if d2 == 31:
            d2 = 30
        days = _thirty_360_days(d1, m1, y1, d2, m2, y2)
        return Decimal(days) / Decimal(360)

    if convention == DayCountConvention.ACT_360:
        return Decimal((end - start).days) / Decimal(360)

    if convention == DayCountConvention.ACT_365F:
        return Decimal((end - start).days) / Decimal(365)

    if convention == DayCountConvention.ACT_ACT_ISDA:
        total = Decimal("0")
        for year in range(start.year, end.year + 1):
            year_start = max(start, date(year, 1, 1))
            year_end = min(end, date(year + 1, 1, 1))
            if year_end > year_start:
                denom = 366 if is_leap_year(year) else 365
                total += Decimal((year_end - year_start).days) / Decimal(denom)
        return total

    if convention == DayCountConvention.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or frequency is None:
            raise ValidationError(
                "ACT/ACT ICMA requires ref_start, ref_end, and frequency"
            )
        if frequency not in {1, 2, 4, 12}:
            raise ValidationError(f"Unsupported coupon frequency for ICMA: {frequency}")
        if ref_end <= ref_start:
            raise ValidationError(
                f"ICMA ref_end {ref_end} must be strictly after ref_start {ref_start}"
            )
        if start < ref_start or end > ref_end:
            raise ValidationError(
                f"Interval [{start}, {end}] must lie within ICMA reference period [{ref_start}, {ref_end}]"
            )

        subperiods = _icma_notional_subperiods(
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=frequency,
            stub_direction=stub_direction,
            eom_rule=eom_rule,
        )
        total = Decimal("0")
        for clip_start, clip_end, notional_start, notional_end in subperiods:
            overlap_start = max(start, clip_start)
            overlap_end = min(end, clip_end)
            if overlap_end > overlap_start:
                num = Decimal((overlap_end - overlap_start).days)
                den = Decimal(frequency) * Decimal((notional_end - notional_start).days)
                total += num / den
        return total

    raise ValidationError(f"Unsupported day-count convention: {convention!r}")


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
    stub_direction: str = "backward",
    eom_rule: bool = True,
) -> float:
    """Float64 wrapper for day-count year fraction."""
    return float(
        year_fraction_decimal(
            start,
            end,
            convention,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=frequency,
            stub_direction=stub_direction,
            eom_rule=eom_rule,
        )
    )
