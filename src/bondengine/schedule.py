"""Cash-flow schedule generation for fixed-rate, zero-coupon, and amortizing bonds."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_UP

from bondengine.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.daycount import (
    DayCountConvention,
    add_months,
    year_fraction_decimal,
)
from bondengine.errors import ValidationError
from bondengine.instruments import (
    AmortizingBond,
    Bond,
    CallableBond,
    FixedRateBond,
    StubType,
    ZeroCouponBond,
)

PRINCIPAL_QUANT = Decimal("0.00000001")


@dataclass(frozen=True)
class CashFlowPeriod:
    """Single accrual and payment period in a bond's cash-flow schedule."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    year_fraction: Decimal
    beginning_principal: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_cash_flow: Decimal
    is_stub: bool
    stub_kind: str | None


@dataclass(frozen=True)
class CashFlowSchedule:
    """Complete deterministic schedule of cash flows for a bond."""

    bond_id: str
    periods: tuple[CashFlowPeriod, ...]

    @property
    def total_principal(self) -> Decimal:
        return sum((p.principal_amount for p in self.periods), Decimal("0"))

    @property
    def total_coupons(self) -> Decimal:
        return sum((p.coupon_amount for p in self.periods), Decimal("0"))


def compute_settlement_date(
    trade_date: date,
    settlement_lag: int,
    calendar: HolidayCalendar,
) -> date:
    """Compute settlement date from trade date and business-day lag (T+k)."""
    if settlement_lag == 0:
        return trade_date
    return calendar.add_business_days(trade_date, settlement_lag)


def _generate_backward_grid(
    start_bound: date,
    end_anchor: date,
    step_months: int,
    eom_rule: bool,
) -> tuple[list[date], bool]:
    """Step backward from `end_anchor` in `k * step_months` until <= `start_bound`.

    Returns (dates_strictly_between_and_including_end, landed_exactly_on_start_bound).
    """
    interior: list[date] = [end_anchor]
    k = 1
    while True:
        prev = add_months(end_anchor, -k * step_months, eom_rule=eom_rule)
        if prev == start_bound:
            interior.reverse()
            return [start_bound, *interior], True
        if prev < start_bound:
            interior.reverse()
            return [start_bound, *interior], False
        interior.append(prev)
        k += 1


def _generate_forward_grid(
    start_anchor: date,
    end_bound: date,
    step_months: int,
    eom_rule: bool,
) -> tuple[list[date], bool]:
    """Step forward from `start_anchor` in `k * step_months` until >= `end_bound`."""
    dates: list[date] = [start_anchor]
    k = 1
    while True:
        nxt = add_months(start_anchor, k * step_months, eom_rule=eom_rule)
        if nxt == end_bound:
            dates.append(end_bound)
            return dates, True
        if nxt > end_bound:
            dates.append(end_bound)
            return dates, False
        dates.append(nxt)
        k += 1


def _build_unadjusted_dates(bond: FixedRateBond | AmortizingBond | CallableBond) -> list[tuple[date, date, str | None]]:
    """Build list of (accrual_start, accrual_end, stub_kind) periods."""
    step_months = 12 // int(bond.frequency)
    issue = bond.issue_date
    maturity = bond.maturity_date
    eom = bond.eom_rule
    first_cpn = bond.first_coupon_date
    penult_cpn = bond.penultimate_coupon_date

    if first_cpn is not None and penult_cpn is not None:
        grid, exact = _generate_backward_grid(first_cpn, penult_cpn, step_months, eom)
        if not exact:
            raise ValidationError(
                f"penultimate_coupon_date ({penult_cpn}) is not an integer number of "
                f"{step_months}-month periods after first_coupon_date ({first_cpn})"
            )
        dates = [issue, *grid, maturity]
        return _classify_explicit_stubs(dates, step_months, eom, has_first=True, has_last=True)

    if first_cpn is not None:
        grid, exact = _generate_backward_grid(first_cpn, maturity, step_months, eom)
        if not exact:
            raise ValidationError(
                f"maturity_date ({maturity}) is not an integer number of "
                f"{step_months}-month periods after first_coupon_date ({first_cpn})"
            )
        dates = [issue, *grid]
        return _classify_explicit_stubs(dates, step_months, eom, has_first=True, has_last=False)

    if penult_cpn is not None:
        grid, exact = _generate_backward_grid(issue, penult_cpn, step_months, eom)
        if not exact and bond.stub_type == StubType.LONG_FIRST and len(grid) >= 3:
            grid = [grid[0], *grid[2:]]
        dates = [*grid, maturity]
        has_first = not exact
        return _classify_explicit_stubs(dates, step_months, eom, has_first=has_first, has_last=True)

    # Purely implicit schedule from (issue_date, maturity_date, stub_type)
    if bond.stub_type in {StubType.SHORT_FIRST, StubType.LONG_FIRST}:
        dates, exact = _generate_backward_grid(issue, maturity, step_months, eom)
        if exact:
            return [(dates[i], dates[i + 1], None) for i in range(len(dates) - 1)]
        if bond.stub_type == StubType.LONG_FIRST and len(dates) >= 3:
            dates = [dates[0], *dates[2:]]
            first_kind = "long_first"
        else:
            expected_start = add_months(dates[1], -step_months, eom_rule=eom)
            first_kind = "short_first" if issue > expected_start else "long_first"
        periods: list[tuple[date, date, str | None]] = [(dates[0], dates[1], first_kind)]
        for i in range(1, len(dates) - 1):
            periods.append((dates[i], dates[i + 1], None))
        return periods

    # SHORT_LAST or LONG_LAST
    dates, exact = _generate_forward_grid(issue, maturity, step_months, eom)
    if exact:
        return [(dates[i], dates[i + 1], None) for i in range(len(dates) - 1)]
    if bond.stub_type == StubType.LONG_LAST and len(dates) >= 3:
        dates = [*dates[:-2], dates[-1]]
        last_kind = "long_last"
    else:
        expected_end = add_months(dates[-2], step_months, eom_rule=eom)
        last_kind = "short_last" if maturity < expected_end else "long_last"
    periods = [(dates[i], dates[i + 1], None) for i in range(len(dates) - 2)]
    periods.append((dates[-2], dates[-1], last_kind))
    return periods


def _classify_explicit_stubs(
    dates: list[date],
    step_months: int,
    eom: bool,
    *,
    has_first: bool,
    has_last: bool,
) -> list[tuple[date, date, str | None]]:
    periods: list[tuple[date, date, str | None]] = []
    n = len(dates) - 1
    for i in range(n):
        s, e = dates[i], dates[i + 1]
        stub_kind: str | None = None
        if i == 0 and has_first:
            reg_start = add_months(e, -step_months, eom_rule=eom)
            if s > reg_start:
                stub_kind = "short_first"
            elif s < reg_start:
                stub_kind = "long_first"
        elif i == n - 1 and has_last:
            reg_end = add_months(s, step_months, eom_rule=eom)
            if e < reg_end:
                stub_kind = "short_last"
            elif e > reg_end:
                stub_kind = "long_last"
        periods.append((s, e, stub_kind))
    return periods


def equal_principal_repayments(face_value: Decimal, num_periods: int) -> tuple[Decimal, ...]:
    """Split `face_value` into `num_periods` equal Decimal repayments.

    Any rounding remainder is placed in the final period so the sum equals
    `face_value` exactly.
    """
    if num_periods <= 0:
        raise ValidationError(f"num_periods must be positive, got {num_periods}")
    if num_periods == 1:
        return (face_value,)
    base = (face_value / Decimal(num_periods)).quantize(PRINCIPAL_QUANT, rounding=ROUND_HALF_UP)
    head = [base] * (num_periods - 1)
    remainder = face_value - base * Decimal(num_periods - 1)
    return tuple([*head, remainder])


def generate_schedule(
    bond: Bond,
    calendar: HolidayCalendar | None = None,
) -> CashFlowSchedule:
    """Generate the full deterministic CashFlowSchedule for a bond."""
    cal = calendar if calendar is not None else HolidayCalendar()

    if isinstance(bond, ZeroCouponBond):
        pay_date = cal.adjust(bond.maturity_date, bond.business_day_convention)
        yf = year_fraction_decimal(
            bond.issue_date,
            bond.maturity_date,
            bond.day_count,
            ref_start=bond.issue_date,
            ref_end=bond.maturity_date,
            frequency=int(bond.frequency),
            eom_rule=bond.eom_rule,
        )
        period = CashFlowPeriod(
            period_index=0,
            accrual_start=bond.issue_date,
            accrual_end=bond.maturity_date,
            payment_date=pay_date,
            year_fraction=yf,
            beginning_principal=bond.face_value,
            coupon_amount=Decimal("0"),
            principal_amount=bond.face_value,
            total_cash_flow=bond.face_value,
            is_stub=False,
            stub_kind=None,
        )
        return CashFlowSchedule(bond_id=bond.bond_id, periods=(period,))

    raw_periods = _build_unadjusted_dates(bond)
    num_periods = len(raw_periods)

    if isinstance(bond, AmortizingBond):
        if bond.principal_repayments is None:
            principals = equal_principal_repayments(bond.face_value, num_periods)
        else:
            if len(bond.principal_repayments) != num_periods:
                raise ValidationError(
                    f"principal_repayments length ({len(bond.principal_repayments)}) "
                    f"must match schedule periods ({num_periods})"
                )
            principals = bond.principal_repayments
    else:
        principals = tuple([Decimal("0")] * (num_periods - 1) + [bond.face_value])

    periods: list[CashFlowPeriod] = []
    outstanding = bond.face_value
    for idx, (acc_start, acc_end, stub_kind) in enumerate(raw_periods):
        pay_date = cal.adjust(acc_end, bond.business_day_convention)
        stub_dir = stub_kind if stub_kind is not None else "backward"
        yf = year_fraction_decimal(
            acc_start,
            acc_end,
            bond.day_count,
            ref_start=acc_start,
            ref_end=acc_end,
            frequency=int(bond.frequency),
            stub_direction=stub_dir,
            eom_rule=bond.eom_rule,
        )
        coupon_amt = outstanding * bond.coupon_rate * yf
        principal_amt = principals[idx]
        total_cf = coupon_amt + principal_amt

        periods.append(
            CashFlowPeriod(
                period_index=idx,
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=pay_date,
                year_fraction=yf,
                beginning_principal=outstanding,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_cash_flow=total_cf,
                is_stub=stub_kind is not None,
                stub_kind=stub_kind,
            )
        )
        outstanding -= principal_amt

    return CashFlowSchedule(bond_id=bond.bond_id, periods=tuple(periods))
