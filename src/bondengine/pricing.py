"""Bond pricing (Decimal reference path + float64 fast path) and YTM solver.

Rounding & Precision Policy
---------------------------
- Reference Decimal path runs arithmetic inside a local 28-digit Decimal context
  (`ROUND_HALF_EVEN`).
- `dirty_price` and `accrued_interest` are quantized to 8 decimal places
  (`0.00000001`) using `ROUND_HALF_EVEN`, and `clean_price` is defined as
  `dirty_price - accrued_interest` so `dirty == clean + accrued` holds exactly.
- Yield-to-maturity uses Street/ICMA periodic compounding at `bond.frequency`:
      P_dirty(y) = sum_j CF_j * (1 + y / f) ** (-t_j)
  solved via Newton-Raphson with automatic bracketed bisection fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import math

from bondengine.calendar import HolidayCalendar
from bondengine.daycount import DayCountConvention, year_fraction_decimal
from bondengine.errors import ConvergenceError, ValidationError
from bondengine.instruments import Bond, CallableBond, FixedRateBond, ZeroCouponBond, to_decimal
from bondengine.schedule import CashFlowPeriod, CashFlowSchedule, generate_schedule

DECIMAL_PREC = 28
PRICE_QUANT = Decimal("0.00000001")


@dataclass(frozen=True)
class DecimalPricingResult:
    """High-precision Decimal bond valuation output."""

    bond_id: str
    settlement_date: date
    accrued_interest: Decimal
    clean_price: Decimal
    dirty_price: Decimal
    yield_to_maturity: Decimal | None = None


@dataclass(frozen=True)
class FloatPricingResult:
    """Fast float64 bond valuation output."""

    bond_id: str
    settlement_date: date
    accrued_interest: float
    clean_price: float
    dirty_price: float
    yield_to_maturity: float | None = None


@dataclass(frozen=True)
class CashFlowTiming:
    """Precomputed future cash flows and compounding-period exponents from settlement."""

    cash_flows_dec: tuple[Decimal, ...]
    exponents_dec: tuple[Decimal, ...]
    cash_flows_f64: tuple[float, ...]
    exponents_f64: tuple[float, ...]
    frequency: int
    accrued_dec: Decimal
    accrued_f64: float


def _validate_settlement(
    bond: Bond,
    schedule: CashFlowSchedule,
    settlement_date: date,
) -> list[CashFlowPeriod]:
    if settlement_date < bond.issue_date:
        raise ValidationError(
            f"settlement_date ({settlement_date}) precedes issue_date ({bond.issue_date})"
        )
    if settlement_date >= bond.maturity_date:
        raise ValidationError(
            f"settlement_date ({settlement_date}) must be strictly before maturity_date ({bond.maturity_date})"
        )

    future_periods = [p for p in schedule.periods if p.payment_date > settlement_date]
    if not future_periods:
        raise ValidationError(
            f"No remaining cash flows after settlement_date ({settlement_date}) for bond {bond.bond_id}"
        )
    return future_periods


def accrued_interest_decimal(
    bond: Bond,
    settlement_date: date,
    schedule: CashFlowSchedule | None = None,
    calendar: HolidayCalendar | None = None,
) -> Decimal:
    """Compute exact Decimal accrued interest on `settlement_date`."""
    sched = schedule if schedule is not None else generate_schedule(bond, calendar)
    _validate_settlement(bond, sched, settlement_date)

    if isinstance(bond, ZeroCouponBond) or bond.coupon_rate == Decimal("0"):
        return Decimal("0")

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        for period in sched.periods:
            if period.accrual_start <= settlement_date < period.accrual_end:
                if settlement_date == period.accrual_start:
                    return Decimal("0")
                stub_dir = period.stub_kind if period.stub_kind is not None else "backward"
                yf = year_fraction_decimal(
                    period.accrual_start,
                    settlement_date,
                    bond.day_count,
                    ref_start=period.accrual_start,
                    ref_end=period.accrual_end,
                    frequency=int(bond.frequency),
                    stub_direction=stub_dir,
                    eom_rule=bond.eom_rule,
                )
                return period.beginning_principal * bond.coupon_rate * yf
    return Decimal("0")


def accrued_interest_float(
    bond: Bond,
    settlement_date: date,
    schedule: CashFlowSchedule | None = None,
    calendar: HolidayCalendar | None = None,
) -> float:
    """Compute float64 accrued interest on `settlement_date`."""
    return float(accrued_interest_decimal(bond, settlement_date, schedule, calendar))


def build_cash_flow_timing(
    bond: Bond,
    settlement_date: date,
    schedule: CashFlowSchedule | None = None,
    calendar: HolidayCalendar | None = None,
) -> CashFlowTiming:
    """Extract future cash flows and fractional compounding exponents from settlement."""
    sched = schedule if schedule is not None else generate_schedule(bond, calendar)
    future_periods = _validate_settlement(bond, sched, settlement_date)
    freq = int(bond.frequency)
    accrued_dec = accrued_interest_decimal(bond, settlement_date, sched, calendar)

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        exponents_dec: list[Decimal] = []
        cash_flows_dec: list[Decimal] = []

        if isinstance(bond, ZeroCouponBond):
            rem_yf = year_fraction_decimal(
                settlement_date,
                bond.maturity_date,
                bond.day_count,
                ref_start=bond.issue_date,
                ref_end=bond.maturity_date,
                frequency=freq,
                eom_rule=bond.eom_rule,
            )
            exponents_dec.append(Decimal(freq) * rem_yf)
            cash_flows_dec.append(future_periods[0].total_cash_flow)
        else:
            cumulative_years = Decimal("0")
            for idx, period in enumerate(future_periods):
                if idx == 0:
                    if settlement_date < period.accrual_end:
                        eff_start = max(settlement_date, period.accrual_start)
                        stub_dir = period.stub_kind if period.stub_kind is not None else "backward"
                        rem_yf = year_fraction_decimal(
                            eff_start,
                            period.accrual_end,
                            bond.day_count,
                            ref_start=period.accrual_start,
                            ref_end=period.accrual_end,
                            frequency=freq,
                            stub_direction=stub_dir,
                            eom_rule=bond.eom_rule,
                        )
                        cumulative_years += rem_yf
                    else:
                        # Settlement lies between unadjusted accrual_end and holiday-adjusted payment_date
                        rem_yf = year_fraction_decimal(
                            settlement_date,
                            period.payment_date,
                            DayCountConvention.ACT_365F,
                        )
                        cumulative_years += rem_yf
                else:
                    cumulative_years += period.year_fraction

                exponents_dec.append(Decimal(freq) * cumulative_years)
                cash_flows_dec.append(period.total_cash_flow)

    return CashFlowTiming(
        cash_flows_dec=tuple(cash_flows_dec),
        exponents_dec=tuple(exponents_dec),
        cash_flows_f64=tuple(float(cf) for cf in cash_flows_dec),
        exponents_f64=tuple(float(t) for t in exponents_dec),
        frequency=freq,
        accrued_dec=accrued_dec,
        accrued_f64=float(accrued_dec),
    )


def _eval_dirty_and_deriv_decimal(
    timing: CashFlowTiming,
    ytm: Decimal,
) -> tuple[Decimal, Decimal]:
    """Evaluate dirty price and dP/dy in 28-digit Decimal precision."""
    freq_dec = Decimal(timing.frequency)
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        base = Decimal("1") + ytm / freq_dec
        if base <= Decimal("0"):
            raise ValidationError(
                f"Yield {ytm} violates compounding domain (1 + y/{timing.frequency} <= 0)"
            )
        ln_base = base.ln()
        dirty = Decimal("0")
        dp_dy = Decimal("0")
        for cf, t in zip(timing.cash_flows_dec, timing.exponents_dec):
            df = (-t * ln_base).exp()
            dirty += cf * df
            dp_dy -= (t * cf * df) / (freq_dec * base)
        return dirty, dp_dy


def _eval_dirty_and_deriv_float(
    timing: CashFlowTiming,
    ytm: float,
) -> tuple[float, float]:
    """Evaluate dirty price and dP/dy in IEEE-754 float64."""
    freq = float(timing.frequency)
    base = 1.0 + ytm / freq
    if base <= 0.0:
        raise ValidationError(
            f"Yield {ytm} violates compounding domain (1 + y/{timing.frequency} <= 0)"
        )
    dirty = 0.0
    dp_dy = 0.0
    for cf, t in zip(timing.cash_flows_f64, timing.exponents_f64):
        df = math.pow(base, -t)
        dirty += cf * df
        dp_dy -= (t * cf * df) / (freq * base)
    return dirty, dp_dy


def price_from_yield_decimal(
    bond: Bond,
    settlement_date: date,
    ytm: Decimal | int | str,
    schedule: CashFlowSchedule | None = None,
    calendar: HolidayCalendar | None = None,
) -> DecimalPricingResult:
    """Compute Decimal reference dirty, accrued, and clean prices from yield."""
    ytm_dec = to_decimal(ytm, "ytm")
    timing = build_cash_flow_timing(bond, settlement_date, schedule, calendar)
    raw_dirty, _ = _eval_dirty_and_deriv_decimal(timing, ytm_dec)

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        dirty_q = raw_dirty.quantize(PRICE_QUANT, rounding=ROUND_HALF_EVEN)
        accrued_q = timing.accrued_dec.quantize(PRICE_QUANT, rounding=ROUND_HALF_EVEN)
        clean_q = dirty_q - accrued_q

    return DecimalPricingResult(
        bond_id=bond.bond_id,
        settlement_date=settlement_date,
        accrued_interest=accrued_q,
        clean_price=clean_q,
        dirty_price=dirty_q,
        yield_to_maturity=ytm_dec,
    )


def price_from_yield_float(
    bond: Bond,
    settlement_date: date,
    ytm: float,
    schedule: CashFlowSchedule | None = None,
    calendar: HolidayCalendar | None = None,
) -> FloatPricingResult:
    """Compute fast float64 dirty, accrued, and clean prices from yield."""
    if not math.isfinite(ytm):
        raise ValidationError(f"ytm must be finite, got {ytm!r}")
    timing = build_cash_flow_timing(bond, settlement_date, schedule, calendar)
    dirty, _ = _eval_dirty_and_deriv_float(timing, float(ytm))
    accrued = timing.accrued_f64
    clean = dirty - accrued
    return FloatPricingResult(
        bond_id=bond.bond_id,
        settlement_date=settlement_date,
        accrued_interest=accrued,
        clean_price=clean,
        dirty_price=dirty,
        yield_to_maturity=float(ytm),
    )


def yield_to_maturity_float(
    bond: Bond,
    settlement_date: date,
    target_price: float,
    *,
    is_clean: bool = True,
    schedule: CashFlowSchedule | None = None,
    calendar: HolidayCalendar | None = None,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> float:
    """Solve for yield to maturity in float64 using Newton with bisection fallback."""
    if not math.isfinite(target_price):
        raise ValidationError(f"target_price must be finite, got {target_price!r}")
    timing = build_cash_flow_timing(bond, settlement_date, schedule, calendar)
    dirty_target = target_price + timing.accrued_f64 if is_clean else target_price
    if dirty_target <= 0.0:
        raise ValidationError(
            f"Target dirty price must be strictly positive, got {dirty_target}"
        )

    freq = float(timing.frequency)
    min_y = -freq * (1.0 - 1e-9)
    y_low = max(min_y, -0.5 * freq)
    y_high = 1.0

    # Expand bracket so P(y_low) >= dirty_target >= P(y_high)
    for _ in range(80):
        p_low, _ = _eval_dirty_and_deriv_float(timing, y_low)
        if p_low >= dirty_target:
            break
        y_low = 0.5 * (y_low + min_y)
    else:
        raise ConvergenceError(
            f"Unable to bracket lower yield for target dirty price {dirty_target}"
        )

    for _ in range(80):
        p_high, _ = _eval_dirty_and_deriv_float(timing, y_high)
        if p_high <= dirty_target:
            break
        y_high = max(1.0, y_high * 2.0)
        if y_high > 1e8:
            raise ConvergenceError(
                f"Unable to bracket upper yield for target dirty price {dirty_target}"
            )
    else:
        raise ConvergenceError(
            f"Unable to bracket upper yield for target dirty price {dirty_target}"
        )

    # Initial guess clamped strictly inside bracket
    guess = float(bond.coupon_rate)
    if not (y_low < guess < y_high):
        guess = 0.5 * (y_low + y_high)

    y = guess
    price_scale = max(1.0, dirty_target)
    for _ in range(max_iter):
        p_val, dp_dy = _eval_dirty_and_deriv_float(timing, y)
        err = p_val - dirty_target
        if abs(err) <= tol * price_scale or abs(y_high - y_low) <= tol:
            return y

        # P(y) is strictly decreasing in y
        if err > 0.0:
            y_low = y
        else:
            y_high = y

        if abs(dp_dy) > 1e-18:
            y_newton = y - err / dp_dy
            if y_low < y_newton < y_high:
                y = y_newton
                continue

        y = 0.5 * (y_low + y_high)

    raise ConvergenceError(
        f"YTM solver failed to converge in {max_iter} iterations for bond {bond.bond_id}"
    )


def yield_to_maturity_decimal(
    bond: Bond,
    settlement_date: date,
    target_price: Decimal | int | str,
    *,
    is_clean: bool = True,
    schedule: CashFlowSchedule | None = None,
    calendar: HolidayCalendar | None = None,
    tol: Decimal = Decimal("1e-14"),
    max_iter: int = 100,
) -> Decimal:
    """Solve for yield to maturity in Decimal precision using Newton + bisection."""
    target_dec = to_decimal(target_price, "target_price")
    timing = build_cash_flow_timing(bond, settlement_date, schedule, calendar)

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        dirty_target = target_dec + timing.accrued_dec if is_clean else target_dec
        if dirty_target <= Decimal("0"):
            raise ValidationError(
                f"Target dirty price must be strictly positive, got {dirty_target}"
            )

        # Warm-start bracket from float solver when valid, with rigorous Decimal refinement
        freq_dec = Decimal(timing.frequency)
        min_y = -freq_dec * Decimal("0.999999999")
        y_low = max(min_y, Decimal("-0.5") * freq_dec)
        y_high = Decimal("1")

        for _ in range(80):
            p_low, _ = _eval_dirty_and_deriv_decimal(timing, y_low)
            if p_low >= dirty_target:
                break
            y_low = (y_low + min_y) / Decimal("2")
        else:
            raise ConvergenceError(
                f"Unable to bracket lower yield for target dirty price {dirty_target}"
            )

        for _ in range(80):
            p_high, _ = _eval_dirty_and_deriv_decimal(timing, y_high)
            if p_high <= dirty_target:
                break
            y_high = max(Decimal("1"), y_high * Decimal("2"))
            if y_high > Decimal("1e8"):
                raise ConvergenceError(
                    f"Unable to bracket upper yield for target dirty price {dirty_target}"
                )
        else:
            raise ConvergenceError(
                f"Unable to bracket upper yield for target dirty price {dirty_target}"
            )

        y = bond.coupon_rate
        if not (y_low < y < y_high):
            y = (y_low + y_high) / Decimal("2")

        price_scale = max(Decimal("1"), dirty_target)
        for _ in range(max_iter):
            p_val, dp_dy = _eval_dirty_and_deriv_decimal(timing, y)
            err = p_val - dirty_target
            if abs(err) <= tol * price_scale or abs(y_high - y_low) <= tol:
                return y

            if err > Decimal("0"):
                y_low = y
            else:
                y_high = y

            if abs(dp_dy) > Decimal("1e-24"):
                y_newton = y - err / dp_dy
                if y_low < y_newton < y_high:
                    y = y_newton
                    continue

            y = (y_low + y_high) / Decimal("2")

    raise ConvergenceError(
        f"Decimal YTM solver failed to converge in {max_iter} iterations for bond {bond.bond_id}"
    )


@dataclass(frozen=True)
class YieldToWorstResult:
    """Yield-to-maturity, per-call yields, and Yield-to-Worst workout summary."""

    bond_id: str
    settlement_date: date
    ytm: float
    call_yields: tuple[tuple[date, float], ...]
    yield_to_worst: float
    worst_workout_date: date
    worst_workout_label: str


def _build_call_workout_schedule(
    bond: CallableBond,
    call_date: date,
    call_price: Decimal,
    calendar: HolidayCalendar | None = None,
) -> CashFlowSchedule:
    """Truncate `bond`'s schedule at `call_date` with `call_price` redemption."""
    cal = calendar if calendar is not None else HolidayCalendar()
    full_sched = generate_schedule(bond, cal)
    periods: list[CashFlowPeriod] = []

    for period in full_sched.periods:
        if period.accrual_end < call_date:
            periods.append(
                CashFlowPeriod(
                    period_index=period.period_index,
                    accrual_start=period.accrual_start,
                    accrual_end=period.accrual_end,
                    payment_date=period.payment_date,
                    year_fraction=period.year_fraction,
                    beginning_principal=period.beginning_principal,
                    coupon_amount=period.coupon_amount,
                    principal_amount=Decimal("0"),
                    total_cash_flow=period.coupon_amount,
                    is_stub=period.is_stub,
                    stub_kind=period.stub_kind,
                )
            )
        elif period.accrual_end == call_date:
            periods.append(
                CashFlowPeriod(
                    period_index=period.period_index,
                    accrual_start=period.accrual_start,
                    accrual_end=period.accrual_end,
                    payment_date=period.payment_date,
                    year_fraction=period.year_fraction,
                    beginning_principal=period.beginning_principal,
                    coupon_amount=period.coupon_amount,
                    principal_amount=call_price,
                    total_cash_flow=period.coupon_amount + call_price,
                    is_stub=period.is_stub,
                    stub_kind=period.stub_kind,
                )
            )
            break
        else:
            # Call falls inside this coupon period: pay accrued coupon + call_price on call_date
            stub_dir = period.stub_kind if period.stub_kind is not None else "backward"
            yf = year_fraction_decimal(
                period.accrual_start,
                call_date,
                bond.day_count,
                ref_start=period.accrual_start,
                ref_end=period.accrual_end,
                frequency=int(bond.frequency),
                stub_direction=stub_dir,
                eom_rule=bond.eom_rule,
            )
            cpn = period.beginning_principal * bond.coupon_rate * yf
            pay_dt = cal.adjust(call_date, bond.business_day_convention)
            periods.append(
                CashFlowPeriod(
                    period_index=period.period_index,
                    accrual_start=period.accrual_start,
                    accrual_end=call_date,
                    payment_date=pay_dt,
                    year_fraction=yf,
                    beginning_principal=period.beginning_principal,
                    coupon_amount=cpn,
                    principal_amount=call_price,
                    total_cash_flow=cpn + call_price,
                    is_stub=True,
                    stub_kind="short_last",
                )
            )
            break

    return CashFlowSchedule(bond_id=bond.bond_id, periods=tuple(periods))


def yield_to_call(
    bond: CallableBond,
    settlement_date: date,
    target_price: float,
    call_date: date,
    call_price: Decimal,
    *,
    is_clean: bool = True,
    calendar: HolidayCalendar | None = None,
) -> float:
    """Compute yield-to-call for a specific future `(call_date, call_price)`."""
    if settlement_date >= call_date:
        raise ValidationError(
            f"settlement_date ({settlement_date}) must be strictly before call_date ({call_date})"
        )
    call_sched = _build_call_workout_schedule(bond, call_date, call_price, calendar)
    proxy = FixedRateBond(
        bond_id=bond.bond_id,
        face_value=bond.face_value,
        coupon_rate=bond.coupon_rate,
        issue_date=bond.issue_date,
        maturity_date=call_date,
        frequency=bond.frequency,
        day_count=bond.day_count,
        business_day_convention=bond.business_day_convention,
        eom_rule=bond.eom_rule,
        settlement_lag=bond.settlement_lag,
    )
    return yield_to_maturity_float(
        proxy,
        settlement_date,
        target_price,
        is_clean=is_clean,
        schedule=call_sched,
        calendar=calendar,
    )


def yield_to_worst(
    bond: CallableBond,
    settlement_date: date,
    target_price: float,
    *,
    is_clean: bool = True,
    calendar: HolidayCalendar | None = None,
) -> YieldToWorstResult:
    """Compute YTM, all active YTCs, and Yield-to-Worst = min(YTM, YTCs)."""
    ytm = yield_to_maturity_float(
        bond, settlement_date, target_price, is_clean=is_clean, calendar=calendar
    )
    best_y = ytm
    best_date = bond.maturity_date
    best_label = "maturity"

    call_yields: list[tuple[date, float]] = []
    for c_date, c_price in bond.call_schedule:
        if c_date <= settlement_date:
            continue
        ytc = yield_to_call(
            bond,
            settlement_date,
            target_price,
            c_date,
            c_price,
            is_clean=is_clean,
            calendar=calendar,
        )
        call_yields.append((c_date, ytc))
        if ytc < best_y:
            best_y = ytc
            best_date = c_date
            best_label = f"call@{c_date.isoformat()}"

    return YieldToWorstResult(
        bond_id=bond.bond_id,
        settlement_date=settlement_date,
        ytm=ytm,
        call_yields=tuple(call_yields),
        yield_to_worst=best_y,
        worst_workout_date=best_date,
        worst_workout_label=best_label,
    )
