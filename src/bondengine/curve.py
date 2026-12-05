"""Zero-coupon yield curve loading, validation, interpolation, and Z-spread solver.

Curve Conventions
-----------------
- Interpolation: linear interpolation on zero rates across sorted positive tenors.
- Extrapolation: flat extrapolation outside `[min_tenor, max_tenor]`.
- Compounding: continuous by default (`DF(t) = exp(-(r(t) + z) * t)`), with optional
  periodic compounding (`annual`, `semi_annual`, `quarterly`, `monthly`).
- Day count for curve time `t`: `ACT/365F` by default from `settlement_date` to
  each cash-flow `payment_date`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
import math
from pathlib import Path

from bondengine.calendar import HolidayCalendar
from bondengine.daycount import DayCountConvention, year_fraction
from bondengine.errors import ConvergenceError, MarketDataError, ValidationError
from bondengine.instruments import Bond
from bondengine.pricing import accrued_interest_float, _validate_settlement
from bondengine.schedule import CashFlowSchedule, generate_schedule

DEFAULT_MIN_RATE = -0.20
DEFAULT_MAX_RATE = 1.00


@dataclass(frozen=True)
class ZeroCurve:
    """Validated zero-rate curve with linear interpolation and flat extrapolation."""

    curve_date: date
    tenors: tuple[float, ...]
    rates: tuple[float, ...]
    compounding: str = "continuous"
    day_count: DayCountConvention = DayCountConvention.ACT_365F
    min_rate: float = DEFAULT_MIN_RATE
    max_rate: float = DEFAULT_MAX_RATE

    def __post_init__(self) -> None:
        if len(self.tenors) == 0:
            raise MarketDataError("ZeroCurve cannot be empty")
        if len(self.tenors) != len(self.rates):
            raise MarketDataError(
                f"Curve tenors ({len(self.tenors)}) and rates ({len(self.rates)}) length mismatch"
            )
        comp = self.compounding.strip().lower().replace("-", "_")
        if comp not in {"continuous", "annual", "semi_annual", "quarterly", "monthly"}:
            raise MarketDataError(f"Unsupported curve compounding: {self.compounding!r}")
        object.__setattr__(self, "compounding", comp)

        prev_t = -1.0
        for i, (t, r) in enumerate(zip(self.tenors, self.rates)):
            if not math.isfinite(t) or t <= 0.0:
                raise MarketDataError(f"Curve tenor[{i}] must be finite and > 0, got {t!r}")
            if i > 0 and t <= prev_t:
                raise MarketDataError(
                    f"Curve tenors must be strictly increasing without duplicates "
                    f"(tenor[{i-1}]={prev_t}, tenor[{i}]={t})"
                )
            if not math.isfinite(r):
                raise MarketDataError(f"Curve rate[{i}] must be finite, got {r!r}")
            if r < self.min_rate or r > self.max_rate:
                raise MarketDataError(
                    f"Curve rate[{i}]={r} outside sane bounds [{self.min_rate}, {self.max_rate}]"
                )
            prev_t = t

    def validate_freshness(self, valuation_date: date, max_stale_days: int = 7) -> None:
        """Reject future or stale curves relative to `valuation_date`."""
        if max_stale_days < 0:
            raise ValidationError(f"max_stale_days cannot be negative, got {max_stale_days}")
        if self.curve_date > valuation_date:
            raise MarketDataError(
                f"Curve date ({self.curve_date}) is in the future relative to valuation_date ({valuation_date})"
            )
        age_days = (valuation_date - self.curve_date).days
        if age_days > max_stale_days:
            raise MarketDataError(
                f"Curve date ({self.curve_date}) is stale by {age_days} days "
                f"(limit={max_stale_days} days) for valuation_date ({valuation_date})"
            )

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        valuation_date: date | None = None,
        max_stale_days: int = 7,
        curve_date: date | None = None,
        compounding: str = "continuous",
    ) -> ZeroCurve:
        """Load and validate a zero curve CSV (`tenor_years,zero_rate[,curve_date]`)."""
        file_path = Path(path)
        if not file_path.exists() or not file_path.is_file():
            raise MarketDataError(f"Curve file not found: {file_path}")

        with file_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise MarketDataError(f"Curve file {file_path} is empty")
            cols = {c.strip().lower(): c for c in reader.fieldnames}
            tenor_col = cols.get("tenor_years") or cols.get("tenor")
            rate_col = cols.get("zero_rate") or cols.get("rate")
            date_col = cols.get("curve_date") or cols.get("date")
            if tenor_col is None or rate_col is None:
                raise MarketDataError(
                    f"Curve file {file_path} must contain tenor_years and zero_rate columns"
                )

            tenors: list[float] = []
            rates: list[float] = []
            detected_date: date | None = curve_date
            for row_num, row in enumerate(reader, start=2):
                try:
                    t_val = float(row[tenor_col].strip())
                    r_val = float(row[rate_col].strip())
                except (KeyError, ValueError, AttributeError) as exc:
                    raise MarketDataError(
                        f"Invalid numeric curve entry at {file_path}:{row_num}"
                    ) from exc
                if date_col is not None and row.get(date_col, "").strip():
                    try:
                        row_d = date.fromisoformat(row[date_col].strip())
                    except ValueError as exc:
                        raise MarketDataError(
                            f"Invalid curve_date at {file_path}:{row_num}"
                        ) from exc
                    if detected_date is None:
                        detected_date = row_d
                    elif detected_date != row_d:
                        raise MarketDataError(
                            f"Inconsistent curve_date in {file_path}: {detected_date} vs {row_d}"
                        )
                tenors.append(t_val)
                rates.append(r_val)

        if detected_date is None:
            if valuation_date is None:
                raise MarketDataError(
                    f"Curve file {file_path} has no curve_date column and no curve_date was supplied"
                )
            detected_date = valuation_date

        curve = cls(
            curve_date=detected_date,
            tenors=tuple(tenors),
            rates=tuple(rates),
            compounding=compounding,
        )
        if valuation_date is not None:
            curve.validate_freshness(valuation_date, max_stale_days=max_stale_days)
        return curve

    def zero_rate(self, tenor_years: float) -> float:
        """Evaluate zero rate using linear interpolation and flat extrapolation."""
        if not math.isfinite(tenor_years) or tenor_years < 0.0:
            raise ValidationError(f"tenor_years must be finite and >= 0, got {tenor_years!r}")
        if tenor_years <= self.tenors[0]:
            return self.rates[0]
        if tenor_years >= self.tenors[-1]:
            return self.rates[-1]

        for i in range(len(self.tenors) - 1):
            t0, t1 = self.tenors[i], self.tenors[i + 1]
            if t0 <= tenor_years <= t1:
                w = (tenor_years - t0) / (t1 - t0)
                return self.rates[i] + w * (self.rates[i + 1] - self.rates[i])
        return self.rates[-1]

    def _comp_freq(self) -> float | None:
        mapping = {
            "continuous": None,
            "annual": 1.0,
            "semi_annual": 2.0,
            "quarterly": 4.0,
            "monthly": 12.0,
        }
        return mapping[self.compounding]

    def discount_factor(self, tenor_years: float, spread: float = 0.0) -> float:
        """Discount factor at `tenor_years` with additive spread `spread`."""
        r = self.zero_rate(tenor_years) + spread
        freq = self._comp_freq()
        if freq is None:
            return math.exp(-r * tenor_years)
        base = 1.0 + r / freq
        if base <= 0.0:
            raise ValidationError(
                f"Rate+spread ({r}) violates periodic compounding domain (1 + r/{freq} <= 0)"
            )
        return math.pow(base, -freq * tenor_years)


def _curve_cash_flows(
    bond: Bond,
    settlement_date: date,
    curve: ZeroCurve,
    schedule: CashFlowSchedule | None = None,
    calendar: HolidayCalendar | None = None,
) -> tuple[list[float], list[float], list[float], float]:
    sched = schedule if schedule is not None else generate_schedule(bond, calendar)
    future_periods = _validate_settlement(bond, sched, settlement_date)
    accrued = accrued_interest_float(bond, settlement_date, sched, calendar)

    cfs: list[float] = []
    tenors: list[float] = []
    base_rates: list[float] = []
    for p in future_periods:
        t = year_fraction(settlement_date, p.payment_date, curve.day_count)
        cfs.append(float(p.total_cash_flow))
        tenors.append(t)
        base_rates.append(curve.zero_rate(t))
    return cfs, tenors, base_rates, accrued


def _eval_curve_dirty_and_deriv(
    cfs: list[float],
    tenors: list[float],
    base_rates: list[float],
    compounding: str,
    spread: float,
) -> tuple[float, float]:
    freq_map = {
        "continuous": None,
        "annual": 1.0,
        "semi_annual": 2.0,
        "quarterly": 4.0,
        "monthly": 12.0,
    }
    freq = freq_map[compounding]
    dirty = 0.0
    dp_dz = 0.0
    if freq is None:
        for cf, t, r in zip(cfs, tenors, base_rates):
            df = math.exp(-(r + spread) * t)
            dirty += cf * df
            dp_dz -= t * cf * df
    else:
        for cf, t, r in zip(cfs, tenors, base_rates):
            base = 1.0 + (r + spread) / freq
            if base <= 0.0:
                raise ValidationError(
                    f"Spread {spread} violates periodic compounding domain at r={r}"
                )
            df = math.pow(base, -freq * t)
            dirty += cf * df
            dp_dz -= t * cf * df / base
    return dirty, dp_dz


def price_from_curve(
    bond: Bond,
    settlement_date: date,
    curve: ZeroCurve,
    *,
    spread: float = 0.0,
    schedule: CashFlowSchedule | None = None,
    calendar: HolidayCalendar | None = None,
) -> tuple[float, float, float]:
    """Return (dirty_price, clean_price, accrued_interest) from zero curve + spread."""
    if not math.isfinite(spread):
        raise ValidationError(f"spread must be finite, got {spread!r}")
    cfs, tenors, base_rates, accrued = _curve_cash_flows(
        bond, settlement_date, curve, schedule, calendar
    )
    dirty, _ = _eval_curve_dirty_and_deriv(cfs, tenors, base_rates, curve.compounding, spread)
    return dirty, dirty - accrued, accrued


def solve_z_spread(
    bond: Bond,
    settlement_date: date,
    curve: ZeroCurve,
    target_price: float,
    *,
    is_clean: bool = True,
    schedule: CashFlowSchedule | None = None,
    calendar: HolidayCalendar | None = None,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> float:
    """Solve constant Z-spread over `curve` matching `target_price`."""
    if not math.isfinite(target_price):
        raise ValidationError(f"target_price must be finite, got {target_price!r}")
    cfs, tenors, base_rates, accrued = _curve_cash_flows(
        bond, settlement_date, curve, schedule, calendar
    )
    dirty_target = target_price + accrued if is_clean else target_price
    if dirty_target <= 0.0:
        raise ValidationError(f"Target dirty price must be positive, got {dirty_target}")

    freq = curve._comp_freq()
    min_rate = min(base_rates)
    min_z = -10.0 if freq is None else (-freq - min_rate) + 1e-9

    z_low = max(min_z + 1e-6, -0.5)
    z_high = 0.5

    for _ in range(80):
        try:
            p_low, _ = _eval_curve_dirty_and_deriv(
                cfs, tenors, base_rates, curve.compounding, z_low
            )
        except ValidationError:
            z_low = 0.5 * (z_low + min_z)
            continue
        if p_low >= dirty_target:
            break
        if freq is None:
            z_low = z_low * 2.0 - 0.5
        else:
            z_low = 0.5 * (z_low + min_z)
    else:
        raise ConvergenceError(
            f"Unable to bracket lower Z-spread for target dirty price {dirty_target}"
        )

    for _ in range(80):
        p_high, _ = _eval_curve_dirty_and_deriv(
            cfs, tenors, base_rates, curve.compounding, z_high
        )
        if p_high <= dirty_target:
            break
        z_high = max(0.5, z_high * 2.0)
        if z_high > 1e6:
            raise ConvergenceError(
                f"Unable to bracket upper Z-spread for target dirty price {dirty_target}"
            )
    else:
        raise ConvergenceError(
            f"Unable to bracket upper Z-spread for target dirty price {dirty_target}"
        )

    z = 0.0
    if not (z_low < z < z_high):
        z = 0.5 * (z_low + z_high)

    price_scale = max(1.0, dirty_target)
    for _ in range(max_iter):
        p_val, dp_dz = _eval_curve_dirty_and_deriv(
            cfs, tenors, base_rates, curve.compounding, z
        )
        err = p_val - dirty_target
        if abs(err) <= tol * price_scale or abs(z_high - z_low) <= tol:
            return z

        if err > 0.0:
            z_low = z
        else:
            z_high = z

        if abs(dp_dz) > 1e-18:
            z_newton = z - err / dp_dz
            if z_low < z_newton < z_high:
                z = z_newton
                continue

        z = 0.5 * (z_low + z_high)

    raise ConvergenceError(
        f"Z-spread solver failed to converge in {max_iter} iterations for bond {bond.bond_id}"
    )
