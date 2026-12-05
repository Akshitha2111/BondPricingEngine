"""Analytic bond risk metrics (duration, convexity, DV01) and finite-difference checks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math

from bondengine.calendar import HolidayCalendar
from bondengine.errors import ValidationError
from bondengine.instruments import Bond
from bondengine.pricing import (
    CashFlowTiming,
    _eval_dirty_and_deriv_float,
    build_cash_flow_timing,
)
from bondengine.schedule import CashFlowSchedule


@dataclass(frozen=True)
class RiskMetrics:
    """Analytic fixed-income yield-sensitivity metrics (financial elasticity)."""

    bond_id: str
    settlement_date: date
    ytm: float
    dirty_price: float
    clean_price: float
    accrued_interest: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float


def compute_risk_metrics(
    bond: Bond,
    settlement_date: date,
    ytm: float,
    schedule: CashFlowSchedule | None = None,
    calendar: HolidayCalendar | None = None,
    *,
    timing: CashFlowTiming | None = None,
) -> RiskMetrics:
    """Compute analytic Macaulay duration, modified duration, convexity, and DV01."""
    if not math.isfinite(ytm):
        raise ValidationError(f"ytm must be finite, got {ytm!r}")
    t_info = (
        timing
        if timing is not None
        else build_cash_flow_timing(bond, settlement_date, schedule, calendar)
    )
    freq = float(t_info.frequency)
    base = 1.0 + ytm / freq
    if base <= 0.0:
        raise ValidationError(
            f"Yield {ytm} violates compounding domain (1 + y/{t_info.frequency} <= 0)"
        )

    dirty = 0.0
    weighted_time = 0.0
    convexity_sum = 0.0
    for cf, t in zip(t_info.cash_flows_f64, t_info.exponents_f64):
        pv = cf * math.pow(base, -t)
        tau = t / freq
        dirty += pv
        weighted_time += tau * pv
        convexity_sum += (t * (t + 1.0) / (freq * freq)) * pv

    if dirty <= 0.0:
        raise ValidationError(f"Non-positive dirty price ({dirty}) for bond {bond.bond_id}")

    mac_dur = weighted_time / dirty
    mod_dur = mac_dur / base
    convexity = convexity_sum / (dirty * base * base)
    dv01 = mod_dur * dirty * 1e-4

    return RiskMetrics(
        bond_id=bond.bond_id,
        settlement_date=settlement_date,
        ytm=ytm,
        dirty_price=dirty,
        clean_price=dirty - t_info.accrued_f64,
        accrued_interest=t_info.accrued_f64,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
    )


def finite_difference_risk(
    bond: Bond,
    settlement_date: date,
    ytm: float,
    bump: float = 1e-4,
    schedule: CashFlowSchedule | None = None,
    calendar: HolidayCalendar | None = None,
) -> tuple[float, float, float]:
    """Return (fd_modified_duration, fd_convexity, fd_dv01) using central bumps."""
    if bump <= 0.0:
        raise ValidationError(f"bump must be positive, got {bump}")
    timing = build_cash_flow_timing(bond, settlement_date, schedule, calendar)
    p0, _ = _eval_dirty_and_deriv_float(timing, ytm)
    p_up, _ = _eval_dirty_and_deriv_float(timing, ytm + bump)
    p_dn, _ = _eval_dirty_and_deriv_float(timing, ytm - bump)

    fd_mod_dur = -(p_up - p_dn) / (2.0 * bump * p0)
    fd_conv = (p_up - 2.0 * p0 + p_dn) / (bump * bump * p0)
    fd_dv01 = (p_dn - p_up) / (2.0 * (bump / 1e-4))
    return fd_mod_dur, fd_conv, fd_dv01
