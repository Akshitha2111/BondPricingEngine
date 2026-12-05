"""Tests for ZeroCurve validation, interpolation/extrapolation, and Z-spread solver."""

from datetime import date
from decimal import Decimal
import math
from pathlib import Path

import pytest

from bondengine.daycount import DayCountConvention
from bondengine.errors import ConvergenceError, MarketDataError, ValidationError
from bondengine.instruments import FixedRateBond, Frequency
from bondengine.curve import ZeroCurve, price_from_curve, solve_z_spread


def test_curve_linear_interpolation_and_flat_extrapolation() -> None:
    curve = ZeroCurve(
        curve_date=date(2025, 1, 10),
        tenors=(0.5, 1.0, 2.0, 5.0),
        rates=(0.03, 0.04, 0.045, 0.05),
    )
    # Flat extrapolation below min and above max
    assert curve.zero_rate(0.1) == 0.03
    assert curve.zero_rate(0.5) == 0.03
    assert curve.zero_rate(5.0) == 0.05
    assert curve.zero_rate(30.0) == 0.05

    # Linear interpolation at midpoint 1.5 -> (0.04 + 0.045)/2 = 0.0425
    assert math.isclose(curve.zero_rate(1.5), 0.0425, abs_tol=1e-15)


def test_curve_validation_rejects_bad_and_stale_data(tmp_path: Path) -> None:
    # Unsorted / duplicate tenors
    with pytest.raises(MarketDataError):
        ZeroCurve(date(2025, 1, 10), tenors=(1.0, 1.0), rates=(0.04, 0.05))
    with pytest.raises(MarketDataError):
        ZeroCurve(date(2025, 1, 10), tenors=(2.0, 1.0), rates=(0.04, 0.05))
    # Non-positive tenor
    with pytest.raises(MarketDataError):
        ZeroCurve(date(2025, 1, 10), tenors=(0.0, 1.0), rates=(0.04, 0.05))
    # Insane rate
    with pytest.raises(MarketDataError):
        ZeroCurve(date(2025, 1, 10), tenors=(1.0,), rates=(1.5,))

    # Stale and future curve rejection via CSV
    csv_path = tmp_path / "curve.csv"
    csv_path.write_text(
        "curve_date,tenor_years,zero_rate\n"
        "2025-01-01,1.0,0.04\n"
        "2025-01-01,5.0,0.05\n",
        encoding="utf-8",
    )
    loaded = ZeroCurve.from_csv(csv_path, valuation_date=date(2025, 1, 5), max_stale_days=7)
    assert loaded.tenors == (1.0, 5.0)

    with pytest.raises(MarketDataError):
        ZeroCurve.from_csv(csv_path, valuation_date=date(2025, 1, 15), max_stale_days=7)

    with pytest.raises(MarketDataError):
        ZeroCurve.from_csv(csv_path, valuation_date=date(2024, 12, 31), max_stale_days=7)


@pytest.mark.parametrize("true_spread", [-0.015, 0.0, 0.0125, 0.05])
@pytest.mark.parametrize("compounding", ["continuous", "semi_annual"])
def test_curve_pricing_and_z_spread_round_trip(true_spread: float, compounding: str) -> None:
    # Curve intentionally narrower than 10Y bond maturity to exercise both flat extrapolation ends
    curve = ZeroCurve(
        curve_date=date(2025, 1, 10),
        tenors=(1.0, 2.0, 5.0),
        rates=(0.035, 0.04, 0.045),
        compounding=compounding,
    )
    bond = FixedRateBond(
        bond_id="ZSPREAD_10Y",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.055"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    settle = date(2025, 1, 15)
    dirty, clean, accrued = price_from_curve(bond, settle, curve, spread=true_spread)
    assert math.isclose(dirty, clean + accrued, abs_tol=1e-12)

    solved = solve_z_spread(bond, settle, curve, clean, is_clean=True)
    assert math.isclose(solved, true_spread, abs_tol=1e-11)


def test_z_spread_error_cases() -> None:
    curve = ZeroCurve(date(2025, 1, 10), tenors=(1.0, 5.0), rates=(0.04, 0.05))
    bond = FixedRateBond(
        bond_id="Z_ERR",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2028, 1, 15),
    )
    with pytest.raises(ValidationError):
        solve_z_spread(bond, date(2025, 1, 15), curve, -10.0, is_clean=False)

    with pytest.raises(ConvergenceError):
        solve_z_spread(bond, date(2025, 1, 15), curve, 80.0, max_iter=1)
