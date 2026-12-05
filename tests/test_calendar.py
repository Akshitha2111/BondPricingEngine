"""Tests for HolidayCalendar, business-day adjustments, and settlement lags."""

from datetime import date
from pathlib import Path

import pytest

from bondengine.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.errors import MarketDataError, ValidationError


def test_weekend_and_holiday_adjustments() -> None:
    # 2026-01-30 (Fri) is a holiday, 2026-01-31 (Sat), 2026-02-01 (Sun)
    cal = HolidayCalendar.from_dates([date(2026, 1, 30)], name="TEST")

    assert cal.adjust(date(2026, 1, 30), BusinessDayConvention.UNADJUSTED) == date(2026, 1, 30)
    assert cal.adjust(date(2026, 1, 30), BusinessDayConvention.FOLLOWING) == date(2026, 2, 2)
    # Modified following rolls back across month-end to Thursday 2026-01-29
    assert cal.adjust(date(2026, 1, 30), BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 1, 29)


def test_settlement_lag_skips_weekends_and_holidays() -> None:
    # Friday 2026-01-02 + T+2 with Monday 2026-01-05 holiday -> Wed 2026-01-07
    cal = HolidayCalendar.from_dates([date(2026, 1, 5)])
    assert cal.add_business_days(date(2026, 1, 2), 0) == date(2026, 1, 2)
    assert cal.add_business_days(date(2026, 1, 2), 1) == date(2026, 1, 6)
    assert cal.add_business_days(date(2026, 1, 2), 2) == date(2026, 1, 7)

    with pytest.raises(ValidationError):
        cal.add_business_days(date(2026, 1, 2), -1)


def test_holiday_file_loading_and_validation(tmp_path: Path) -> None:
    hol_file = tmp_path / "holidays.csv"
    hol_file.write_text(
        "date,description\n"
        "# New Year\n"
        "2026-01-01,New Year Day\n"
        "\n"
        "2026-12-25,Christmas\n",
        encoding="utf-8",
    )
    cal = HolidayCalendar.from_file(hol_file)
    assert date(2026, 1, 1) in cal.holidays
    assert date(2026, 12, 25) in cal.holidays
    assert not cal.is_business_day(date(2026, 1, 1))

    bad_file = tmp_path / "bad_holidays.csv"
    bad_file.write_text("date\n2026-99-99\n", encoding="utf-8")
    with pytest.raises(MarketDataError):
        HolidayCalendar.from_file(bad_file)

    with pytest.raises(MarketDataError):
        HolidayCalendar.from_file(tmp_path / "does_not_exist.csv")
