"""Holiday calendar and business-day adjustment utilities."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum
from pathlib import Path

from bondengine.errors import MarketDataError, ValidationError


class BusinessDayConvention(str, Enum):
    """Supported business-day adjustment conventions."""

    UNADJUSTED = "unadjusted"
    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified_following"

    @classmethod
    def parse(cls, value: str) -> BusinessDayConvention:
        normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "unadjusted": cls.UNADJUSTED,
            "none": cls.UNADJUSTED,
            "following": cls.FOLLOWING,
            "mod_following": cls.MODIFIED_FOLLOWING,
            "modified_following": cls.MODIFIED_FOLLOWING,
            "modfollowing": cls.MODIFIED_FOLLOWING,
        }
        if normalized not in aliases:
            raise ValidationError(f"Unsupported business-day convention: {value!r}")
        return aliases[normalized]


@dataclass(frozen=True)
class HolidayCalendar:
    """Immutable business-day calendar backed by a holiday date set."""

    holidays: frozenset[date] = frozenset()
    name: str = "DEFAULT"

    @classmethod
    def from_dates(cls, dates: list[date] | set[date] | tuple[date, ...], name: str = "CUSTOM") -> HolidayCalendar:
        return cls(holidays=frozenset(dates), name=name)

    @classmethod
    def from_file(cls, path: str | Path, name: str | None = None) -> HolidayCalendar:
        """Load holiday dates from a CSV or newline-delimited ISO date file.

        Accepts either a single-column CSV (with optional 'date' header) or
        plain ISO YYYY-MM-DD lines. Blank lines and '#' comments are ignored.
        """
        file_path = Path(path)
        if not file_path.exists() or not file_path.is_file():
            raise MarketDataError(f"Holiday file not found: {file_path}")

        raw_lines = file_path.read_text(encoding="utf-8").splitlines()
        parsed_dates: set[date] = set()

        for line_no, raw in enumerate(raw_lines, start=1):
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue

            # Parse first CSV field in case optional description column exists
            row = next(csv.reader([stripped]))
            token = row[0].strip()
            if line_no == 1 and token.lower() in {"date", "holiday", "holiday_date"}:
                continue

            try:
                parsed_dates.add(date.fromisoformat(token))
            except ValueError as exc:
                raise MarketDataError(
                    f"Invalid holiday date {token!r} at {file_path}:{line_no}; expected YYYY-MM-DD"
                ) from exc

        cal_name = name if name is not None else file_path.stem
        return cls(holidays=frozenset(parsed_dates), name=cal_name)

    def is_weekend(self, d: date) -> bool:
        """Return True for Saturday (5) or Sunday (6)."""
        return d.weekday() >= 5

    def is_business_day(self, d: date) -> bool:
        """Return True if date is neither a weekend nor a calendar holiday."""
        return not self.is_weekend(d) and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Adjust a date according to the given business-day convention."""
        if convention == BusinessDayConvention.UNADJUSTED:
            return d

        if self.is_business_day(d):
            return d

        if convention == BusinessDayConvention.FOLLOWING:
            cur = d + timedelta(days=1)
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
            cur = d + timedelta(days=1)
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            if cur.month != d.month:
                cur = d - timedelta(days=1)
                while not self.is_business_day(cur):
                    cur -= timedelta(days=1)
            return cur

        raise ValidationError(f"Unsupported business-day convention: {convention!r}")

    def add_business_days(self, d: date, lag: int) -> date:
        """Advance forward by `lag` business days (used for settlement lag T+k)."""
        if lag < 0:
            raise ValidationError(f"Settlement lag must be non-negative, got {lag}")
        if lag == 0:
            return d

        cur = d
        remaining = lag
        while remaining > 0:
            cur += timedelta(days=1)
            if self.is_business_day(cur):
                remaining -= 1
        return cur
