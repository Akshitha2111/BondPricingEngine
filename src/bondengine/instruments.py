"""Bond instrument models and strict term-sheet validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from enum import Enum, IntEnum
from typing import Union

from bondengine.calendar import BusinessDayConvention
from bondengine.daycount import DayCountConvention
from bondengine.errors import ValidationError


class Frequency(IntEnum):
    """Supported coupon / compounding frequencies per year."""

    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12

    @classmethod
    def parse(cls, value: int | str) -> Frequency:
        if isinstance(value, int) and not isinstance(value, bool):
            try:
                return cls(value)
            except ValueError as exc:
                raise ValidationError(
                    f"Unsupported coupon frequency {value}; expected 1, 2, 4, or 12"
                ) from exc

        normalized = str(value).strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "1": cls.ANNUAL,
            "annual": cls.ANNUAL,
            "annually": cls.ANNUAL,
            "a": cls.ANNUAL,
            "2": cls.SEMI_ANNUAL,
            "semi_annual": cls.SEMI_ANNUAL,
            "semiannual": cls.SEMI_ANNUAL,
            "s": cls.SEMI_ANNUAL,
            "4": cls.QUARTERLY,
            "quarterly": cls.QUARTERLY,
            "q": cls.QUARTERLY,
            "12": cls.MONTHLY,
            "monthly": cls.MONTHLY,
            "m": cls.MONTHLY,
        }
        if normalized not in aliases:
            raise ValidationError(f"Unsupported coupon frequency: {value!r}")
        return aliases[normalized]


class StubType(str, Enum):
    """Stub placement / length rules for irregular coupon schedules."""

    SHORT_FIRST = "short_first"
    LONG_FIRST = "long_first"
    SHORT_LAST = "short_last"
    LONG_LAST = "long_last"

    @classmethod
    def parse(cls, value: str) -> StubType:
        normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "short_first": cls.SHORT_FIRST,
            "short": cls.SHORT_FIRST,
            "long_first": cls.LONG_FIRST,
            "long": cls.LONG_FIRST,
            "short_last": cls.SHORT_LAST,
            "long_last": cls.LONG_LAST,
        }
        if normalized not in aliases:
            raise ValidationError(f"Unsupported stub type: {value!r}")
        return aliases[normalized]


def to_decimal(value: Decimal | int | str, field_name: str) -> Decimal:
    """Convert numeric or string input to a finite Decimal (rejecting float)."""
    if isinstance(value, float):
        raise ValidationError(
            f"{field_name} must be passed as Decimal, int, or str to avoid float representation drift"
        )
    if isinstance(value, bool):
        raise ValidationError(f"{field_name} cannot be a boolean")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValidationError(f"Invalid decimal value for {field_name}: {value!r}") from exc
    if not dec.is_finite():
        raise ValidationError(f"{field_name} must be finite, got {value!r}")
    return dec


def _validate_common_terms(
    bond_id: str,
    face_value: Decimal,
    coupon_rate: Decimal,
    issue_date: date,
    maturity_date: date,
    settlement_lag: int,
    first_coupon_date: date | None,
    penultimate_coupon_date: date | None,
) -> None:
    if not bond_id or not bond_id.strip():
        raise ValidationError("bond_id must be a non-empty string")
    if face_value <= Decimal("0"):
        raise ValidationError(f"face_value must be strictly positive, got {face_value}")
    if coupon_rate < Decimal("0"):
        raise ValidationError(f"coupon_rate cannot be negative, got {coupon_rate}")
    if maturity_date <= issue_date:
        raise ValidationError(
            f"maturity_date ({maturity_date}) must be strictly after issue_date ({issue_date})"
        )
    if settlement_lag < 0:
        raise ValidationError(f"settlement_lag cannot be negative, got {settlement_lag}")
    if first_coupon_date is not None:
        if not (issue_date < first_coupon_date <= maturity_date):
            raise ValidationError(
                f"first_coupon_date ({first_coupon_date}) must satisfy issue_date < first_coupon_date <= maturity_date"
            )
    if penultimate_coupon_date is not None:
        if not (issue_date < penultimate_coupon_date < maturity_date):
            raise ValidationError(
                f"penultimate_coupon_date ({penultimate_coupon_date}) must satisfy issue_date < penultimate_coupon_date < maturity_date"
            )
    if first_coupon_date is not None and penultimate_coupon_date is not None:
        if first_coupon_date > penultimate_coupon_date:
            raise ValidationError(
                f"first_coupon_date ({first_coupon_date}) cannot be after penultimate_coupon_date ({penultimate_coupon_date})"
            )


@dataclass(frozen=True)
class FixedRateBond:
    """Plain fixed-rate bullet bond paying periodic coupons and principal at maturity."""

    bond_id: str
    face_value: Decimal
    coupon_rate: Decimal
    issue_date: date
    maturity_date: date
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    eom_rule: bool = True
    settlement_lag: int = 0
    stub_type: StubType = StubType.SHORT_FIRST
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "face_value", to_decimal(self.face_value, "face_value"))
        object.__setattr__(self, "coupon_rate", to_decimal(self.coupon_rate, "coupon_rate"))
        _validate_common_terms(
            bond_id=self.bond_id,
            face_value=self.face_value,
            coupon_rate=self.coupon_rate,
            issue_date=self.issue_date,
            maturity_date=self.maturity_date,
            settlement_lag=self.settlement_lag,
            first_coupon_date=self.first_coupon_date,
            penultimate_coupon_date=self.penultimate_coupon_date,
        )


@dataclass(frozen=True)
class ZeroCouponBond:
    """Zero-coupon bond paying only face value at maturity."""

    bond_id: str
    face_value: Decimal
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal = Decimal("0")
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ISDA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    eom_rule: bool = True
    settlement_lag: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "face_value", to_decimal(self.face_value, "face_value"))
        object.__setattr__(self, "coupon_rate", to_decimal(self.coupon_rate, "coupon_rate"))
        if self.coupon_rate != Decimal("0"):
            raise ValidationError(
                f"ZeroCouponBond coupon_rate must be 0, got {self.coupon_rate}"
            )
        _validate_common_terms(
            bond_id=self.bond_id,
            face_value=self.face_value,
            coupon_rate=self.coupon_rate,
            issue_date=self.issue_date,
            maturity_date=self.maturity_date,
            settlement_lag=self.settlement_lag,
            first_coupon_date=None,
            penultimate_coupon_date=None,
        )


@dataclass(frozen=True)
class AmortizingBond:
    """Fixed-rate amortizing bond with scheduled principal repayments.

    If `principal_repayments` is omitted (None), principal is amortized equally
    across all coupon periods with exact Decimal rounding remainder placed on
    the final repayment so principal payments sum strictly to `face_value`.
    """

    bond_id: str
    face_value: Decimal
    coupon_rate: Decimal
    issue_date: date
    maturity_date: date
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    eom_rule: bool = True
    settlement_lag: int = 0
    stub_type: StubType = StubType.SHORT_FIRST
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    principal_repayments: tuple[Decimal, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "face_value", to_decimal(self.face_value, "face_value"))
        object.__setattr__(self, "coupon_rate", to_decimal(self.coupon_rate, "coupon_rate"))
        _validate_common_terms(
            bond_id=self.bond_id,
            face_value=self.face_value,
            coupon_rate=self.coupon_rate,
            issue_date=self.issue_date,
            maturity_date=self.maturity_date,
            settlement_lag=self.settlement_lag,
            first_coupon_date=self.first_coupon_date,
            penultimate_coupon_date=self.penultimate_coupon_date,
        )
        if self.principal_repayments is not None:
            if len(self.principal_repayments) == 0:
                raise ValidationError("principal_repayments cannot be empty when provided")
            converted = tuple(
                to_decimal(p, f"principal_repayments[{i}]")
                for i, p in enumerate(self.principal_repayments)
            )
            for i, p in enumerate(converted):
                if p < Decimal("0"):
                    raise ValidationError(
                        f"principal_repayments[{i}] cannot be negative, got {p}"
                    )
            total_principal = sum(converted, Decimal("0"))
            if total_principal != self.face_value:
                raise ValidationError(
                    f"principal_repayments sum ({total_principal}) must equal face_value ({self.face_value})"
                )
            object.__setattr__(self, "principal_repayments", converted)


@dataclass(frozen=True)
class CallableBond:
    """Fixed-rate callable bond with scheduled call dates and redemption prices."""

    bond_id: str
    face_value: Decimal
    coupon_rate: Decimal
    issue_date: date
    maturity_date: date
    call_schedule: tuple[tuple[date, Decimal], ...]
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    eom_rule: bool = True
    settlement_lag: int = 0
    stub_type: StubType = StubType.SHORT_FIRST
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "face_value", to_decimal(self.face_value, "face_value"))
        object.__setattr__(self, "coupon_rate", to_decimal(self.coupon_rate, "coupon_rate"))
        _validate_common_terms(
            bond_id=self.bond_id,
            face_value=self.face_value,
            coupon_rate=self.coupon_rate,
            issue_date=self.issue_date,
            maturity_date=self.maturity_date,
            settlement_lag=self.settlement_lag,
            first_coupon_date=self.first_coupon_date,
            penultimate_coupon_date=self.penultimate_coupon_date,
        )
        if not self.call_schedule:
            raise ValidationError("CallableBond requires a non-empty call_schedule")
        normalized_calls: list[tuple[date, Decimal]] = []
        prev_date: date | None = None
        for idx, (c_date, c_price) in enumerate(self.call_schedule):
            if not (self.issue_date < c_date < self.maturity_date):
                raise ValidationError(
                    f"call_schedule[{idx}] date ({c_date}) must lie strictly between "
                    f"issue_date ({self.issue_date}) and maturity_date ({self.maturity_date})"
                )
            if prev_date is not None and c_date <= prev_date:
                raise ValidationError("call_schedule dates must be strictly increasing")
            c_dec = to_decimal(c_price, f"call_schedule[{idx}].price")
            if c_dec <= Decimal("0"):
                raise ValidationError(f"call_schedule[{idx}] price must be positive, got {c_dec}")
            normalized_calls.append((c_date, c_dec))
            prev_date = c_date
        object.__setattr__(self, "call_schedule", tuple(normalized_calls))


Bond = Union[FixedRateBond, ZeroCouponBond, AmortizingBond, CallableBond]
