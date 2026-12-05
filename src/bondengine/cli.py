"""Command-line interface for deterministic portfolio pricing, risk, curve, and elasticity."""

from __future__ import annotations

import argparse
import csv
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
from typing import Any

from bondengine.batch import BatchRequest, price_portfolio_batch
from bondengine.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.curve import ZeroCurve, price_from_curve, solve_z_spread
from bondengine.daycount import DayCountConvention
from bondengine.determinism import canonical_sha256, format_fixed
from bondengine.elasticity import estimate_demand_elasticity_from_csv
from bondengine.errors import BondEngineError, ValidationError
from bondengine.instruments import (
    AmortizingBond,
    Bond,
    FixedRateBond,
    Frequency,
    StubType,
    ZeroCouponBond,
    to_decimal,
)
from bondengine.report import render_html_report
from bondengine.schedule import compute_settlement_date


def _parse_bool(raw: str | bool | None, default: bool = True) -> bool:
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        return raw
    norm = raw.strip().lower()
    if norm in {"true", "1", "yes", "y"}:
        return True
    if norm in {"false", "0", "no", "n"}:
        return False
    raise ValidationError(f"Invalid boolean value: {raw!r}")


def _parse_optional_date(raw: str | None) -> date | None:
    if raw is None or not raw.strip():
        return None
    try:
        return date.fromisoformat(raw.strip())
    except ValueError as exc:
        raise ValidationError(f"Invalid ISO date {raw!r}; expected YYYY-MM-DD") from exc


def _build_bond_from_row(row: dict[str, Any], row_label: str) -> tuple[Bond, float | None, float | None, bool]:
    norm = {k.strip().lower(): v for k, v in row.items() if k is not None}
    try:
        bond_id = str(norm["bond_id"]).strip()
        bond_type = str(norm.get("bond_type", "fixed_rate")).strip().lower()
        face_value = to_decimal(norm["face_value"], "face_value")
        issue_date = date.fromisoformat(str(norm["issue_date"]).strip())
        maturity_date = date.fromisoformat(str(norm["maturity_date"]).strip())
        freq = Frequency.parse(norm.get("frequency", "2"))
        dc = DayCountConvention.parse(str(norm.get("day_count", "ACT/ACT ICMA")))
        bdc = BusinessDayConvention.parse(str(norm.get("business_day_convention", "unadjusted")))
        eom_rule = _parse_bool(norm.get("eom_rule"), default=True)
        lag_raw = str(norm.get("settlement_lag", "0")).strip()
        settlement_lag = int(lag_raw) if lag_raw else 0
        stub_type = StubType.parse(str(norm.get("stub_type", "short_first")))
        first_cpn = _parse_optional_date(norm.get("first_coupon_date"))
        penult_cpn = _parse_optional_date(norm.get("penultimate_coupon_date"))
    except (KeyError, ValueError) as exc:
        raise ValidationError(f"Invalid or missing bond term at {row_label}: {exc}") from exc

    if bond_type in {"fixed_rate", "fixed", "bullet"}:
        coupon_rate = to_decimal(norm.get("coupon_rate", "0"), "coupon_rate")
        bond: Bond = FixedRateBond(
            bond_id=bond_id,
            face_value=face_value,
            coupon_rate=coupon_rate,
            issue_date=issue_date,
            maturity_date=maturity_date,
            frequency=freq,
            day_count=dc,
            business_day_convention=bdc,
            eom_rule=eom_rule,
            settlement_lag=settlement_lag,
            stub_type=stub_type,
            first_coupon_date=first_cpn,
            penultimate_coupon_date=penult_cpn,
        )
    elif bond_type in {"zero_coupon", "zero", "zcb"}:
        cpn_raw = norm.get("coupon_rate")
        cpn = to_decimal(cpn_raw, "coupon_rate") if cpn_raw not in (None, "") else Decimal("0")
        bond = ZeroCouponBond(
            bond_id=bond_id,
            face_value=face_value,
            coupon_rate=cpn,
            issue_date=issue_date,
            maturity_date=maturity_date,
            frequency=freq,
            day_count=dc,
            business_day_convention=bdc,
            eom_rule=eom_rule,
            settlement_lag=settlement_lag,
        )
    elif bond_type in {"amortizing", "amort"}:
        coupon_rate = to_decimal(norm.get("coupon_rate", "0"), "coupon_rate")
        repay_raw = str(norm.get("principal_repayments", "")).strip()
        repayments = (
            tuple(to_decimal(tok, "principal_repayments") for tok in repay_raw.split(";"))
            if repay_raw
            else None
        )
        bond = AmortizingBond(
            bond_id=bond_id,
            face_value=face_value,
            coupon_rate=coupon_rate,
            issue_date=issue_date,
            maturity_date=maturity_date,
            frequency=freq,
            day_count=dc,
            business_day_convention=bdc,
            eom_rule=eom_rule,
            settlement_lag=settlement_lag,
            stub_type=stub_type,
            first_coupon_date=first_cpn,
            penultimate_coupon_date=penult_cpn,
            principal_repayments=repayments,
        )
    else:
        raise ValidationError(f"Unsupported bond_type {bond_type!r} at {row_label}")

    ytm_raw = str(norm.get("ytm", "")).strip()
    px_raw = str(norm.get("market_price", "")).strip()
    is_clean = _parse_bool(norm.get("is_clean"), default=True)
    ytm = float(ytm_raw) if ytm_raw else None
    market_price = float(px_raw) if px_raw else None
    return bond, ytm, market_price, is_clean


def load_bonds_file(path: str | Path) -> list[BatchRequest]:
    """Load and validate portfolio requests from CSV or JSON."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise ValidationError(f"Bonds file not found: {file_path}")

    requests: list[BatchRequest] = []
    if file_path.suffix.lower() == ".json":
        raw_items = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(raw_items, list) or not raw_items:
            raise ValidationError(f"JSON bonds file {file_path} must be a non-empty list")
        for idx, item in enumerate(raw_items):
            bond, ytm, px, is_clean = _build_bond_from_row(item, f"{file_path}[{idx}]")
            requests.append(BatchRequest(bond=bond, ytm=ytm, market_price=px, is_clean=is_clean))
        return requests

    with file_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValidationError(f"Bonds CSV file {file_path} is empty")
        for row_num, row in enumerate(reader, start=2):
            bond, ytm, px, is_clean = _build_bond_from_row(row, f"{file_path}:{row_num}")
            requests.append(BatchRequest(bond=bond, ytm=ytm, market_price=px, is_clean=is_clean))

    if not requests:
        raise ValidationError(f"No bond rows found in {file_path}")
    return requests


def run_pipeline(
    *,
    bonds_path: Path,
    out_dir: Path,
    curve_path: Path | None = None,
    holidays_path: Path | None = None,
    orders_path: Path | None = None,
    valuation_date: date | None = None,
    workers: int = 1,
    seed: int = 42,
    max_stale_days: int = 7,
    target_supply: float | None = None,
) -> dict[str, Any]:
    """Execute end-to-end deterministic pricing, risk, curve, and elasticity pipeline."""
    calendar = HolidayCalendar.from_file(holidays_path) if holidays_path is not None else HolidayCalendar()
    requests = load_bonds_file(bonds_path)

    curve: ZeroCurve | None = None
    if curve_path is not None:
        curve = ZeroCurve.from_csv(
            curve_path,
            valuation_date=valuation_date,
            max_stale_days=max_stale_days,
        )
        effective_val_date = valuation_date if valuation_date is not None else curve.curve_date
    else:
        if valuation_date is None:
            raise ValidationError(
                "valuation_date is required when no curve file is provided (no wall-clock default)"
            )
        effective_val_date = valuation_date

    # Group requests deterministically by bond settlement_date (supporting per-bond settlement_lag)
    # while preserving exact input bond order in final output.
    indexed_by_settle: dict[date, list[tuple[int, BatchRequest]]] = {}
    for idx, req in enumerate(requests):
        settle = compute_settlement_date(effective_val_date, req.bond.settlement_lag, calendar)
        indexed_by_settle.setdefault(settle, []).append((idx, req))

    ordered_results: list[Any] = [None] * len(requests)
    for settle_dt in sorted(indexed_by_settle.keys()):
        group = indexed_by_settle[settle_dt]
        sub_reqs = [item[1] for item in group]
        sub_out = price_portfolio_batch(sub_reqs, settle_dt, calendar=calendar, workers=workers)
        for (orig_idx, _), val_res in zip(group, sub_out):
            ordered_results[orig_idx] = val_res

    bond_records: list[dict[str, Any]] = []
    total_dirty = 0.0
    total_clean = 0.0
    total_accrued = 0.0
    total_dv01 = 0.0
    sum_mod_dur = 0.0

    for req, res in zip(requests, ordered_results):
        bond = req.bond
        z_spread: float | None = None
        curve_dirty: float | None = None
        curve_clean: float | None = None
        if curve is not None:
            curve_dirty, curve_clean, _ = price_from_curve(
                bond, res.settlement_date, curve, spread=0.0, calendar=calendar
            )
            z_spread = solve_z_spread(
                bond, res.settlement_date, curve, res.clean_price, is_clean=True, calendar=calendar
            )

        total_dirty += res.dirty_price
        total_clean += res.clean_price
        total_accrued += res.accrued_interest
        total_dv01 += res.dv01
        sum_mod_dur += res.modified_duration

        bond_records.append(
            {
                "bond_id": res.bond_id,
                "bond_type": type(bond).__name__,
                "day_count": bond.day_count.value,
                "settlement_date": res.settlement_date.isoformat(),
                "ytm": format_fixed(res.ytm, 10),
                "ytm_pct": format_fixed(res.ytm * 100.0, 4),
                "dirty_price": format_fixed(res.dirty_price, 8),
                "clean_price": format_fixed(res.clean_price, 8),
                "accrued_interest": format_fixed(res.accrued_interest, 8),
                "macaulay_duration": format_fixed(res.macaulay_duration, 6),
                "modified_duration": format_fixed(res.modified_duration, 6),
                "convexity": format_fixed(res.convexity, 6),
                "dv01": format_fixed(res.dv01, 8),
                "curve_dirty_price": format_fixed(curve_dirty, 8),
                "curve_clean_price": format_fixed(curve_clean, 8),
                "z_spread": format_fixed(z_spread, 10),
                "z_spread_bps": format_fixed(z_spread * 10_000.0 if z_spread is not None else None, 4),
            }
        )

    curve_payload: dict[str, Any] | None = None
    if curve is not None:
        curve_payload = {
            "curve_date": curve.curve_date.isoformat(),
            "compounding": curve.compounding,
            "min_tenor": format_fixed(curve.tenors[0], 4),
            "max_tenor": format_fixed(curve.tenors[-1], 4),
            "points": [
                {
                    "tenor_years": format_fixed(t, 4),
                    "zero_rate": format_fixed(r, 8),
                    "zero_rate_pct": format_fixed(r * 100.0, 4),
                }
                for t, r in zip(curve.tenors, curve.rates)
            ],
        }

    elasticity_payload: dict[str, Any] | None = None
    if orders_path is not None:
        el = estimate_demand_elasticity_from_csv(
            orders_path, seed=seed, target_supply=target_supply
        )
        elasticity_payload = {
            "n_obs": el.n_obs,
            "elasticity": format_fixed(el.elasticity, 6),
            "scale_k": format_fixed(el.scale_k, 4),
            "standard_error": format_fixed(el.standard_error, 6),
            "r_squared": format_fixed(el.r_squared, 6),
            "ci_low": format_fixed(el.ci_low, 6),
            "ci_high": format_fixed(el.ci_high, 6),
            "confidence_pct": format_fixed(el.confidence_level * 100.0, 1),
            "seed": el.seed,
            "n_bootstrap": el.n_bootstrap,
            "market_clearing_price": format_fixed(el.market_clearing_price, 6),
            "revenue_maximizing_price": format_fixed(el.revenue_maximizing_price, 6),
            "guidance_note": el.guidance_note,
        }

    n_bonds = len(bond_records)
    canonical_body: dict[str, Any] = {
        "metadata": {
            "valuation_date": effective_val_date.isoformat(),
            "workers": workers,
            "seed": seed,
        },
        "portfolio_summary": {
            "bond_count": n_bonds,
            "total_dirty_price": format_fixed(total_dirty, 8),
            "total_clean_price": format_fixed(total_clean, 8),
            "total_accrued_interest": format_fixed(total_accrued, 8),
            "total_dv01": format_fixed(total_dv01, 8),
            "avg_modified_duration": format_fixed(sum_mod_dur / n_bonds, 6),
        },
        "bonds": bond_records,
        "curve": curve_payload,
        "elasticity": elasticity_payload,
    }
    # Hash content independent of worker count so 1-worker and N-worker hashes match
    hash_payload = {
        "valuation_date": canonical_body["metadata"]["valuation_date"],
        "seed": canonical_body["metadata"]["seed"],
        "portfolio_summary": canonical_body["portfolio_summary"],
        "bonds": canonical_body["bonds"],
        "curve": canonical_body["curve"],
        "elasticity": canonical_body["elasticity"],
    }
    digest = canonical_sha256(hash_payload)
    canonical_body["sha256"] = digest

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(canonical_body, indent=2, sort_keys=True), encoding="utf-8"
    )
    (out_dir / "results.sha256").write_text(digest + "\n", encoding="utf-8")

    csv_fields = [
        "bond_id",
        "bond_type",
        "day_count",
        "settlement_date",
        "ytm",
        "dirty_price",
        "clean_price",
        "accrued_interest",
        "macaulay_duration",
        "modified_duration",
        "convexity",
        "dv01",
        "curve_dirty_price",
        "curve_clean_price",
        "z_spread",
    ]
    with (out_dir / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for rec in bond_records:
            writer.writerow({k: rec[k] for k in csv_fields})

    (out_dir / "report.html").write_text(render_html_report(canonical_body), encoding="utf-8")
    return canonical_body


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bondengine",
        description="Deterministic high-precision bond pricing, risk, curve, and elasticity CLI.",
    )
    parser.add_argument("--bonds", type=Path, required=True, help="Path to bonds CSV or JSON.")
    parser.add_argument("--curve", type=Path, default=None, help="Path to zero-curve CSV.")
    parser.add_argument("--holidays", type=Path, default=None, help="Path to holidays CSV.")
    parser.add_argument("--orders", type=Path, default=None, help="Path to demand orders CSV.")
    parser.add_argument(
        "--valuation-date",
        type=str,
        default=None,
        help="ISO valuation date YYYY-MM-DD (defaults to curve_date when --curve is given).",
    )
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for elasticity bootstrap.")
    parser.add_argument(
        "--max-stale-days",
        type=int,
        default=7,
        help="Maximum allowed curve age in days.",
    )
    parser.add_argument(
        "--target-supply",
        type=float,
        default=None,
        help="Optional supply quantity for market-clearing price.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("out"), help="Output directory.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    val_date = _parse_optional_date(args.valuation_date)
    try:
        result = run_pipeline(
            bonds_path=args.bonds,
            out_dir=args.out_dir,
            curve_path=args.curve,
            holidays_path=args.holidays,
            orders_path=args.orders,
            valuation_date=val_date,
            workers=args.workers,
            seed=args.seed,
            max_stale_days=args.max_stale_days,
            target_supply=args.target_supply,
        )
    except BondEngineError as exc:
        print(f"ERROR [{type(exc).__name__}]: {exc}")
        return 2

    print(
        f"Priced {result['portfolio_summary']['bond_count']} bonds | "
        f"Total Dirty={result['portfolio_summary']['total_dirty_price']} | "
        f"SHA-256={result['sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
