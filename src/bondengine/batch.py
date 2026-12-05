"""High-throughput NumPy batch pricing, YTM solving, and multiprocessing engine."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
import math
from typing import Sequence

import numpy as np

from bondengine.calendar import HolidayCalendar
from bondengine.errors import ConvergenceError, ValidationError
from bondengine.instruments import Bond
from bondengine.pricing import (
    build_cash_flow_timing,
    price_from_yield_float,
    yield_to_maturity_float,
)
from bondengine.risk import compute_risk_metrics


@dataclass(frozen=True)
class BatchRequest:
    """Single bond valuation request (provide either `ytm` or `market_price`)."""

    bond: Bond
    ytm: float | None = None
    market_price: float | None = None
    is_clean: bool = True

    def __post_init__(self) -> None:
        has_ytm = self.ytm is not None
        has_price = self.market_price is not None
        if has_ytm == has_price:
            raise ValidationError(
                f"BatchRequest for {self.bond.bond_id} must specify exactly one of ytm or market_price"
            )
        if self.ytm is not None and not math.isfinite(self.ytm):
            raise ValidationError(f"ytm must be finite for {self.bond.bond_id}")
        if self.market_price is not None and not math.isfinite(self.market_price):
            raise ValidationError(f"market_price must be finite for {self.bond.bond_id}")


@dataclass(frozen=True)
class BatchValuationResult:
    """Complete price and yield-risk output for one bond."""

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


@dataclass(frozen=True)
class BatchMatrices:
    """Padded float64 NumPy matrices representing a batch of bond cash-flow schedules."""

    bond_ids: tuple[str, ...]
    cf_matrix: np.ndarray
    exp_matrix: np.ndarray
    freq: np.ndarray
    accrued: np.ndarray
    coupon_rates: np.ndarray


def pack_batch_matrices(
    bonds: Sequence[Bond],
    settlement_date: date,
    calendar: HolidayCalendar | None = None,
) -> BatchMatrices:
    """Extract cash-flow timings for `bonds` and pack into `(N, M)` NumPy arrays."""
    n = len(bonds)
    if n == 0:
        raise ValidationError("Cannot pack empty bond sequence")

    timings = [build_cash_flow_timing(b, settlement_date, calendar=calendar) for b in bonds]
    max_periods = max(len(t.cash_flows_f64) for t in timings)

    cf_matrix = np.zeros((n, max_periods), dtype=np.float64)
    exp_matrix = np.zeros((n, max_periods), dtype=np.float64)
    freq = np.empty(n, dtype=np.float64)
    accrued = np.empty(n, dtype=np.float64)
    coupon_rates = np.empty(n, dtype=np.float64)
    bond_ids: list[str] = []

    for i, (bond, timing) in enumerate(zip(bonds, timings)):
        m = len(timing.cash_flows_f64)
        cf_matrix[i, :m] = timing.cash_flows_f64
        exp_matrix[i, :m] = timing.exponents_f64
        freq[i] = float(timing.frequency)
        accrued[i] = timing.accrued_f64
        coupon_rates[i] = float(bond.coupon_rate)
        bond_ids.append(bond.bond_id)

    return BatchMatrices(
        bond_ids=tuple(bond_ids),
        cf_matrix=cf_matrix,
        exp_matrix=exp_matrix,
        freq=freq,
        accrued=accrued,
        coupon_rates=coupon_rates,
    )


def price_and_risk_matrices(
    matrices: BatchMatrices,
    yields: np.ndarray,
) -> dict[str, np.ndarray]:
    """Vectorized NumPy pricing and analytic risk across `(N, M)` bond schedules."""
    y = np.asarray(yields, dtype=np.float64)
    if y.shape != (len(matrices.bond_ids),):
        raise ValidationError(f"yields shape {y.shape} does not match batch size {len(matrices.bond_ids)}")

    base = 1.0 + y / matrices.freq
    if np.any(base <= 0.0) or not np.all(np.isfinite(base)):
        raise ValidationError("One or more yields violate compounding domain (1 + y/f <= 0)")

    df = np.power(base[:, None], -matrices.exp_matrix)
    pv = matrices.cf_matrix * df
    dirty = pv.sum(axis=1)
    clean = dirty - matrices.accrued

    tau = matrices.exp_matrix / matrices.freq[:, None]
    mac_dur = (tau * pv).sum(axis=1) / dirty
    mod_dur = mac_dur / base
    conv = ((matrices.exp_matrix * (matrices.exp_matrix + 1.0)) * pv).sum(axis=1) / (
        dirty * np.square(matrices.freq * base)
    )
    dv01 = mod_dur * dirty * 1e-4

    return {
        "dirty_price": dirty,
        "clean_price": clean,
        "accrued_interest": matrices.accrued,
        "macaulay_duration": mac_dur,
        "modified_duration": mod_dur,
        "convexity": conv,
        "dv01": dv01,
    }


def _eval_dirty_and_deriv_vec(
    cf_matrix: np.ndarray,
    exp_matrix: np.ndarray,
    freq: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    base = 1.0 + y / freq
    df = np.power(base[:, None], -exp_matrix)
    pv = cf_matrix * df
    dirty = pv.sum(axis=1)
    dp_dy = -((exp_matrix * pv).sum(axis=1)) / (freq * base)
    return dirty, dp_dy


def solve_ytm_matrices(
    matrices: BatchMatrices,
    target_prices: np.ndarray,
    is_clean: np.ndarray | bool = True,
    *,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> np.ndarray:
    """Vectorized Newton + bracketed bisection YTM solver for `BatchMatrices`."""
    targets = np.asarray(target_prices, dtype=np.float64)
    n = len(matrices.bond_ids)
    if targets.shape != (n,):
        raise ValidationError(f"target_prices shape {targets.shape} does not match batch size {n}")

    if isinstance(is_clean, bool):
        dirty_target = targets + matrices.accrued if is_clean else targets.copy()
    else:
        mask_clean = np.asarray(is_clean, dtype=bool)
        dirty_target = np.where(mask_clean, targets + matrices.accrued, targets)

    if np.any(dirty_target <= 0.0) or not np.all(np.isfinite(dirty_target)):
        raise ValidationError("All target dirty prices must be finite and strictly positive")

    min_y = -matrices.freq * (1.0 - 1e-9)
    y_low = np.maximum(min_y, -0.5 * matrices.freq)
    y_high = np.ones(n, dtype=np.float64)

    for _ in range(80):
        p_low, _ = _eval_dirty_and_deriv_vec(matrices.cf_matrix, matrices.exp_matrix, matrices.freq, y_low)
        need_expand = p_low < dirty_target
        if not np.any(need_expand):
            break
        y_low = np.where(need_expand, 0.5 * (y_low + min_y), y_low)
    else:
        raise ConvergenceError("Vectorized YTM solver failed to bracket lower yield")

    for _ in range(80):
        p_high, _ = _eval_dirty_and_deriv_vec(matrices.cf_matrix, matrices.exp_matrix, matrices.freq, y_high)
        need_expand = p_high > dirty_target
        if not np.any(need_expand):
            break
        y_high = np.where(need_expand, np.maximum(1.0, y_high * 2.0), y_high)
        if np.any(y_high > 1e8):
            raise ConvergenceError("Vectorized YTM solver failed to bracket upper yield")
    else:
        raise ConvergenceError("Vectorized YTM solver failed to bracket upper yield")

    y = np.where(
        (matrices.coupon_rates > y_low) & (matrices.coupon_rates < y_high),
        matrices.coupon_rates,
        0.5 * (y_low + y_high),
    )
    price_scale = np.maximum(1.0, dirty_target)
    converged = np.zeros(n, dtype=bool)

    for _ in range(max_iter):
        active = ~converged
        if not np.any(active):
            return y

        p_val, dp_dy = _eval_dirty_and_deriv_vec(
            matrices.cf_matrix[active],
            matrices.exp_matrix[active],
            matrices.freq[active],
            y[active],
        )
        err = p_val - dirty_target[active]
        yl_a = y_low[active]
        yh_a = y_high[active]
        scale_a = price_scale[active]

        done_now = (np.abs(err) <= tol * scale_a) | (np.abs(yh_a - yl_a) <= tol)
        yl_a = np.where(err > 0.0, y[active], yl_a)
        yh_a = np.where(err <= 0.0, y[active], yh_a)

        safe_deriv = np.where(np.abs(dp_dy) > 1e-18, dp_dy, 1.0)
        y_newton = y[active] - err / safe_deriv
        use_newton = (np.abs(dp_dy) > 1e-18) & (y_newton > yl_a) & (y_newton < yh_a)
        y_next = np.where(done_now, y[active], np.where(use_newton, y_newton, 0.5 * (yl_a + yh_a)))

        y[active] = y_next
        y_low[active] = yl_a
        y_high[active] = yh_a
        converged[active] = done_now

    if not np.all(converged):
        bad_idx = int(np.argmax(~converged))
        raise ConvergenceError(
            f"Vectorized YTM solver failed to converge for bond {matrices.bond_ids[bad_idx]}"
        )
    return y


def _evaluate_chunk(
    requests: Sequence[BatchRequest],
    settlement_date: date,
    calendar: HolidayCalendar | None,
) -> list[BatchValuationResult]:
    bonds = [req.bond for req in requests]
    matrices = pack_batch_matrices(bonds, settlement_date, calendar=calendar)
    n = len(requests)

    yields = np.empty(n, dtype=np.float64)
    solve_indices: list[int] = []
    solve_prices: list[float] = []
    solve_is_clean: list[bool] = []

    for i, req in enumerate(requests):
        if req.ytm is not None:
            yields[i] = float(req.ytm)
        else:
            solve_indices.append(i)
            solve_prices.append(float(req.market_price))  # type: ignore[arg-type]
            solve_is_clean.append(req.is_clean)

    if solve_indices:
        idx_arr = np.array(solve_indices, dtype=np.intp)
        sub_matrices = BatchMatrices(
            bond_ids=tuple(matrices.bond_ids[i] for i in solve_indices),
            cf_matrix=matrices.cf_matrix[idx_arr],
            exp_matrix=matrices.exp_matrix[idx_arr],
            freq=matrices.freq[idx_arr],
            accrued=matrices.accrued[idx_arr],
            coupon_rates=matrices.coupon_rates[idx_arr],
        )
        solved = solve_ytm_matrices(
            sub_matrices,
            np.array(solve_prices, dtype=np.float64),
            np.array(solve_is_clean, dtype=bool),
        )
        yields[idx_arr] = solved

    out = price_and_risk_matrices(matrices, yields)
    results: list[BatchValuationResult] = []
    for i, bid in enumerate(matrices.bond_ids):
        results.append(
            BatchValuationResult(
                bond_id=bid,
                settlement_date=settlement_date,
                ytm=float(yields[i]),
                dirty_price=float(out["dirty_price"][i]),
                clean_price=float(out["clean_price"][i]),
                accrued_interest=float(out["accrued_interest"][i]),
                macaulay_duration=float(out["macaulay_duration"][i]),
                modified_duration=float(out["modified_duration"][i]),
                convexity=float(out["convexity"][i]),
                dv01=float(out["dv01"][i]),
            )
        )
    return results


def _worker_eval_chunk(
    args: tuple[int, Sequence[BatchRequest], date, HolidayCalendar | None],
) -> tuple[int, list[BatchValuationResult]]:
    chunk_idx, chunk, settlement_date, calendar = args
    return chunk_idx, _evaluate_chunk(chunk, settlement_date, calendar)


def price_portfolio_naive(
    requests: Sequence[BatchRequest],
    settlement_date: date,
    calendar: HolidayCalendar | None = None,
) -> list[BatchValuationResult]:
    """Reference naive scalar Python loop for benchmarking against NumPy batch."""
    results: list[BatchValuationResult] = []
    for req in requests:
        bond = req.bond
        timing = build_cash_flow_timing(bond, settlement_date, calendar=calendar)
        if req.ytm is not None:
            ytm = float(req.ytm)
        else:
            ytm = yield_to_maturity_float(
                bond,
                settlement_date,
                float(req.market_price),  # type: ignore[arg-type]
                is_clean=req.is_clean,
                calendar=calendar,
            )
        priced = price_from_yield_float(bond, settlement_date, ytm, calendar=calendar)
        risk = compute_risk_metrics(bond, settlement_date, ytm, calendar=calendar, timing=timing)
        results.append(
            BatchValuationResult(
                bond_id=bond.bond_id,
                settlement_date=settlement_date,
                ytm=ytm,
                dirty_price=priced.dirty_price,
                clean_price=priced.clean_price,
                accrued_interest=priced.accrued_interest,
                macaulay_duration=risk.macaulay_duration,
                modified_duration=risk.modified_duration,
                convexity=risk.convexity,
                dv01=risk.dv01,
            )
        )
    return results


def price_portfolio_batch(
    requests: Sequence[BatchRequest],
    settlement_date: date,
    calendar: HolidayCalendar | None = None,
    *,
    workers: int = 1,
    chunk_size: int = 2500,
) -> list[BatchValuationResult]:
    """Price and compute risk for a batch of bonds using NumPy + optional multiprocessing."""
    if workers < 1:
        raise ValidationError(f"workers must be >= 1, got {workers}")
    if chunk_size < 1:
        raise ValidationError(f"chunk_size must be >= 1, got {chunk_size}")
    if not requests:
        return []

    chunks = [requests[i : i + chunk_size] for i in range(0, len(requests), chunk_size)]

    if workers == 1 or len(chunks) == 1:
        ordered: list[BatchValuationResult] = []
        for chunk in chunks:
            ordered.extend(_evaluate_chunk(chunk, settlement_date, calendar))
        return ordered

    tasks = [(idx, chunk, settlement_date, calendar) for idx, chunk in enumerate(chunks)]
    chunk_outputs: list[list[BatchValuationResult] | None] = [None] * len(chunks)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk_idx, chunk_res in pool.map(_worker_eval_chunk, tasks):
            chunk_outputs[chunk_idx] = chunk_res

    ordered = []
    for part in chunk_outputs:
        assert part is not None
        ordered.extend(part)
    return ordered
