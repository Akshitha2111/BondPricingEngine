"""Economic price elasticity of demand estimation via log-log OLS and bootstrap.

Modelling Assumption
--------------------
Investor demand follows a constant-elasticity curve:
    Q = k * P^(-e)   <=>   ln(Q) = ln(k) - e * ln(P)
where `e > 0` indicates quantity demanded declines as price rises.

Note on Market-Clearing & Revenue-Maximizing Price
--------------------------------------------------
Under unconstrained constant-elasticity demand, revenue is R(P) = k * P^(1 - e),
whose derivative dR/dP = k * (1 - e) * P^(-e) never crosses zero for e != 1, so
there is NO finite interior revenue-maximizing price from demand alone.
A market-clearing price P* = (k / Q_supply)^(1/e) is reported ONLY when an
explicit `target_supply` is provided AND supported by the data (positive
elasticity, R^2 >= 0.5, and P* within observed price support).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
import random
from typing import Sequence

from bondengine.errors import ElasticityError


@dataclass(frozen=True)
class ElasticityResult:
    """Estimated constant-elasticity demand model and uncertainty metrics."""

    n_obs: int
    elasticity: float
    scale_k: float
    standard_error: float
    r_squared: float
    ci_low: float
    ci_high: float
    confidence_level: float
    seed: int
    n_bootstrap: int
    market_clearing_price: float | None
    revenue_maximizing_price: float | None
    guidance_note: str


def _quantile_sorted(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _fit_log_log_ols(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float, float, float, float]:
    """Return (elasticity, intercept_a, std_err, r_squared, s_xx)."""
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    s_xx = sum((x - mean_x) ** 2 for x in xs)
    s_yy = sum((y - mean_y) ** 2 for y in ys)
    s_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))

    if s_xx <= 1e-15:
        raise ElasticityError("Degenerate demand data: zero variance in log prices")
    if s_yy <= 1e-15:
        raise ElasticityError("Degenerate demand data: zero variance in log quantities")

    slope = s_xy / s_xx
    intercept = mean_y - slope * mean_x
    sse = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    mse = sse / (n - 2)
    std_err = math.sqrt(max(0.0, mse) / s_xx)
    r_squared = max(0.0, min(1.0, 1.0 - sse / s_yy))
    return -slope, intercept, std_err, r_squared, s_xx


def estimate_demand_elasticity(
    prices: Sequence[float],
    quantities: Sequence[float],
    *,
    seed: int = 42,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    target_supply: float | None = None,
) -> ElasticityResult:
    """Estimate Q = k * P^(-e) via log-log OLS with seeded bootstrap CI."""
    if len(prices) != len(quantities):
        raise ElasticityError(
            f"prices ({len(prices)}) and quantities ({len(quantities)}) must have equal length"
        )
    n = len(prices)
    if n < 3:
        raise ElasticityError(
            f"At least 3 price/quantity observations are required for regression, got {n}"
        )
    if not (0.0 < confidence_level < 1.0):
        raise ElasticityError(
            f"confidence_level must lie in (0, 1), got {confidence_level}"
        )
    if n_bootstrap < 100:
        raise ElasticityError(f"n_bootstrap must be >= 100, got {n_bootstrap}")
    if target_supply is not None and (not math.isfinite(target_supply) or target_supply <= 0.0):
        raise ElasticityError(f"target_supply must be finite and positive, got {target_supply}")

    xs: list[float] = []
    ys: list[float] = []
    clean_prices: list[float] = []
    for i, (p, q) in enumerate(zip(prices, quantities)):
        if not math.isfinite(p) or p <= 0.0:
            raise ElasticityError(f"Price[{i}] must be finite and > 0, got {p!r}")
        if not math.isfinite(q) or q <= 0.0:
            raise ElasticityError(f"Quantity[{i}] must be finite and > 0, got {q!r}")
        clean_prices.append(float(p))
        xs.append(math.log(p))
        ys.append(math.log(q))

    elasticity, intercept, std_err, r_squared, _ = _fit_log_log_ols(xs, ys)
    scale_k = math.exp(intercept)

    rng = random.Random(seed)
    boot_estimates: list[float] = []
    for _ in range(n_bootstrap):
        indices = [rng.randrange(n) for _ in range(n)]
        bx = [xs[idx] for idx in indices]
        by = [ys[idx] for idx in indices]
        mean_bx = sum(bx) / n
        s_xx_b = sum((x - mean_bx) ** 2 for x in bx)
        if s_xx_b <= 1e-15:
            continue
        mean_by = sum(by) / n
        s_xy_b = sum((x - mean_bx) * (y - mean_by) for x, y in zip(bx, by))
        boot_estimates.append(-(s_xy_b / s_xx_b))

    if len(boot_estimates) < max(50, n_bootstrap // 2):
        raise ElasticityError(
            "Degenerate demand data: too many bootstrap resamples had identical prices"
        )

    boot_estimates.sort()
    alpha = 1.0 - confidence_level
    ci_low = _quantile_sorted(boot_estimates, alpha / 2.0)
    ci_high = _quantile_sorted(boot_estimates, 1.0 - alpha / 2.0)

    p_min, p_max = min(clean_prices), max(clean_prices)
    market_clearing_price: float | None = None
    revenue_max_price: float | None = None

    if target_supply is None:
        guidance = (
            "Unconstrained constant-elasticity demand Q = k * P^(-e) has no finite interior "
            "revenue-maximizing price; market-clearing price requires an explicit target_supply "
            "supported within observed price bounds."
        )
    elif elasticity <= 0.0:
        guidance = (
            f"Estimated elasticity ({elasticity:.4f}) is non-positive; upward-sloping demand "
            "does not support a downward-sloping market-clearing price."
        )
    elif r_squared < 0.5:
        guidance = (
            f"Model fit R^2={r_squared:.4f} (< 0.50) is too weak to support a reliable "
            "market-clearing price."
        )
    else:
        implied_p = math.pow(scale_k / target_supply, 1.0 / elasticity)
        if p_min <= implied_p <= p_max:
            market_clearing_price = implied_p
            guidance = (
                f"Supported market-clearing price P*={implied_p:.6f} at supply={target_supply:.2f} "
                f"lies within observed price range [{p_min:.4f}, {p_max:.4f}] (R^2={r_squared:.4f}). "
                "No unconstrained finite revenue-maximizing price exists under constant elasticity."
            )
        else:
            guidance = (
                f"Implied clearing price P*={implied_p:.6f} falls outside observed price support "
                f"[{p_min:.4f}, {p_max:.4f}]; omitted to avoid unsupported extrapolation."
            )

    return ElasticityResult(
        n_obs=n,
        elasticity=elasticity,
        scale_k=scale_k,
        standard_error=std_err,
        r_squared=r_squared,
        ci_low=ci_low,
        ci_high=ci_high,
        confidence_level=confidence_level,
        seed=seed,
        n_bootstrap=n_bootstrap,
        market_clearing_price=market_clearing_price,
        revenue_maximizing_price=revenue_max_price,
        guidance_note=guidance,
    )


def estimate_demand_elasticity_from_csv(
    path: str | Path,
    *,
    seed: int = 42,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    target_supply: float | None = None,
) -> ElasticityResult:
    """Load `price,quantity` rows from CSV and estimate demand elasticity."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise ElasticityError(f"Orders file not found: {file_path}")

    with file_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ElasticityError(f"Orders file {file_path} is empty")
        cols = {c.strip().lower(): c for c in reader.fieldnames}
        price_col = cols.get("price")
        qty_col = cols.get("quantity") or cols.get("qty") or cols.get("demand")
        if price_col is None or qty_col is None:
            raise ElasticityError(
                f"Orders file {file_path} must contain 'price' and 'quantity' columns"
            )

        prices: list[float] = []
        quantities: list[float] = []
        for row_num, row in enumerate(reader, start=2):
            try:
                p_val = float(row[price_col].strip())
                q_val = float(row[qty_col].strip())
            except (KeyError, ValueError, AttributeError) as exc:
                raise ElasticityError(
                    f"Invalid price/quantity at {file_path}:{row_num}"
                ) from exc
            prices.append(p_val)
            quantities.append(q_val)

    return estimate_demand_elasticity(
        prices,
        quantities,
        seed=seed,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        target_supply=target_supply,
    )
