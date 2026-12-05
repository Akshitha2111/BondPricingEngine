# Yubi Engineering Campus Challenge — Problem 1 Submission

- **Problem:** High-Precision Bond Pricing Engine
- **Name:** `Seelam Akshitha`
- **College & Roll Number:** `VIT AP-Amaravati , 23BCE9656`
- **Repository Link:** `https://github.com/Akshitha2111/BondPricingEngine`
- **Commit SHA:** `004173f856471a6459adec369782dc62e80295b5`

## 1. Problem Definition
Institutional bond desks require an engine that prices single bonds and large portfolios deterministically from term-sheet conventions, holiday calendars, zero curves, and investor demand orders. Outputs must include dirty/clean prices, accrued interest, yield-to-maturity (YTM), Z-spread, financial yield sensitivities (duration, convexity, DV01), and economic demand elasticity, while rejecting invalid or stale inputs loudly.

## 2. Solution Approach
We separate an auditable 28-digit `Decimal` reference path (`ROUND_HALF_EVEN`) from a vectorized `float64` NumPy batch fast path. Analysts pricing single instruments get exact decimal accounting; portfolio runs scale via padded `(N, M)` cash-flow matrices across processes. Trade-offs: padding irregular schedules wastes modest memory on mixed-tenor batches, and continuous curve compounding avoids negative-rate domain singularities unless periodic compounding is explicitly selected.

## 3. UI Design
The interface pairs a deterministic CLI (`bondengine.cli`) with a zero-framework static HTML report (`out/report.html`) alongside canonical CSV/JSON/SHA-256 artifacts. The report highlights KPIs (total dirty/clean/accrued value, portfolio DV01, SHA-256 digest), a per-bond valuation and risk table contrasting **financial price elasticity** against **economic price elasticity of demand**, the zero curve, and bootstrap elasticity diagnostics.

## 4. System Architecture and Technical Approach
- `calendar.py` & `daycount.py`: Implements `unadjusted`, `following`, and `modified_following` rolls, `T+k` settlement lags, and six day counts (`30/360 Bond Basis`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, and period/stub-aware `ACT/ACT ICMA`).
- `instruments.py` & `schedule.py`: Validates `FixedRateBond`, `ZeroCouponBond`, `AmortizingBond` (exact principal sum invariant), and `CallableBond` (`YTC`/`YTW`), generating backward/forward grids with EOM pinning and short/long stubs.
- `pricing.py` & `risk.py`: Computes `dirty = clean + accrued`, analytic Macaulay/modified duration, convexity, DV01, and solves YTM via Newton-Raphson with bracketed bisection fallback.
- `curve.py` & `elasticity.py`: Validates sorted curves and stale dates, linearly interpolates zero rates with flat extrapolation, solves Z-spread, and fits $Q = kP^{-e}$ via log-log OLS with seeded percentile bootstrap confidence intervals.
- `batch.py` & `determinism.py`: Packs schedules into `(N, M)` float64 NumPy matrices, runs chunked `ProcessPoolExecutor` valuation, and emits sorted-key canonical JSON with SHA-256 digests.

## 5. Invariants, Concurrency and Edge Conditions
Tested invariants (66 unit, reference, and Hypothesis property tests): price falls monotonically with yield; convexity $\ge 0$; coupon-date par pricing when `yield == coupon`; `dirty == clean + accrued`; `price -> yield -> price` round-trips within `1e-9`; `Decimal` vs `float64` parity within `1e-7`; analytic risk matching central finite differences; and amortizing principal summing strictly to face value.

Concurrency determinism: `price_portfolio_batch` uses fixed-size input slicing regardless of `workers` count and reassembles chunks strictly by index, yielding bitwise-identical SHA-256 hashes across `1`, `2`, `4`, and `8` workers. Edge cases handled: Feb 29 leap years, EOM clamping without drift, long/short stubs, holiday rolls across month-end, negative/high yields, one remaining cash flow, and explicit domain errors (`ValidationError`, `MarketDataError`, `ConvergenceError`, `ElasticityError`).

## 6. Benchmarks
Measured via `benchmarks/run_benchmark.py` (`seed=42`, `100,000` mixed fixed/zero/amortizing bonds) on Windows 11, Intel Core (`12` logical cores), `7.69 GB` RAM, `Python 3.12.0`, `NumPy 2.1.3`:
- **Pre-packed compute kernel (100k bonds):** Naive Python loop `0.8769 s` vs NumPy vectorized `0.2580 s` (`3.40x` speedup, max dirty price diff `4.55e-13`).
- **End-to-end 100k bonds (schedules + pricing + 4 risk metrics):** Naive scalar loop `27.8111 s`; NumPy 1-worker `13.2588 s` (`2.10x`); NumPy 8-worker `4.5398 s` (`6.13x`, `22,027.5 bonds/s`), with identical 1-worker and 8-worker SHA-256 digests (`eca5c17b...44e6f00`).

## 7. Trade-offs and Limits at 10x Scale
At 1,000,000 bonds, Python schedule construction (`11.28 s` per 100k single-threaded) and IPC pickling become the primary bottleneck, while dense `(N, M)` padding scales memory linearly with maximum maturity periods (`30Y` monthly = `360` columns $\approx 2.88\text{ GB}$ at 1M rows). Scaling 10x would benefit from caching shared coupon grids, streaming chunks (avoiding full-portfolio materialization), and shifting schedule generation into vectorized NumPy date offsets or Cython.

## 8. AI Assistance Audit Log
AI assistance accelerated boilerplate scaffolding, test matrix expansion, and documentation drafting, while all financial formulas, day-count rules, invariants, and benchmark numbers were verified independently against ISDA/ICMA definitions and local test runs. Real defects caught and logged in `AI_LOG.md`: sandbox offline `pip` restriction, non-EOM day-31 clamping drift across chained months, scalar vs NumPy pairwise summation 1-ulp hash drift at 100k scale, amortizing sample bond remaining-par price scale, and redundant editable-install build isolation in Docker.
