# Yubi Engineering Campus Challenge — Problem 1 Submission

- **Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
- **Candidate Name:** Seelam Akshitha
- **Institution & Roll Identifier:** VIT-AP Amaravati | 23BCE9656
- **GitHub Repository Link:** https://github.com/Akshitha2111/BondPricingEngine
- **Target Commit Hash:** 004173f856471a6459adec369782dc62e80295b5

## 1. Problem Definition
Institutional bond desks require a deterministic, high-throughput engine to price single bonds and large portfolios from term-sheet conventions, holiday calendars, zero curves, and investor order books. The system must compute dirty/clean prices, accrued interest, yield-to-maturity (YTM), Z-spread, financial yield sensitivities (duration, convexity, DV01), and economic price elasticity of demand while rejecting invalid or stale inputs loudly.

## 2. Solution Approach
**User Flow (Step-by-Step):**
1. Provide input files (`bonds` CSV/JSON, optional `curve`, `holidays`, and `orders` CSVs) and valuation parameters (`--valuation-date`, `--workers`, `--seed`).
2. Validate bond terms, curve tenors/staleness, holiday dates, and order observations strictly before any calculation.
3. Generate backward/forward cash-flow schedules with EOM pinning, stub rules, and business-day rolls.
4. Price instruments and compute YTM, Z-spread, and risk sensitivities (`Decimal` reference or NumPy `float64` batch).
5. Estimate demand elasticity via log-log OLS and seeded bootstrap, then write canonical CSV/JSON, a SHA-256 digest, and `out/report.html`.

**Trade-off & Rationale:** Separating a 28-digit `Decimal` reference path (`ROUND_HALF_EVEN`) from a vectorized `float64` NumPy path preserves exact monetary auditability for single instruments while enabling high-throughput portfolio valuation.

## 3. User Interface Design
The engine provides a reproducible CLI (`bondengine.cli`) and a zero-framework static HTML report (`out/report.html`). The report displays portfolio KPIs, the canonical SHA-256 digest, a per-bond valuation/risk table explicitly contrasting **financial price elasticity** (duration, convexity, DV01) with **economic price elasticity of demand** ($Q = kP^{-e}$), the zero curve, and bootstrap elasticity confidence intervals.

## 4. System Architecture and Technical Approach
- [calendar.py](src/bondengine/calendar.py) & [daycount.py](src/bondengine/daycount.py): `unadjusted`, `following`, `modified_following` rolls; `T+k` settlement lags; six day counts (`30/360 Bond Basis`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, and period/stub-aware `ACT/ACT ICMA`).
- [instruments.py](src/bondengine/instruments.py) & [schedule.py](src/bondengine/schedule.py): Frozen validated dataclasses (`FixedRateBond`, `ZeroCouponBond`, `AmortizingBond`, `CallableBond`), backward/forward grid generation, EOM pinning, short/long stubs, and exact principal sum invariants.
- [pricing.py](src/bondengine/pricing.py) & [risk.py](src/bondengine/risk.py): `dirty = clean + accrued` accounting, Newton-Raphson YTM/YTC/YTW solver with bracketed bisection fallback, Macaulay/modified duration, convexity, and DV01.
- [curve.py](src/bondengine/curve.py) & [elasticity.py](src/bondengine/elasticity.py): Sorted-tenor curve validation with stale-date rejection, linear zero-rate interpolation, flat extrapolation, Z-spread solver, and log-log OLS + seeded percentile bootstrap CI (`random.Random(seed)`).
- [batch.py](src/bondengine/batch.py) & [determinism.py](src/bondengine/determinism.py): Padded `(N, M)` `float64` NumPy matrices, chunked `ProcessPoolExecutor`, and sorted-key SHA-256 serialization.

## 5. Invariants, Concurrency and Edge Conditions
Verified invariants (66 unit, reference, and Hypothesis property tests): price falls strictly as yield rises; convexity $\ge 0$; coupon-date par pricing when `yield == coupon`; `dirty == clean + accrued`; `price -> yield -> price` round-trips within `1e-9`; `Decimal` vs `float64` parity within `1e-7`; analytic risk matching central finite differences; and amortizing principal summing strictly to face value.

Concurrency determinism: `price_portfolio_batch` partitions inputs into fixed-size chunks regardless of `workers` and merges results by chunk index, producing identical SHA-256 digests across `1`, `2`, `4`, and `8` workers. Targeted edge cases include Feb 29 leap years, EOM clamping without drift, short/long stubs, holiday month-end rolls, negative/high yields, single remaining cash flow, and typed errors (`ValidationError`, `MarketDataError`, `ConvergenceError`, `ElasticityError`).

## 6. Empirical Benchmarks & Performance Metrics
Measured with `benchmarks/run_benchmark.py` (`seed=42`, `100,000` mixed fixed/zero/amortizing bonds, no hardcoded values) on Windows 11, Intel Core (`12` logical cores), `7.69 GB` RAM, `Python 3.12.0`, `NumPy 2.1.3`:
- **Pre-packed compute kernel (100k bonds):** Naive Python loop `0.8769 s` vs NumPy vectorized `0.2580 s` (`3.40x` speedup, max dirty price diff `4.55e-13`).
- **End-to-end 100k bonds (schedules + pricing + 4 risk metrics):** Naive scalar loop `27.8111 s`; NumPy 1-worker `13.2588 s` (`2.10x`); NumPy 8-worker `4.5398 s` (`6.13x`, `22,027.5 bonds/s`), with identical 1-worker and 8-worker SHA-256 digests (`eca5c17b...44e6f00`).

## 7. Trade-Off Analysis & Scalability Limits
Dense `(N, M)` padding simplifies SIMD vectorization at the cost of memory proportional to longest maturity (`30Y` monthly = `360` columns $\approx 2.88\text{ GB}$ at `1,000,000` bonds). At 10× scale (1M bonds), single-process Python schedule generation (`11.28 s` per 100k) and IPC pickling dominate runtime; remediation would stream chunks without full materialization, cache shared schedule grids, and vectorize date offsets.

## 8. AI Assistance Audit Log (Mandatory)
Built with **Antigravity** (Google DeepMind AI coding assistant powered by Gemini). All financial formulas, ISDA/ICMA conventions, invariants, and benchmark figures were independently verified via tests. Real bugs caught and documented in [AI_LOG.md](AI_LOG.md): non-EOM day-31 clamping drift when chaining month shifts (fixed via `-k * step_months` anchor offsets), scalar vs NumPy pairwise summation 1-ulp hash boundary flips at 100k scale, sample amortizing bond remaining-par price scaling, and redundant editable-install build isolation in `Dockerfile`.
