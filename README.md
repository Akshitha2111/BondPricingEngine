# High-Precision Bond Pricing Engine

Deterministic, high-throughput fixed-income pricing, risk analytics, zero-curve Z-spread, and demand-elasticity engine built in Python 3.12.

## Architecture & Scope

- **Instruments ([instruments.py](src/bondengine/instruments.py)):** `FixedRateBond`, `ZeroCouponBond`, `AmortizingBond` (principal repayments strictly summing to face value), and `CallableBond` (`yield_to_call` / `yield_to_worst`), with strict `ValidationError` checks.
- **Day Counts & Calendars ([daycount.py](src/bondengine/daycount.py), [calendar.py](src/bondengine/calendar.py)):** `30/360 Bond Basis`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, and `ACT/ACT ICMA` (regular periods plus short/long first/last stubs). Supports `unadjusted`, `following`, and `modified_following` adjustments and `T+k` settlement lags.
- **Schedules ([schedule.py](src/bondengine/schedule.py)):** Backward generation from maturity (and forward for last stubs), `annual` / `semi-annual` / `quarterly` / `monthly` frequencies, End-of-Month (EOM) pinning without clamping drift, and short/long stubs.
- **Pricing & YTM ([pricing.py](src/bondengine/pricing.py)):**
  - **Decimal vs float64:** Reference path runs in 28-digit `Decimal` (`ROUND_HALF_EVEN`), quantizes `dirty_price` and `accrued_interest` to `1e-8`, and computes `clean_price = dirty_price - accrued_interest` so `dirty = clean + accrued` holds strictly. The `float64` scalar and NumPy batch fast paths agree within `< 1e-7` on 1,000-face bonds while enabling vectorized 100k-bond valuation.
  - **YTM Solver:** Newton-Raphson with analytic derivative and bracketed bisection fallback (handling negative yields down toward `-frequency` and high yields).
- **Risk, Curve & Z-Spread ([risk.py](src/bondengine/risk.py), [curve.py](src/bondengine/curve.py)):** Macaulay duration, modified duration, convexity, and DV01 verified against central finite differences. `ZeroCurve` validates sorted positive tenors, sane rate bounds (`[-0.20, 1.00]`), and stale-date limits, using **linear interpolation** on zero rates and **flat extrapolation** outside `[min_tenor, max_tenor]`.
- **Batch & Multiprocessing ([batch.py](src/bondengine/batch.py)):** Packs heterogeneous schedules into padded `(N, M)` `float64` NumPy matrices and shards work deterministically across worker processes, guaranteeing identical SHA-256 hashes for `1` and `N` workers.

## Two Meanings of Price Elasticity

1. **Financial price elasticity (yield sensitivity):** How strongly bond price responds to yield changes, measured via Macaulay duration, modified duration, convexity, and DV01.
2. **Economic price elasticity of demand ([elasticity.py](src/bondengine/elasticity.py)):** How strongly investor demand responds to price, modeled under constant elasticity $Q = k P^{-e}$ via log-log OLS regression ($\ln Q = \ln k - e \ln P$) with standard error, $R^2$, and a seeded percentile bootstrap confidence interval (`random.Random(seed)`). Because unconstrained constant-elasticity revenue $R(P) = k P^{1-e}$ has no finite interior optimum for $e \ne 1$, a market-clearing price is reported only when an explicit `target_supply` is supported within observed prices.

## Measured 100,000-Bond Benchmarks

Measured with `benchmarks/run_benchmark.py` (`seed=42`, `100,000` mixed fixed/zero/amortizing bonds) on `Windows-11-10.0.26300-SP0`, Intel Core (`12` logical cores), `7.69 GB` RAM, `Python 3.12.0`, `NumPy 2.1.3`:

| Stage / Mode | Elapsed (s) | Speedup vs Naive | Notes |
| --- | ---: | ---: | --- |
| Pre-packed kernel: Naive Python loop | 0.8769 | 1.00x | Dirty price only |
| Pre-packed kernel: NumPy vectorized | 0.2580 | 3.40x | Price + 4 risk metrics; max diff `4.55e-13` |
| End-to-end 100k: Naive scalar loop | 27.8111 | 1.00x | Full schedules + price + risk |
| End-to-end 100k: NumPy batch (1 worker) | 13.2588 | 2.10x | Schedule packing dominates Python time |
| End-to-end 100k: NumPy batch (8 workers) | 4.5398 | 6.13x | `22,027.5 bonds/s`; hash matches 1-worker |

## Usage

### One-Command Execution (Docker or Make)

```bash
# Option A: Docker (builds and runs end-to-end on sample data, writing ./out)
docker build -t bondengine:0.1.0 . && docker run --rm -v "$(pwd)/out:/app/out" bondengine:0.1.0

# Option B: Makefile (Linux / macOS / WSL)
make install && make run
```

### Local Windows PowerShell Commands

```powershell
# Run tests
.\.venv\Scripts\python -m pytest -v

# Run end-to-end on sample data (< 2s) -> outputs out/results.csv, results.json, results.sha256, report.html
$env:PYTHONPATH = "src"
.\.venv\Scripts\python -m bondengine.cli --bonds data\sample_bonds.csv --curve data\sample_curve.csv --holidays data\sample_holidays.csv --orders data\sample_orders.csv --target-supply 1250 --out-dir out

# Run 100k-bond benchmark -> outputs out/benchmark_results.json
.\.venv\Scripts\python benchmarks\run_benchmark.py
```
