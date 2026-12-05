# High-Precision Bond Pricing Engine

Deterministic, high-throughput fixed-income pricing, risk, yield-curve, and demand-elasticity engine built in Python 3.12.

## Project Status

- **Phase 1 (Current):** Repository structure, pinned Python 3.12 environment, `Dockerfile`, `Makefile`, documentation scaffolds, and smoke tests.
- **Upcoming Phases:**
  - Phase 2: Day counts, holiday calendars, instruments, backward schedules.
  - Phase 3: `Decimal` reference pricing, `float64` fast path, YTM solver.
  - Phase 4: Risk analytics, zero-curve interpolation, Z-spread, demand elasticity.
  - Phase 5: NumPy vectorized batch engine, multiprocessing, 100k-bond benchmarks.
  - Phase 6: CLI, static HTML report, determinism hashing, Hypothesis hardening.

## Quick Start (Current Phase)

```bash
python -m venv .venv
# Linux/macOS: .venv/bin/pip install --no-deps -r requirements.txt -r requirements-dev.txt
# Windows:     .venv\Scripts\pip install --no-deps -r requirements.txt -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

## Two Meanings of Price Elasticity

1. **Financial price elasticity (yield sensitivity):** How strongly bond price responds to yield changes, quantified via Macaulay duration, modified duration, convexity, and DV01.
2. **Economic price elasticity of demand:** How strongly investor quantity demanded responds to price changes ($Q = k P^{-e}$), estimated from order data via log-log OLS regression with standard error, $R^2$, and a seeded bootstrap confidence interval.
