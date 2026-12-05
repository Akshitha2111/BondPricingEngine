# AI Engineering & Debugging Log

This log records real defects, environment issues, and modeling subtleties encountered while building `bondengine`, along with how each was diagnosed and resolved.

## Entries

### 1. Phase 1 — Sandbox Network Restriction During `pip install`
- **Symptom:** Running `pip install --upgrade pip` inside the default command sandbox failed with `NewConnectionError / getaddrinfo failed` because network access is blocked inside the sandbox.
- **Diagnosis:** Only package installation/downloads require network access; building, testing, and running code are offline.
- **Fix:** Executed `pip install` cleanly against the pinned dependencies outside the network-isolated sandbox while keeping test runs and code execution inside the sandbox.

### 2. Phase 2 — Non-EOM Month-End Clamping Drift in Period Stepping
- **Symptom:** Stepping sequentially backward by `-step_months` from a 30-day month (e.g., April 30 when `eom_rule=False`) would clamp a 31st-of-month anchor (e.g., July 31) down to 30 and lose day `31` on subsequent steps (January 30 instead of January 31).
- **Diagnosis:** Sequential date chaining propagates temporary month-length clamping across the grid.
- **Fix:** Replaced chained stepping with `add_months(anchor, -k * step_months, eom_rule=eom_rule)` in both `daycount._icma_notional_subperiods` and `schedule._generate_backward_grid` / `_generate_forward_grid`, preserving the true anchor day across all periods.

### 3. Phase 5 — Scalar vs NumPy Pairwise Summation ULP Difference in 100k Hash
- **Symptom:** In the 100,000-bond benchmark, `sha256_batch_1` and `sha256_batch_multi` (8 workers) matched identically, while `sha256_naive` differed despite `max_abs_dirty_diff == 4.55e-13`.
- **Diagnosis:** Python's scalar loop accumulates left-to-right whereas NumPy's `sum(axis=1)` uses pairwise summation, causing ~1e-13 float64 differences that occasionally flip an 8-decimal rounding boundary (`1e-8`) across 100,000 bonds.
- **Fix:** Documented the IEEE-754 summation difference, verified parity within `1e-7` against the `Decimal` reference path, and ensured `price_portfolio_batch` uses identical fixed chunk slicing for 1 and `N` workers so parallel runs stay bitwise identical.

### 4. Phase 6 — Sample Dataset Market-Price Scale & Amortizing Remaining Par
- **Symptom:** During the first end-to-end CLI test on `data/sample_bonds.csv`, `EURO_LONG_STUB` (`face_value=1000`) had `market_price=97.85` (percentage-of-par quote) and `AMORT_CUSTOM` had `market_price=995.50` even though `200` of its `1000` principal had already amortized on `2025-01-15`, yielding a spurious `-7.49%` YTM.
- **Diagnosis:** Prices in `sample_bonds.csv` are in currency units matching `face_value` (`1000`), and `AMORT_CUSTOM` only had `800` remaining principal after `2025-01-15`.
- **Fix:** Updated `EURO_LONG_STUB` to `978.50` and `AMORT_CUSTOM` to `805.00` in `data/sample_bonds.csv` while keeping explicit negative-yield tests in `tests/test_pricing.py` and `tests/test_properties.py`.

### 5. Phase 6 — Docker Image Editable Install Without Build Isolation Network
- **Symptom:** Inspecting `Dockerfile` showed `pip install --no-deps -e .` would invoke PEP 517 build isolation (`setuptools`) during `docker build`, even though `PYTHONPATH=/app/src` already resolves the `bondengine` package directly.
- **Diagnosis:** Keeping `-e .` added an unnecessary build-time dependency on `setuptools` inside the container.
- **Fix:** Removed the redundant editable install step from `Dockerfile` and `Makefile` `install`, relying cleanly on `PYTHONPATH=/app/src` and strictly pinned `requirements.txt` / `requirements-dev.txt`.
