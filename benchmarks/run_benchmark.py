"""Benchmark 100,000-bond valuation: naive loop vs NumPy batch (1 worker & multiprocessing)."""

from __future__ import annotations

import argparse
import ctypes
from datetime import date
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import time

import numpy as np

from bondengine.batch import (
    BatchMatrices,
    BatchRequest,
    BatchValuationResult,
    pack_batch_matrices,
    price_and_risk_matrices,
    price_portfolio_batch,
    price_portfolio_naive,
)
from bondengine.daycount import DayCountConvention
from bondengine.instruments import AmortizingBond, FixedRateBond, Frequency, ZeroCouponBond


def _total_ram_gb() -> float | None:
    system = platform.system()
    if system == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return round(stat.ullTotalPhys / (1024**3), 2)
    elif os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 2)
    return None


def _hash_batch_results(results: list[BatchValuationResult]) -> str:
    h = hashlib.sha256()
    for r in results:
        line = (
            f"{r.bond_id}|{r.settlement_date.isoformat()}|"
            f"{r.ytm:.12f}|{r.dirty_price:.8f}|{r.clean_price:.8f}|"
            f"{r.accrued_interest:.8f}|{r.macaulay_duration:.10f}|"
            f"{r.modified_duration:.10f}|{r.convexity:.10f}|{r.dv01:.10f}\n"
        )
        h.update(line.encode("utf-8"))
    return h.hexdigest()


def _generate_portfolio(n_bonds: int, seed: int) -> list[BatchRequest]:
    rng = random.Random(seed)
    reqs: list[BatchRequest] = []
    for i in range(n_bonds):
        kind = i % 3
        tenor_years = rng.choice([2, 3, 5, 7, 10])
        cpn = Decimal(f"0.0{rng.randint(2, 8)}{rng.randint(0, 9)}")
        ytm = round(0.025 + rng.random() * 0.06, 6)
        if kind == 0:
            bond = FixedRateBond(
                bond_id=f"BOND_{i:06d}",
                face_value=Decimal("1000"),
                coupon_rate=cpn,
                issue_date=date(2023, 1, 15),
                maturity_date=date(2023 + tenor_years, 1, 15),
                frequency=Frequency.SEMI_ANNUAL,
                day_count=DayCountConvention.ACT_ACT_ICMA,
            )
        elif kind == 1:
            bond = ZeroCouponBond(
                bond_id=f"BOND_{i:06d}",
                face_value=Decimal("1000"),
                issue_date=date(2023, 1, 15),
                maturity_date=date(2023 + tenor_years, 1, 15),
                day_count=DayCountConvention.ACT_ACT_ISDA,
            )
        else:
            bond = AmortizingBond(
                bond_id=f"BOND_{i:06d}",
                face_value=Decimal("1000"),
                coupon_rate=cpn,
                issue_date=date(2023, 1, 15),
                maturity_date=date(2023 + tenor_years, 1, 15),
                frequency=Frequency.ANNUAL,
                day_count=DayCountConvention.THIRTY_360_BOND_BASIS,
            )
        reqs.append(BatchRequest(bond=bond, ytm=ytm))
    return reqs


def _naive_matrix_loop(matrices: BatchMatrices, yields: np.ndarray) -> np.ndarray:
    """Naive Python loop over pre-packed cash flows for pure compute comparison."""
    n, m = matrices.cf_matrix.shape
    out = np.empty(n, dtype=np.float64)
    cfs = matrices.cf_matrix.tolist()
    exps = matrices.exp_matrix.tolist()
    freqs = matrices.freq.tolist()
    ys = yields.tolist()
    for i in range(n):
        f = freqs[i]
        base = 1.0 + ys[i] / f
        dirty = 0.0
        for j in range(m):
            cf = cfs[i][j]
            if cf != 0.0:
                dirty += cf * math.pow(base, -exps[i][j])
        out[i] = dirty
    return out


def run_benchmark(n_bonds: int = 100_000, seed: int = 42, workers: int | None = None) -> dict:
    settle = date(2024, 6, 15)
    worker_count = workers if workers is not None else min(8, max(2, os.cpu_count() or 2))

    print(f"Generating {n_bonds:,} deterministic bond requests (seed={seed})...")
    reqs = _generate_portfolio(n_bonds, seed)

    # 1. Pre-packed compute kernel comparison (pure Python loop vs NumPy vectorized)
    t_pack0 = time.perf_counter()
    sample_matrices = pack_batch_matrices([r.bond for r in reqs], settle)
    t_pack = time.perf_counter() - t_pack0
    yields = np.array([float(r.ytm) for r in reqs], dtype=np.float64)  # type: ignore[arg-type]

    t_k_naive0 = time.perf_counter()
    naive_dirty = _naive_matrix_loop(sample_matrices, yields)
    t_k_naive = time.perf_counter() - t_k_naive0

    t_k_vec0 = time.perf_counter()
    vec_out = price_and_risk_matrices(sample_matrices, yields)
    t_k_vec = time.perf_counter() - t_k_vec0
    max_kernel_diff = float(np.max(np.abs(naive_dirty - vec_out["dirty_price"])))

    # 2. Full end-to-end portfolio valuation (schedule + pack + price + risk)
    t_naive0 = time.perf_counter()
    res_naive = price_portfolio_naive(reqs, settle)
    t_naive = time.perf_counter() - t_naive0

    t_b1_0 = time.perf_counter()
    res_b1 = price_portfolio_batch(reqs, settle, workers=1, chunk_size=5000)
    t_b1 = time.perf_counter() - t_b1_0

    t_bm_0 = time.perf_counter()
    res_bm = price_portfolio_batch(reqs, settle, workers=worker_count, chunk_size=5000)
    t_bm = time.perf_counter() - t_bm_0

    hash_naive = _hash_batch_results(res_naive)
    hash_b1 = _hash_batch_results(res_b1)
    hash_bm = _hash_batch_results(res_bm)
    assert hash_b1 == hash_bm, "1-worker and multi-worker SHA-256 hashes must match!"

    summary = {
        "environment": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "logical_cores": os.cpu_count(),
            "ram_gb": _total_ram_gb(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "seed": seed,
            "n_bonds": n_bonds,
            "workers": worker_count,
        },
        "kernel_only_100k": {
            "pack_seconds": round(t_pack, 4),
            "naive_python_loop_seconds": round(t_k_naive, 4),
            "numpy_vectorized_seconds": round(t_k_vec, 4),
            "kernel_speedup_vs_naive": round(t_k_naive / t_k_vec, 2) if t_k_vec > 0 else None,
            "max_abs_dirty_diff": max_kernel_diff,
        },
        "end_to_end_100k": {
            "naive_scalar_seconds": round(t_naive, 4),
            "batch_1_worker_seconds": round(t_b1, 4),
            "batch_multi_worker_seconds": round(t_bm, 4),
            "batch_1_speedup_vs_naive": round(t_naive / t_b1, 2) if t_b1 > 0 else None,
            "batch_multi_speedup_vs_naive": round(t_naive / t_bm, 2) if t_bm > 0 else None,
            "throughput_bonds_per_sec_multi": round(n_bonds / t_bm, 1) if t_bm > 0 else None,
            "sha256_naive": hash_naive,
            "sha256_batch_1": hash_b1,
            "sha256_batch_multi": hash_bm,
            "hashes_match_1_vs_multi": hash_b1 == hash_bm,
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 100k-bond pricing throughput.")
    parser.add_argument("--n-bonds", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("out/benchmark_results.json"))
    args = parser.parse_args()

    result = run_benchmark(n_bonds=args.n_bonds, seed=args.seed, workers=args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
