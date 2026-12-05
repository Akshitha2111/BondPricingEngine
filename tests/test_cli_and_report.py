"""End-to-end CLI, static HTML report, and cross-worker determinism tests."""

from pathlib import Path
import json

import pytest

from bondengine.cli import main, run_pipeline
from bondengine.errors import MarketDataError, ValidationError


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_cli_end_to_end_and_worker_determinism(tmp_path: Path) -> None:
    out_1 = tmp_path / "out_1"
    out_2 = tmp_path / "out_2"

    rc1 = main(
        [
            "--bonds",
            str(DATA_DIR / "sample_bonds.csv"),
            "--curve",
            str(DATA_DIR / "sample_curve.csv"),
            "--holidays",
            str(DATA_DIR / "sample_holidays.csv"),
            "--orders",
            str(DATA_DIR / "sample_orders.csv"),
            "--workers",
            "1",
            "--seed",
            "42",
            "--target-supply",
            "1250",
            "--out-dir",
            str(out_1),
        ]
    )
    rc2 = main(
        [
            "--bonds",
            str(DATA_DIR / "sample_bonds.csv"),
            "--curve",
            str(DATA_DIR / "sample_curve.csv"),
            "--holidays",
            str(DATA_DIR / "sample_holidays.csv"),
            "--orders",
            str(DATA_DIR / "sample_orders.csv"),
            "--workers",
            "2",
            "--seed",
            "42",
            "--target-supply",
            "1250",
            "--out-dir",
            str(out_2),
        ]
    )

    assert rc1 == 0
    assert rc2 == 0

    hash1 = (out_1 / "results.sha256").read_text(encoding="utf-8").strip()
    hash2 = (out_2 / "results.sha256").read_text(encoding="utf-8").strip()
    assert len(hash1) == 64
    assert hash1 == hash2

    assert (out_1 / "results.csv").read_text(encoding="utf-8") == (
        out_2 / "results.csv"
    ).read_text(encoding="utf-8")

    j1 = json.loads((out_1 / "results.json").read_text(encoding="utf-8"))
    assert j1["portfolio_summary"]["bond_count"] == 8
    assert j1["elasticity"] is not None
    assert j1["elasticity"]["market_clearing_price"] is not None

    html_text = (out_1 / "report.html").read_text(encoding="utf-8")
    assert hash1 in html_text
    assert "Financial price elasticity" in html_text
    assert "Economic price elasticity of demand" in html_text


def test_cli_json_input_and_error_handling(tmp_path: Path) -> None:
    json_bonds = tmp_path / "bonds.json"
    json_bonds.write_text(
        json.dumps(
            [
                {
                    "bond_id": "J1",
                    "bond_type": "fixed_rate",
                    "face_value": "100",
                    "coupon_rate": "0.05",
                    "issue_date": "2024-01-15",
                    "maturity_date": "2026-01-15",
                    "frequency": 2,
                    "day_count": "ACT/ACT ICMA",
                    "ytm": 0.05,
                }
            ]
        ),
        encoding="utf-8",
    )
    out = tmp_path / "json_out"
    rc = main(["--bonds", str(json_bonds), "--valuation-date", "2025-01-15", "--out-dir", str(out)])
    assert rc == 0
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert res["bonds"][0]["clean_price"] == "100.00000000"

    # Missing valuation date when no curve supplied raises ValidationError
    with pytest.raises(ValidationError):
        run_pipeline(bonds_path=json_bonds, out_dir=tmp_path / "no_date")

    # Stale curve fails with non-zero exit code via CLI
    rc_stale = main(
        [
            "--bonds",
            str(DATA_DIR / "sample_bonds.csv"),
            "--curve",
            str(DATA_DIR / "sample_curve.csv"),
            "--valuation-date",
            "2025-03-01",
            "--max-stale-days",
            "7",
            "--out-dir",
            str(tmp_path / "stale_out"),
        ]
    )
    assert rc_stale == 2

    with pytest.raises(MarketDataError):
        run_pipeline(
            bonds_path=DATA_DIR / "sample_bonds.csv",
            curve_path=DATA_DIR / "sample_curve.csv",
            valuation_date=json.loads(
                '{"d": "2025-03-01"}'
            )["d"]
            and __import__("datetime").date(2025, 3, 1),
            max_stale_days=7,
            out_dir=tmp_path / "stale2",
        )
