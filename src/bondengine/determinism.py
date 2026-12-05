"""Canonical serialization and SHA-256 hashing for deterministic outputs."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def format_fixed(value: float | None, decimals: int = 8) -> str | None:
    """Format finite float deterministically at fixed decimal places."""
    if value is None:
        return None
    # Normalize -0.0 to 0.0 before formatting
    normalized = 0.0 if abs(value) < 0.5 * (10.0 ** (-decimals - 2)) else value
    return f"{normalized:.{decimals}f}"


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize `payload` into canonical UTF-8 JSON bytes (sorted keys, compact)."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return text.encode("utf-8")


def canonical_sha256(payload: Any) -> str:
    """Return SHA-256 hex digest of canonical JSON representation of `payload`."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
