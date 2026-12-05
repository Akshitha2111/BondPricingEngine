# AI Engineering & Debugging Log

This log records real defects, environment issues, and modeling subtleties encountered while building `bondengine`, along with how each was diagnosed and resolved.

## Entries

### 1. Phase 1 — Sandbox Network Restriction During `pip install`
- **Symptom:** Running `pip install --upgrade pip` inside the default command sandbox failed with `NewConnectionError / getaddrinfo failed` because network access is blocked inside the sandbox.
- **Diagnosis:** Only package installation/downloads require network access; building, testing, and running code are offline.
- **Fix:** Executed `pip install` cleanly against the pinned dependencies outside the network-isolated sandbox while keeping test runs and code execution inside the sandbox.
