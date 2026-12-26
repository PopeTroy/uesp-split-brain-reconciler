# UESP Split-Brain Reconciliation Engine

Deterministic fork and split-brain state reconciliation module for the **UESP PRCE Diagnostic** framework.

## Features
- Detects missing keys, conflicting values, and state divergence across two nodes (`node_a`, `node_b`)
- Computes `TTI`, `SHI`, and differential `Δ` telemetry
- Maps `Δ` to explicit resolution bands (`LOW_DRIFT`, `MID_DRIFT`, `HIGH_DRIFT`)
- Outputs a canonical reconciled state and deterministic SHA-256 audit hash

## Quick Start
```bash
python src/reconciler.py
pytest -v
