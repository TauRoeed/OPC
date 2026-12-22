# BCE mult held-out calibration (MVP n=120)

**Date:** 2026-12-12 17:03 (Asia/Jerusalem).
Split: **freeze = even seeds**, **validate = odd seeds** (CRN held-out).
Rule unchanged otherwise: well-spec ABSTAIN→DM; else BCE < mult·H(p).

Freeze ABSTAIN n=33, validate ABSTAIN n=29, freeze rows=60, valid rows=60.

## Sweep on freeze

| mult | freeze AB agree | freeze mean | freeze q90 | vs OPC q90 |
|---:|---:|---:|---:|---|
| 0.85 | 22/33 | +0.953 | +2.591 | PASS |
| 0.90 | 27/33 | +0.598 | +1.617 | PASS |
| 0.92 | 28/33 | +0.492 | +1.568 | PASS |
| 0.95 | 32/33 | +0.366 | +1.480 | PASS ← pick |
| 0.97 | 32/33 | +0.366 | +1.480 | PASS |
| 1.00 | 32/33 | +0.366 | +1.480 | PASS |
| 1.05 | 32/33 | +0.366 | +1.480 | PASS |

## Validate (odd seeds)

| mult | valid AB agree | valid mean | valid q90 | vs OPC |
|---:|---:|---:|---:|---|
| 0.95 | 29/29 | +0.345 | +0.957 | PASS |

## Lock recommendation

- Freeze-picked mult = **0.95** (freeze AB agree 32/33).
- Validate AB agree 29/29; full-grid AB agree 61/62; mean +0.356, q90 +1.422 vs OPC q90 +3.513.
- Protocol default **0.95** **confirmed**.
