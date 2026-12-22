# Cookbook v1 — full MVP under rate-adjusted BCE ABSTAIN

**Date:** 2026-12-12 16:42 (Asia/Jerusalem).
**Grid:** harden2 W0_smallN+SA_capflip ×30 + mvp_rest 6 cells ×10 = **n=120**.

**ABSTAIN rule:** well-spec (`family=none`, `bias=none`) → keep DM; else ship `nll_mlp64` iff SELECT BCE < **0.95 · H(p)** (p = SELECT click rate). CAPACITY still ⇒ `nll_mlp64` (no OPC).

ABSTAIN proxy vs oracle: **61/62** (98%).

## Per cell

| cell | n | mean±se | **q90** | OPC q90 | ships | ABSTAIN | AB agree |
|---|---:|---:|---:|---:|---|---:|---:|
| Noise_high | 10 | +0.043±0.032 | **+0.146** | +2.357 | {'nll_mlp64': 10} | 1 | 1/1 |
| Rstar_high | 10 | +0.000±0.000 | **+0.000** | +2.770 | {'nll_mlp64': 10} | 5 | 5/5 |
| Rstar_persist | 10 | +0.634±0.233 | **+1.914** | +2.067 | {'nll_mlp64': 1, 'opc': 8, 'opc_mlp64': 1} | 1 | 1/1 |
| SA_capflip | 30 | +0.298±0.196 | **+0.286** | +5.217 | {'nll_mlp64': 28, 'opc': 2} | 17 | 17/17 |
| SA_null | 10 | +0.486±0.231 | **+0.837** | +2.512 | {'opc': 3, 'nll_mlp64': 7} | 7 | 6/7 |
| ST_lowESS | 10 | +0.000±0.000 | **+0.000** | +4.150 | {'nll_mlp64': 10} | 1 | 1/1 |
| W0_midN | 10 | +0.127±0.096 | **+0.391** | +0.962 | {'dm': 8, 'opc': 2} | 7 | 7/7 |
| W0_smallN | 30 | +0.694±0.125 | **+1.551** | +0.824 | {'dm': 23, 'opc': 6, 'opc_mlp64': 1} | 23 | 23/23 |

## Panels

| panel | n | mean±se | q90 | OPC q90 |
|---|---:|---:|---:|---:|
| F | 60 | +0.555±0.087 | +1.551 | +1.180 |
| N | 60 | +0.156±0.099 | +0.013 | +4.941 |
| all | 120 | +0.356±0.068 | +1.422 | +3.513 |

- vs always-OPC **mean**: PASS (cook +0.356 / OPC +1.610 / DM +2.456)
- vs always-OPC **q90**: PASS (cook +1.422 / OPC +3.513)

## Rate-adjusted threshold note

Logged click rate ≠ env.ctr (0.05): well-spec ≈0.23, SoftAND-high ≈0.09. Using empirical SELECT p inside H(p) with mult=0.95 recovers the absolute≈0.30 cut on SA_capflip. Well-spec ABSTAIN→DM is required: raw 0.95·H alone false-ships NLL on W0_midN (BCE slightly under H but true CTR worse).

## Solidity

- **Solid design claim (MVP):** rate-adjusted BCE + well-spec gate matches oracle on ABSTAIN 61/62; beats always-OPC on mean and q90 over n=120.
- **F-panel caveat:** F q90 can still exceed always-OPC F q90 (W0 residual regret); N-panel is where the cookbook wins big.
- **One miss:** SA_null 6/7 ABSTAIN — single seed disagree under BCE.
- Before LOCK on a new dataset: re-estimate `bce_mult` on a held-out chamber; keep the well-spec gate as protocol (not tuned).

Long: `cookbook_v1_bce_mvp_long.csv`. Harden2 detail: `cookbook_v1_harden_SUMMARY.md`.
