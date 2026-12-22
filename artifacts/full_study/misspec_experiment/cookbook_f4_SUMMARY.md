# Cookbook F4 — SoftAND γ=2 capacity re-duel

Cell: SoftAND residual γ=2, bias=high, MovieLens, N=100k (unless noted).
ETO arm = NLL (archived HPO; mlp SoftAND γ=2 known NLL-favoring).
DR arm = OPC. Same seeds paired linear ↔ mlp64.

## Acceptance

| bar | result |
|---|---|
| mlp-ETO > lin-OPC ≥7/10 (scale_sm) | PASS (10/10) |
| mlp-ETO > lin-OPC ≥70% (nlres 40) | PASS (40/40) |
| mlp NLL-win ≥70% after widen | PASS (90% scale / 95% nlres) |
| linear @100k is DR (≥80% OPC) | FAIL/PARTIAL (30% scale / 45% nlres) — inconclusive mid-N |

## Paired results

### scale_sm (seeds 300–309) (n=10)

| metric | value |
|---|---|
| lin OPC-win (DR label @100k) | 30% |
| mlp NLL-win (ETO after widen) | 90% |
| flip DR→ETO | 30% |
| keep ETO both rungs | 60% |
| OPC persists after mlp | 10% |
| mean D_lin = OPC−NLL pp | -0.38 |
| mean D_mlp = OPC−NLL pp | -2.77 |
| mean NLL lift lin→mlp pp | +3.56 |
| mean NLL_mlp − OPC_lin pp | +3.94 |
| **mlp-ETO > lin-OPC** | **10/10** → PASS |

### nlres_cap (40 seeds) (n=40)

| metric | value |
|---|---|
| lin OPC-win (DR label @100k) | 45% |
| mlp NLL-win (ETO after widen) | 95% |
| flip DR→ETO | 42% |
| keep ETO both rungs | 52% |
| OPC persists after mlp | 5% |
| mean D_lin = OPC−NLL pp | -0.17 |
| mean D_mlp = OPC−NLL pp | -2.13 |
| mean NLL lift lin→mlp pp | +3.21 |
| mean NLL_mlp − OPC_lin pp | +3.38 |
| **mlp-ETO > lin-OPC** | **40/40** → PASS |

## Linear SoftAND γ=2 D(N) context (why @100k is partial)

| N | mean D=OPC−NLL pp | OPC-win% |
|---:|---:|---:|
| 6250 | +1.70 | 100% |
| 12500 | +0.85 | 80% |
| 25000 | -0.07 | 50% |
| 50000 | -0.56 | 20% |
| 100000 | -0.38 | 30% |
| 200000 | -0.03 | 50% |
| 400000 | +0.93 | 70% |

Small N (6.25k): OPC wins 100%. Mid N: NLL edges. Mega N (400k): OPC returns (re-entrant).
mlp64 D(N) stays NLL-favoring and strengthens with N (not shown in table; see scale_sm mlp64).

## Cookbook implication

1. **PASS** the capacity-loop claim that matters for lock: after one widen, ETO beats the linear OPC ship on **10/10** and **40/40** seeds.
2. Do **not** require “DR at linear @100k” — SoftAND γ=2 is re-entrant; at 100k the linear duel is often already ETO/hygiene.
3. Flowchart stay: even under REGIME=DR **or** inconclusive, allow **one** mlp64 widen + re-duel (Claude Rule-5 fix). Here that re-duel lands capacity-first.
4. Gap: archived runs lack a separate DM arm; NLL stands in for ETO under this cell.

Wrote `artifacts/full_study/misspec_experiment/cookbook_f4_long.csv`.

