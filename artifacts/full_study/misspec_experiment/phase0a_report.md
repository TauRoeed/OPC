# Phase 0a report — oracle gates (misspec-DR-v1)

Date: 2026-10-11  
Scope: `ml` × seeds `{200,201,202}` × bias `{none, high}` × kinds `{rstar, nc1, pl}` × γ ∈ `{0, 0.25, 0.5, 1, 2}`  
Spec: `s=1, m=4, psi=tanh`  
Artifacts: `phase0a_oracles.csv`, `phase0a_gates.json`, `phase0a_summary.csv`

## Verdict

**PASS — do not abort.**

| Choice | Value |
|---|---|
| residual family | **rstar** |
| γ\* | **0.5** |
| feature cell | **high** (combined-high) |
| datasets in scope | **ml** (anime deferred — Phase 0b) |

`none` is preferred by the lock when both pass; on `none`, rstar never clears G3+G4 together (headroom needs γ≥0.5, which then drifts the logger >1 pt). On `high`, γ\*=0.5 clears G1–G5.

## Gates at the chosen cell (`rstar` × `high` × γ=0.5)

| Gate | Criterion | Result (3 calib seeds) |
|---|---|---|
| G1 | ≥20% argmax flip | mean flip **0.91** |
| G2 | ΔΔ_proj ≥ 2.5 pt | mean **6.53**, min **6.19** |
| G3 | value−logger ≥ 9 pt | mean headroom **22.2** pt |
| G4 | \|Δ V_logger\| ≤ 1 pt; ESS ±20% | max \|drift\| **0.91** pt; ESS ok (T frozen) |
| G5 | NC1 \|ΔΔ_proj\| ≤ 0.5 at γ\* | mean 0.23, max abs **0.34** |

## Notes

- Placebo `pl` at high/γ=0.5 widens Δ_proj by only ~2.1 pt (below G2); at γ=1.0 it passes G2 but is not the identifying family.
- NC1 at high stays near-null for Δ_proj until γ=2 (where it spuriously passes G2) — at γ\* it is the intended null.
- Logger T is frozen (T_log identical to γ=0 within seed); ESS of 1/pscore matches.
- Best-item CTR drifts up with γ (recorded in the oracle CSV); reference CTR stays at 0.05 after offset′.
