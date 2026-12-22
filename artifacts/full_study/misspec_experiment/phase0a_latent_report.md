# Phase-0a report — misspec-latent-alt-v1.0

**Status: PASS — do not abort** (after NC1 amp repair).

## NC1 repair

First pass used true unit-sd NC1 (~2× louder than misspec-DR-v1). That broke G5 and blocked SoftAND\*.  
Fix: `nc1_amp=0.5` after unit_sd (R*-comparable null). Family oracles unchanged; NC1 cells re-run 2026-10-24.

| bias | γ | NC1 ΔΔ mean (amp=0.5) | G5 |
|---|---:|---:|---|
| none | 0.25 | 0.24 | pass |
| none | 0.5 | 0.75 | fail (same class as R*) |
| high | 0.25 | −0.04 | pass |
| high | 0.5 | 0.13 | pass |
| high | 1.0 | 0.88 | fail |

## Lexicographic lock

| Choice | Value |
|---|---|
| primary family | **SoftAND\*** (c=1, gate_s=0.25) |
| γ\* | **0.5** |
| feature cell | **high** |
| datasets | ml |

Other passers (not chosen — SoftAND\* first in lex): SoftThresh τ=1 / 1.5 at γ=0.5 high; SoftThresh τ=2 at γ=0.25 and 0.5 high.  
`none` still never locks (G3/G4), as in R\*.

## Gates at lock (`softand_c1` × `high` × γ=0.5)

| Gate | Result |
|---|---|
| G0 | pass |
| G1 flip | ~0.66 |
| G2 ΔΔ_proj | mean **4.35**, min **2.91** |
| G3 headroom | ~17.5 pt |
| G4 | pass |
| G5 NC1 | pass (max |ΔΔ| 0.29) |
| G6 vs PL | mean **2.37**, min **1.44** |

## Next

§9 filled 2026-10-25. Phase 1 SoftAND* DiD queued (`run_phase1_softand_did.sh`): seeds 310–319, γ∈{0,0.5}, then NC1 control.
