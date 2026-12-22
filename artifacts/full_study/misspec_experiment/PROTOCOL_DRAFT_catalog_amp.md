# DRAFT — C3 catalog-aware residual amp

**Status:** EXECUTED 2026-11-01 — **FAIL both modes** (`sqrt_na`, `na_025`). Do not adopt. Next: C2.  
**Question:** After unit-sd over the full \(n_U\times n_A\) grid, large catalogs dilute φ relative to ml. Does boosting residual loudness by catalog size recover ml-like \(\Delta\Delta_{\mathrm{proj}}\) / gates **without** shrinking the catalog (C1 / mlsize)?

## Mechanism

φ is unit-sd over all pairs. On larger \(n_A\), the same γ injects relatively less projectable gap into affine-bilinear oracles (and extrema dilute). C3 multiplies φ **after** unit-sd by a catalog factor anchored at ml:

\[
\mathrm{amp} = \sqrt{n_A / n_A^{\mathrm{ml}}}, \quad n_A^{\mathrm{ml}}=3533
\]

(`catalog_amp_mode=sqrt_na`). Fallback mode if overshoot: `na_025` \(=(n_A/n_A^{\mathrm{ml}})^{1/4}\).

Expected amps (`sqrt_na`): ml 1.00 · anime ≈1.75 · kuairand ≈1.46 · kuairec ≈1.73.

## Design

- **World:** full catalogs (`BPR/embeddings`), `logging_spread=0.5`, `best_ctr=0.3`, `lgs=0.8`, R\* `s=1,m=4,psi=tanh`, bias=high.
- **Amp:** `catalog_amp_mode=sqrt_na` in residual_spec (resolved at build; logged in env diagnostics).
- **Datasets:** ml, anime, kuairand, kuairec.
- **Phase-0a:** seeds 200–202, γ∈{0,0.25,0.5,0.6,1.0}, kinds rstar+nc1.
- **Out:** `phase0a_catalog_amp/sqrt_na/{ds}/`.

## Decision gates (descriptive)

| ID | Rule | Reading |
|---|---|---|
| A1 | anime ddp_mean@0.5 ≥ 5.0 **or** +≥2.0 vs full (unamplified) | Amp recovers projectable gap |
| A2 | ≥1 of {kuairand, kuairec} `pass_gates` (G1–G5) | Amp unlocks abort |
| A3 | ml ddp@0.5 within ±1.5 of unamplified (~6.5) | Sanity (amp≈1 on ml) |
| A4 | NC1 \|ddp\|@γ\* still ≤ 0.5 on GO cells | Null not broken by louder noise |

**Adopt C3** only if (A1∨A2) ∧ A3 ∧ A4. Else FAIL → try `na_025` once; if still FAIL, move to C2 (φ SD on logging support).

No learner DiD in this probe.
