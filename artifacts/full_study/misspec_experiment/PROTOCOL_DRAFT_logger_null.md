# DRAFT — Logger-null / center residual (G4 drift fix)

**Status:** hard-null FAIL; **topk-center LOCKED** 2026-11-02.

## Hard-null (FAILED)

`phi_null=logger_topk` zeros φ on clean top-K. k=200 and k=20 both → **ddp≈0**. Residual mass on the competitive set is what drives ΔΔ_proj.

## Top-K mean-center (in flight)

`phi_null=logger_topk_center,null_k=K`:

\[
\phi'(u,a)=\phi(u,a)-\tfrac{1}{K}\sum_{b\in\mathrm{top}K_{\mathrm{clean}}(u)}\phi(u,b)
\]

then re-unit-sd. Removes mean logger shift; **keeps** within-support variation.

- Catalog: `BPR/embeddings_mlsize` (random)
- Primary K: **200**
- Phase-0a: ml + kuairand + kuairec + anime, seeds 200–202, γ∈{0,0.25,0.5,0.6,1}, rstar+nc1

## Gates

| ID | Rule |
|---|---|
| L1 | ml ddp@0.5 within ±1.5 of ~6.5 |
| L2 | kuairand **and** kuairec G2∧G4 at some γ≤0.6 |
| L3 | anime G2∧G4 at γ=0.5 |

**ADOPT** if L1∧L2. Else FAIL logger-support axis.

## Outcome (2026-11-02)

**FAIL.** Center k=200: ml ddp@0.5=1.38 (need ~6.5), drift fixed. The projectable gap *is* the logger-support mean shift — not separable via null/center.