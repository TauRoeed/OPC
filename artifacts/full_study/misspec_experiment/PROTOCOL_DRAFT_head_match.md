# DRAFT — P3 Head-matched φ loudness (full catalogs)

**Status:** LOCKED 2026-11-02.  
**Claim:** Catalog unit-sd under-scales residual on the competitive head for large \(n_A\). Matching MovieLens head σ restores G2∧G4 **without** shrinking.

## Design

After standard catalog unit-sd R\*:

\[
\phi \leftarrow \phi\cdot\frac{\sigma^{\mathrm{head}}_{\mathrm{ml}}}{\sigma^{\mathrm{head}}_{\mathrm{ds}}},
\quad
\sigma^{\mathrm{head}}=\mathrm{sd}\big(\phi(u,a):a\in\mathrm{top}K_{\mathrm{clean}}(u)\big)
\]

- \(K=650\) (≈ ml \(K_{50}\) scale; not C2’s force-σ=1).
- Spec: `phi_norm=head_match,support_k=650,head_ref_sd=<σ_ml>`
- Emb: **full** `BPR/embeddings` (ml, anime, kuairand, kuairec).
- Phase-0a: seeds 200–202, γ∈{0,0.25,0.5,0.6,1}, rstar+nc1, bias=high.

## Gates

| ID | Rule |
|---|---|
| H1 | ml ddp@0.5 within ±1.5 of full baseline (~6.5) |
| H2 | anime G2∧G4 at γ=0.5 (ddp_min≥2.5, drift_max≤1) |
| H3 | kuairand G2∧G4 at γ=0.5 |
| H4 | kuairec G2∧G4 at γ=0.5 (or mild post-damp only if H2∧H3 hold) |

**ADOPT** if H1∧H2∧H3. Else FAIL P3 → run P4 (K50 temperature).
