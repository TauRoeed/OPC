# DRAFT — C2 support-normalized φ

**Status:** LOCKED for implementation 2026-11-01 (Phase-0a queued; GPUs currently occupied).  
**Question:** C3 failed (global amp recovers ddp **or** keeps G4, not both). Does unit-sd of φ on the **decision/logging support** (not the full \(n_U\times n_A\) grid) recover ml-like gaps **and** keep logger drift ≤1 pt — matching what C1/mlsize does by shrinking the catalog?

## Mechanism

Current pipeline: ⊥ then **catalog** unit-sd so \(\mathrm{sd}(\phi)=1\) over all pairs. On large catalogs most pairs are never logged or greedily chosen; mlsize showed rebuilding φ on an ml-sized submatrix unlocks gates. C2 keeps the full catalog embeddings but sets

\[
\mathrm{sd}\big(\phi(u,a):(u,a)\in \mathcal{S}\big)=1,
\]

\(\mathcal{S}\) = clean top-\(K\) support per user (same \(K\) as H3/abspread: \(K=1766\approx 0.5\cdot n_A^{\mathrm{ml}}\)).

Equiv. implementation: build as today (catalog unit-sd), then multiply φ by \(1/\mathrm{sd}_{\mathcal{S}}(\phi)\).

## Design

- **World:** full catalogs, `logging_spread=0.5`, R\* `s=1,m=4,psi=tanh`, bias=high, **no** C3 catalog_amp.
- **Norm:** `phi_norm=support_topk`, `support_k=1766`.
- **Datasets:** ml, anime, kuairand, kuairec.
- **Phase-0a:** seeds 200–202, γ∈{0,0.25,0.5,0.6,1.0}, kinds rstar+nc1.
- **Out:** `phase0a_support_norm/k1766/{ds}/`.
- **Eval metrics:** still **full-catalog** greedy/flip/ESS (C2 changes truth φ only, not the decision problem — unlike top-K probe).

## Decision gates

| ID | Rule | Reading |
|---|---|---|
| S1 | anime ddp_mean@0.5 ≥ 5.0 **or** +≥2.0 vs full | Support-norm recovers gap |
| S2 | anime G4 (drift_max≤1) at that γ | No C3-style logger blow-up |
| S3 | ≥1 of {anime, kuairand, kuairec} `pass_gates` | Unlocks abort |
| S4 | ml ddp@0.5 within ±1.5 of full (~6.5) | Sanity (ml support≈catalog) |

**Adopt C2** iff (S1∧S2) ∨ S3, and S4. Else FAIL — catalog geometry/ESS deeper than support variance (stop amp/norm axis; revisit embedding concentration).
