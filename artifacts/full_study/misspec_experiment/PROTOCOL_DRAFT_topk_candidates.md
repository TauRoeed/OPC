# DRAFT — Top-K candidate-set probe (hypothesis 3)

**Status:** LOCKED for Phase-0a execution 2026-10-31.  
**Question:** If each user’s action support is hard-restricted to the top-K clean-score items (same K across catalogs), do oracle gaps / gates look more like ml?

## Why this ≠ absolute-spread

Absolute-spread only matched logger **entropy** over the **full** catalog (A1 FAIL).  
Top-K removes the tail from the decision problem: softmax / greedy / flip / ESS are all over \(C(u)\) only.

## Design

- **World:** unchanged build (`logging_spread=0.5`, R\*, bias=high). Candidates attached **after** build.
- **\(C(u)\):** top-K items by clean bilinear score \(\langle x_u^{\mathrm{clean}}, a\rangle\) (fixed across γ).
- **K ∈ {500, 1766}** (1766 ≈ ml \(K_{\mathrm{eff}}\) under spread 0.5).
- **Datasets:** ml, anime, kuairand, kuairec (myket optional; already GO at full size).
- **Phase-0a:** seeds 200–202, γ∈{0,0.25,0.5,0.6,1.0}, kinds rstar+nc1.
- **Restricted metrics:** logger/oracle greedy, softmax value, flip (argmax q on \(C(u)\)), ESS (softmax on \(C(u)\)).

## Decision

| ID | Rule | Reading |
|---|---|---|
| T1 | anime ddp_mean@0.5 ≥ 5.0 **or** +≥2.0 vs full | Top-K recovers projectable gap |
| T2 | ≥1 of {kuairand, kuairec} `pass_gates` at some K | Top-K unlocks abort |
| T3 | ml ddp@0.5 stays within ±1.5 of full (~6.5) | Sanity (restriction not destroying ml) |

**Adopt narrative** only if T1∨T2 and T3. Else H3 FAIL → size effect is deeper than hard candidate sets (embedding geometry).

No learner DiD in this probe.
