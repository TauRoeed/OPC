# Capacity × misspec — confirmatory extend (n=40)

**Status:** DRAFT → running. Extends the lean trial (`PROTOCOL_DRAFT_capacity.md`) to a bar most reviewers will accept.

## Why extend

Lean $n=10$ showed: DiD does **not** cleanly vanish with `linear+mlp`; SoftThresh mid-γ softens; R* persists; γ=0 hybrid cost worsens with width. CIs for linear vs mlp256 overlapped. That is directional but not decisive.

## Confirmatory design

| Axis | Levels |
|------|--------|
| dataset | ml (`BPR/embeddings`), bias=`high` |
| families | R*; SoftThresh τ=1.5; **SoftAND*** (new) |
| γ | 0, 0.5, **1**, 2, **10** |
| capacity $c$ | `linear` (reuse `nlres_grid_ml_*`); `linear+mlp` **64**; `linear+mlp` **256** |
| methods | `opc`, `nll`, `hybrid_seq_f0.5` |
| seeds | **300–339** ($n=40$); lean 300–309 already done for R*/ST @ {0,0.5,2}×{64,256} |
| HPO | same as hybrid grid; `--skip-completed` |

**Tags**
- Extend: `nlres_cap_{rstar\|st15}_g{0\|0.5\|2}_mlp{64\|256}` → seeds 310–339
- New SoftAND: `nlres_cap_softand_g{γ}_mlp{64\|256}`
- New γ: `nlres_cap_{rstar\|st15}_g{1\|10}_mlp{64\|256}`

## Estimands (pre-registered)

Primary: H−NLL DiD $0\to\gamma$ within each $c$, with 95% $t$ CIs and sign counts.
Secondary: OPC−NLL; levels; γ=0 H−NLL cost vs width.

**Agree / decide rules (n=40):**
1. **Shrink:** DiD monotone non-increasing in $\{{\rm lin},64,256\}$ and linear vs mlp256 CIs disjoint (or signs reverse).
2. **Persist:** DiD at mlp256 has CI LB $>0$ and signs $\ge 30/40$.
3. **Inconclusive:** otherwise (report both).

## Companion: recoverable signal / oracles

Same worlds; measure what the **biased** features can restore (see `measure_recoverability.py`):
- $R^2_{\mathrm{lin}}$, $R^2_{\mathrm{mlp}}$ of $\phi$ (and of residual logit) on `our_x`/`our_a`
- Class oracles: affine-bilinear value vs likelihood
- Oracle repair: `linear+scale` and `linear+mlp`@{64,256} against true $q_\gamma$
- Compare method $V_{\mathrm{gr}}$ to $V_{\mathrm{logger}}$, $V_{\mathrm{lin}}$, $V_{\mathrm{mlp}}$, $V^\star$

Driver: `run_capacity_confirm.sh`
