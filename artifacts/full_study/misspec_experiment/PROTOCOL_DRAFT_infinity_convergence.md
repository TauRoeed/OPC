# Draft — Infinity / convergence probe (N → large)

**Status:** running (locked HPO)  
**Question:** As \(N\to\infty\) under SoftAND/SoftThresh, does \(D=V_{\mathrm{OPC}}-V_{\mathrm{NLL}}\) converge, to what, and how?

## Hypotheses
1. **Mild γ (0 / 0.5):** \(D(N)\to D_\infty\le 0\) (NLL catches absorbable projection); rate ~ \(a+b\log N\).
2. **Strong γ (≈2), linear class:** \(D(N)\to D_\infty>0\) (misspec not absorbable); OPC absolute CTR may still rise slowly.
3. **Hybrid:** sits between; may dominate finite‑N neighborhood of \(N^\star\) then track the large‑N winner.

## Design (efficient mega-ladder)
| Knob | Value |
|---|---|
| Dataset | ml, frozen BPR, linear |
| Families | SoftAND\* ; SoftThresh τ=1.5 |
| γ | {0.5, 2} |
| SoftAND N | {800k, 1.6M, 3.2M} — join with existing ≤400k ladders |
| SoftThresh N | {3.2M} only — reuse `scale_p2b1600_st15_g*` for ≤1.6M |
| Seeds | 300–309 |
| Methods | nll, opc, hybrid_seq_f0.5 |
| HPO | **locked** `n_trials=1`, lr=1.2e-3, epochs=21, lr_decay=0.96 (median 400k winners) |
| Tags | `scale_inf_softand_g{0.5,2}`, `scale_inf_st15_g{0.5,2}` |
| Packing | 1 docker / GPU (4 GPUs), workers=1 (large-N safe) |

## Analysis
- Fit \(D=a+b\log N\) on N≥100k (join with existing ladders).
- Report \(D(3.2\mathrm{M})\), CI, and whether CI excludes 0.
- Plot absolute \(V_{\mathrm{OPC}}(N)\), \(V_{\mathrm{NLL}}(N)\).
- ESS/ρ beside every point.

## Kill / decide
- If SoftAND γ=2 \(D(3.2\mathrm{M})\) CI includes 0 after being + at 400k → “eventual NLL” even under strong dial.
- If SoftAND γ=0.5 \(D\) still + at 3.2M → revisit absorbability / capacity.

## Driver
`run_scaling_infinity.sh`

## Free-HPO recheck (2026-12-06)
Tags `scale_inf_free_{softand,st15}_g{0.5,2}`: same seeds/methods, **n_trials=60** free Optuna (`lr∈[1e-4,2e-3]`, epochs∈[5,30]).
SoftAND N∈{1.6M,3.2M}; SoftThresh N=3.2M. Compares to locked `scale_inf_*`.
