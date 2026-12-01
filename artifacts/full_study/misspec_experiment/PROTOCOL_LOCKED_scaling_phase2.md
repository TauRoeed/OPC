# Locked — Scaling Phase 2 (identifying N × γ)

**Locked:** 2026-12-01 (Asia/Jerusalem)  
**Basis:** `PROTOCOL_DRAFT_scaling_laws.md` §Phase 2 · `SCALING_LAWS_RUN_PLAN.md`  
**Machine:** GPU1 = R\* queue; GPU2 = SoftThresh queue; GPU0 left for hybrid reclaim; GPU3 free.

## Scope (this launch)
Identifying linear ladders, **not** yet 1.6M / Phase 3–5.

| Knob | Value |
|---|---|
| Data | ml, frozen BPR emb, linear policy |
| Methods | nll, opc, hybrid_seq_f0.5 |
| Seeds | **300–309** (n=10) |
| Nested | `--nested-train-prefixes`, val=20k, shared-reg=50k |
| HPO | n_trials=**60** (A4 K2) |
| Stage 2a N_max | **400k** — sizes {25k,100k,400k} then fill {6.25,12.5,50,200}k |
| Worlds | R\* γ∈{0,0.5,2}; SoftThresh(τ=1.5) γ∈{0,0.5,2} |
| Tags | `scale_p2_rstar_g{0,0.5,2}`, `scale_p2_st15_g{0,0.5,2}` |

## Deferred (same program, later waves)
- **2b** N_max∈{800k,1.6M} sparse ladder (new tags; cannot reuse 400k pool)
- **Phase 3** full N×C surface (mlp16…1024) — capacity×N probe already done
- **Phase 4** multi-ds / ESS collapse
- **Phase 5** confirmatory 400–419 + 3.2M predict

## Drivers
`run_scaling_phase2.sh` (stage 2a) → `run_scaling_phase2_fill.sh` (densify).

## Analysis (after 2a+fill)
Fit \(D(N)\), report \(N^\star\) bands; leave-largest-N-out form check on N_max=400k first.
