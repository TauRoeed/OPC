# DRAFT — Phase 2b (CausE/BLOB + hybrid) & multi-dataset replication

**Status:** DRAFT. Multi-dataset Phase-0a + densify complete 2026-10-29 (Asia/Jerusalem).
Strict G1–G5 GO: **myket @ γ\*=0.5**, **anime @ γ\*=0.6**. Abort: kuairec (G4), kuairand (G2/G4 sandwich).
Phase-1 confirmatory + hybrid_seq_f0.5 running on passers (`nlres_p1_*`).

---

## A. CausE / BLOB — two different things

| Name | What it is | Standalone status (ml, R*) | Hybrid feasibility |
|---|---|---|---|
| **Published CausE** (`--methods cause`, family=cap) | Prior-work trainer, val-NLL select | **Already run** in Phase 2 refs/mlp64 | Hard: separate loop; natural hybrid = CausE train → DR-LB *select* (selection swap already partially logged) |
| **Published BLOB** (`blob_l10_nq`) | Prior-work ELBO recipe | **Already run** Phase 2 refs | Same: select-swap first; joint NLL→DR not native |
| **BLOB score-class** (`--policy-transform blob`) | Our CFModel with free M+κ | Lean DiD DiD=+1.31 (n=5) | **Easy:** reuse `hybrid_seq_f*` on blob transform |

### Existing Phase-2 ml numbers (mean greedy CTR %)

| γ | OPC (mlp64 tags) | CausE-cap-C | CausE-cap-T | BLOB-l10-nq |
|---:|---:|---:|---:|---:|
| 0 | ~17.7 | ~19.0 | ~19.0 | ~19.3 |
| 0.5 | ~19.6 | ~18.9 | ~18.7 | ~20.1 |

Reading: at γ=0.5 OPC-mlp rises; CausE-cap flat/slightly down; BLOB-l10 stays strong. Not the linear identifying DiD — reference rows only.

### Recommended CausE/BLOB hybrid (responsible)

1. **H-sel (cheap):** keep CausE/BLOB train; select by DR-LB vs val-NLL (already partially instrumented). Report Δ like `nll_dr` kill arm.
2. **H-seq on blobcls (medium):** `hybrid_seq_f0.5` + `--policy-transform blob` on R* γ∈{0,0.5} seeds 300–309 (and SoftAND@100 optional).
3. **Do not** claim native CausE/BLOB ELBO + DR joint train without new trainer work.

Anime: CausE remains out of scope (Phase 0b collapse). BLOB/OPC/NLL/hybrid OK if oracle gates pass.

---

## B. Multi-dataset plan

**In flight:** Phase-0a R* + NC1, bias=high, γ∈{0,0.25,0.5,1}, seeds 200–202, datasets **kuairec, kuairand, myket, anime**.

**Skipped for cost:** lastfm, msd (catalogs 100k–1M users).

**If G1–G5 pass on a dataset at γ\*=0.5 (or smallest passing γ):**
1. Phase-1 confirmatory: OPC / NLL / `nll_dr` / `hybrid_seq_f0.5`, γ∈{0, γ\*}, 10 seeds (310–319 or 300–309).
2. Optional γ=100 stress (1–2 datasets only).
3. Optional blobcls hybrid on that dataset later.

**Abort dataset** if G2 fails or NC1 fails; keep ml as primary paper spine.

---

## C. Paper placement

- Multi-ds replication → new § / appendix “Generalization beyond MovieLens”.
- CausE/BLOB → Phase-2 reference table (already have artifacts); hybrid blobcls if run.
- Do not promote CausE anime until 0b fixed.
