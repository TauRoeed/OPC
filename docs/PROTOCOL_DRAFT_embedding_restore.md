# PROTOCOL DRAFT — Embedding restore (latent geometry)

**Status:** DRAFT — definition only (no runs locked)  
**Date:** 2026-12-15 ~21:20 (Asia/Jerusalem)  
**Depends on:** `docs/representation_bias.md`, `utils/representation_bias.py`  
**Distinct from:** residual misspec cookbook (`PROTOCOL_LOCKED_offpolicy_cookbook.md`) and  
policy-class “representation repair” (`training/oracle_repair.py`, ranking / \(V(\pi)\) recovery).

---

## 1. Goal (one sentence)

From **logged feedback + known \(\pi_0\)** (and biased vectors \(\tilde x,\tilde a\)), estimate maps that produce **restored embeddings** \(x',a'\) closer to the **clean** BPR latents \(x^\star,a^\star\), so other methods (reward model, OPE, policy convolution, …) can consume \(x',a'\) as if they were a better source representation.

**Not the goal:** maximize greedy CTR of a policy that applies \((I+D)\) only inside \(\pi\). Ranking recovery can improve without restoring geometry; that is a different problem (already studied).

---

## 2. Objects

| Symbol | Meaning | Who sees it |
|---|---|---|
| \(x^\star,a^\star\) | Clean BPR factors (taste) | Env / oracle only |
| \(\tilde x,\tilde a\) | Biased factors (`our_x`, `our_a`) | Logger, learner, \(\hat q\) by default |
| \(q^\star(u,a)=\sigma(\alpha z^\star+b)\) | Click truth on clean scores | Eval only |
| \(\pi_0\) | Logger on biased scores | Known in study |
| \(D_u,D_a\) (or richer \(f_u,f_a\)) | **Restore maps** | What we learn |
| \(x'=f_u(\tilde x)\), \(a'=f_a(\tilde a)\) | **Restored bank** | Downstream consumers |

Default restore class (v0): per-side affine  
\(f(z)=(I+D)z+b\) (same expressivity as today’s policy `linear` transform), but the **output is a new embedding table**, not a policy head.

Optional later: Procrustes / shared linear; MLP; group-conditional maps.

---

## 3. Non-goals (explicit)

1. Residual logit misspec (SoftAND / R\* / γ dials) — cookbook territory.  
2. Treating “oracle policy value under linear transform” as the primary success metric.  
3. Claiming full invertibility of **vector** bias (per-entity noise) with one global linear map.  
4. Requiring end-to-end CTR wins before geometry metrics move.

---

## 4. Success metrics (ordered)

Primary metrics are **geometry / score agreement with clean**, not ship regret.

### 4.1 Geometry (primary)

All after a global Procrustes / sign-flip / scale alignment of \(x'\) to \(x^\star\) **on a held-out user subset** (and separately items), unless the restore class already identifies scale.

| ID | Metric | Definition | Pass intuition |
|---|---|---|---|
| G1 | **Score corr** | Mean over users of \(\mathrm{corr}_a(\tilde s,\ s^\star)\) vs \(\mathrm{corr}_a(s',\ s^\star)\) where \(s=x\cdot a\) | Restore lifts corr vs biased baseline |
| G2 | **Signal kept** | Same as world calib: mean user corr of restored vs clean scores | Approaches clean; beats \(\tilde x,\tilde a\) |
| G3 | **Procrustes MSE** | \(\|x'R-x^\star\|_F^2\) (users) / same for items after orthogonal \(R\) | Down vs identity-on-biased |
| G4 | **NN consistency** | Fraction of \(k\)-NN in clean space recovered in restored space | Up vs biased |

**Headline for v0:** G1/G2 on warp-only and combined-medium; report G3/G4 as secondary.

### 4.2 Identifiability / oracle ceiling (lab)

| ID | Metric | Definition |
|---|---|---|
| O1 | **Oracle restore** | Fit \(f_u,f_a\) with access to \(x^\star,a^\star\) (supervised) in the same class | Class ceiling on G1–G4 |
| O2 | **Warp closed form** | If bias is warp-only mixture, compare learned \(I+D\) to the known invertible map | Sanity that class can hit O1 |

O1 ≫ logged restore ⇒ learning/support gap; O1 low ⇒ need richer \(f\).

### 4.3 Downstream transfer (secondary; after geometry moves)

Restored banks plugged in **without** re-tuning the restore maps:

| ID | Consumer | What we measure |
|---|---|---|
| D1 | **Reward model** | Hold-out BCE / Brier of \(\hat q\) fit on \((x',a')\) vs on \((\tilde x,\tilde a)\); optional calibration to \(q^\star\) |
| D2 | **OPE** | SNIPS/DR variance or MSE to true \(V(\pi)\) for fixed eval policies when features/scores use \(x',a'\) |
| D3 | **Policy convolution** | Same locked PC recipe (`training/run_policy_convolution.py`) but kNN / scores on restored emb — oracle greedy Δ vs biased baseline |

Downstream is **validation that restore is useful**, not the training objective of the restore itself.

---

## 5. Learning signals for restore (from logs only)

Candidate objectives to **estimate** \(f_u,f_a\) (to be ablated; not locked):

1. **Likelihood on logged clicks** — NLL / BCE of \(\sigma(\mathrm{scale}\cdot x'_u\cdot a'_a+b)\) on \((u,a,r)\) under \(\pi_0\).  
2. **DR / IPS-augmented likelihood** — correct for logging so rare actions inform geometry.  
3. **DM / DR policy restore** — freeze a reward model \(\hat q\) fit on the biased bank; maximize catalog \(\sum_a \pi(a|u)\hat q(u,a)\) (DM) or that plus a harmonic IPS residual (DR) through the restored softmax. Uses the full catalog; no sampled negatives.  
4. **Contrastive / BPR-style** — deferred. Sampled negatives are not used unless the negatives themselves are off-policy (IPW / DR).  
5. **Match \(\hat q\)** — not preferred as sole objective (circular with D1).

**Forbidden as primary train signal:** true clean emb (except O1 oracle ceiling).

---

## 6. Phased plan

### Phase 0 — Definitions + diagnostics (this doc)

- [x] Goal / non-goals / metric table  
- [x] Tiny reference module: `utils/embedding_restore_metrics.py` → `restore_metrics(...)` emits G1–G4 (+ biased baseline)  
- [x] Unit test: `tests/test_embedding_restore_metrics.py` (identity-on-biased; clean self-check; oracle inverse)

### Phase 1 — Oracle restore ceiling (no logs)

- Supervised fit of affine \(f\) to map \(\tilde x\to x^\star\) (and items), per bias type.  
- Table: recoverability of G2 by bias ∈ {warp, group, vector, combined} × level.  
- **Decision:** if warp O1≈1 and vector O1≪1, restrict logged Phase 2 to warp / combined with honest vector caveat.  
- **Runner:** `python -m training.embedding_restore_oracle --datasets ml --emb-dir BPR/embeddings_mlsize`  
- **ML seed 100 (affine O1):** warp-medium/high → G1=1.00 (perfect); group-medium → 0.96; vector-medium/high → 0.94/0.90; combined medium/high → 0.89/0.81 (from biased 0.75/0.50). **Decision:** Phase 2 prioritize warp (+ combined); vector is only a partial ceiling — say so.

### Phase 2 — Logged restore (warp-first)

- Train affine restore from logs (obj from §5).  
- Report G1–G4 vs biased and vs O1.  
- Freeze maps; run D1 (reward model) on same splits.  
- **Runner:** `python -m training.embedding_restore_logged --datasets ml --emb-dir BPR/embeddings_mlsize`  
- **ML seed 100, affine, NLL/IPW (v0):** at 25k logs G1 **falls** vs biased (support too thin). At 100k, NLL lifts warp-high 0.857→0.947 (O1=1.00), warp-medium 0.931→0.947, combined medium 0.750→0.762 (O1=0.89). IPW is not better than NLL. D1 holdout BCE moves with G1 only at 100k. **Next:** more N / better support / richer logged objective before Phase 3.

### Phase 3 — Downstream consumers

- D2 OPE probe; D3 policy convolution with restored emb.  
- Only promote methods that win on G\* **and** at least one of D1–D3.  
- **Runner:** `python -m training.embedding_restore_dmdr --datasets ml --emb-dir BPR/embeddings_mlsize`  
- **ML seed 100, 100k train / 20k OPE, affine, no negative mining** (`artifacts/.../embedding_restore_phase3/`):

| bias | bank | G1 | ΔG1 | D1 BCE | D2 DR \|err\| (logger) | D2e DR \|err\| (smoother eval) | D3 PC \|err\| | kNN∩clean | greedy \(V\) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| warp-med | biased | 0.931 | 0 | 0.480 | 0.00118 | 0.00356 | 0.00118 | 0.750 | 0.260 |
| warp-med | nll | **0.955** | +0.024 | **0.462** | 0.00094 | 0.00348 | 0.00094 | 0.709 | 0.278 |
| warp-med | dm | 0.950 | +0.019 | 0.475 | 0.00120 | 0.00359 | 0.00121 | 0.692 | 0.278 |
| warp-med | dr | 0.949 | +0.018 | 0.475 | 0.00100 | 0.00317 | 0.00101 | 0.680 | 0.276 |
| warp-med | oracle | 1.000 | +0.069 | 0.467 | 0.00108 | 0.00355 | 0.00108 | 1.000 | 0.303 |
| warp-high | biased | 0.857 | 0 | 0.440 | 0.00294 | 0.00012 | 0.00294 | 0.694 | 0.220 |
| warp-high | nll | **0.954** | +0.097 | **0.416** | 0.00283 | 0.00045 | 0.00283 | 0.671 | 0.273 |
| warp-high | dm | 0.912 | +0.055 | 0.433 | 0.00284 | 0.00008 | 0.00285 | 0.624 | 0.260 |
| warp-high | dr | 0.926 | +0.069 | 0.430 | 0.00288 | 0.00019 | 0.00288 | 0.643 | 0.268 |
| warp-high | oracle | 1.000 | +0.143 | 0.422 | 0.00267 | 0.00034 | 0.00267 | 1.000 | 0.303 |
| combined-med | biased | 0.750 | 0 | 0.387 | 0.00138 | 0.00363 | 0.00138 | 0.399 | 0.177 |
| combined-med | nll | 0.777 | +0.027 | **0.372** | 0.00119 | 0.00339 | 0.00119 | 0.338 | 0.211 |
| combined-med | dm | **0.823** | +0.073 | 0.383 | 0.00145 | 0.00371 | 0.00145 | 0.383 | 0.217 |
| combined-med | dr | 0.808 | +0.058 | 0.381 | 0.00142 | 0.00366 | 0.00142 | 0.374 | 0.227 |
| combined-med | oracle | 0.894 | +0.144 | 0.381 | 0.00137 | 0.00360 | 0.00138 | 0.404 | 0.225 |

  D2 logger SNIPS equals the OPE-holdout mean reward (policy = logger), so it is bank-independent. D2e is softmax of the **biased** scores at \(1.5\,T_{\log}\). On this taste-only ML world, interaction \(\hat q\) from 100k logs is already accurate, so D2/D3 errors stay ~0.001–0.004 for every bank, including oracle. Geometry restore therefore does not currently show up as an OPE-accuracy win.

  **Read:** warp still prefers NLL on G1 and D1. Combined prefers DM/DR on G1 (DM 0.823 vs NLL 0.777, O1 0.894) while NLL still wins D1. Logged restore lifts ranking greedy value even when kNN overlap with clean falls. D2/D3 are recorded and do not yet separate banks. Protocol remains DRAFT.

  **Train-size ladder (same world, OPE 20k):** `artifacts/.../embedding_restore_sizes/`. NLL G1 is below biased at 10k–50k and only wins warp after 100k; at 200k NLL reaches warp-med 0.978 / warp-high 0.974 / combined 0.813. Interaction-qhat DM already lifts combined G1 at 10k (0.805) and is nearly flat after 50k (~0.82–0.83). Naive DM whose \(\hat q\) is a 1-d logistic on biased logger scores (`dm_score`) stays at the biased G1 for every N. Score-qhat DR can still move G1 once N is large, because the IPS residual uses logged rewards.

---

## 7. Relation to old “representation repair”

| | Old policy repair | This embedding restore |
|---|---|---|
| Output | \(\pi\) with internal transform | New tables \(x',a'\) |
| Primary metric | \(V(\pi)\), fraction of oracle **value** | G1–G4 geometry |
| Consumer | Ship policy | \(\hat q\), OPE, PC, … |
| Code today | `oracle_repair.py`, CFModel transforms | **To build** (can reuse `LinearTransform` weights to *materialize* emb) |

Bridge: after fitting a `LinearTransform`, **export**  
`x' = user_transform(our_x)`, `a' = action_transform(our_a)` and score with G\*; do not stop at greedy CTR.

---

## 8. Immediate next artifact

**Done (Phase 0):** `utils/embedding_restore_metrics.py`

```text
restore_metrics(clean_x, clean_a, cand_x, cand_a, *, biased_x=..., biased_a=...)
  -> dict(G1_score_corr, G2_signal_kept, G3_*, G4_*, baseline_*, delta_G1_vs_biased)
```

**Done (Phase 1):** `training/embedding_restore_oracle.py` → `oracle_restore_ceilings*.csv` under `artifacts/.../embedding_restore_phase1/`.

**Done (Phase 2 v0):** `training/embedding_restore_logged.py` → `logged_restore*.csv` under `artifacts/.../embedding_restore_phase2/`. 100k NLL moves G1; 25k does not; gap to O1 remains.

**Done (DM/DR restore + Phase 3, ML seed 100):** `training/embedding_restore_dmdr.py` → `phase3_dmdr*.csv` under `artifacts/.../embedding_restore_phase3/`. Catalog DM/DR, no sampled negatives. Combined G1: DM 0.823 / DR 0.808 vs NLL 0.777 (O1 0.894). Warp G1 still led by NLL. D1 holdout BCE best under NLL. D2/D3 OPE errors stay small and nearly bank-invariant on this world. **Next:** D2/D3 on a consumer that actually depends on the bank (misspecified \(\hat q\), or a target policy built from restored scores), still no contrastive negatives unless they are off-policy.

---

## 9. Open questions (do not block Phase 0–1)

- Joint vs separate Procrustes for users/items when scoring G1.  
- Whether popularity column / env centering is part of the restore target.  
- IPS strength needed when logger share is high (narrow support).  
- Whether restore should be trained under the residual chamber too (later; out of v0 scope).

## 10. Residual misspec probe (2026-12-19)

Same size ladder as §6 (ML seed 100, affine, no negative mining), with residual truth on:

- SoftAND γ=2, spec `m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2` → `artifacts/.../embedding_restore_softand_g2/`
- R\* γ=0.5, spec `s=1,m=4,psi=tanh` → `artifacts/.../embedding_restore_rstar_g05/`

G1 is still correlation with **clean linear** scores. Greedy \(V\) is true residual CTR of the bank's greedy policy.

**G1:** under γ=0, DR never beat both NLL and DM. Under residual, DR beats both on G1 in a few warp-high cells (SoftAND 25k/100k/200k; R\* 50k/100k/200k), usually by ≲0.02, and often still below the biased bank on warp-med. NLL no longer recovers warp: SoftAND warp-high at 200k NLL G1 0.753 vs biased 0.857 (γ=0 NLL was 0.974).

**Greedy \(V\):** under residual, DR beats both NLL and DM in 13/15 SoftAND cells and 15/15 R\* cells. At 100k SoftAND warp-med: DR 0.291, NLL 0.266, DM 0.225, biased 0.188. D1 holdout BCE still prefers NLL.

Read: residual misspec is where the IPS residual helps the **exported bank as a policy**, more than as a clean-linear geometry restore. One seed; not locked.
