# DRAFT v2 — latent-structured alternatives (SoftAND* / SoftThresh / Cosine)

**Status: SUPERSEDED by `PROTOCOL_APPROVAL_latent_alt.md` (v1.0 awaiting user lock).**  
Kept for Round-1/2 audit trail only.

Inherits DiD skeleton, CRN, frozen T_log, seed roles, Phase-1 linear identifying contrast from `PROTOCOL_LOCKED.md`, except residual families and Phase-0a selection rules below.

---

## 0. Settled conflicts (Round 1 → lock rules)

| Topic | Decision |
|---|---|
| Identifying Phase 1 | **Linear** raw-DR vs NLL-affine (unchanged). mlp = Phase 2 only. |
| Family selection | **One primary** locked by Phase-0a oracles only. No 3× lean DiD on confirm seeds then pick winner. |
| Optional secondary | At most one pre-registered runner-up lean DiD (seeds 300–304, γ∈{0,γ*}); report both; Holm if both claimed. |
| SoftAND name/math | After DC, “AND” is really **concordance**. Use **thresholded softplus gates** + **clean-bilinear residualization**. Working name: SoftAND* (= SoftConcordance with facet threshold). |
| Class escape | Mandatory: residualize φ against clean affine-bilinear span, **or** fail G0 if bilinear share B(φ) > 0.25 before residualization. Prefer residualize-then-unit-sd. |
| Foil PL | **Paired** with parent: same G,H (`proj_tag`), same m. One PL per projection tag (shared across SoftAND*/SoftThresh/Cosine if they share proj_tag). |
| Gate G6 | Foil separation: ΔΔ_proj(family) − ΔΔ_proj(PL) ≥ **1.5** pt (mean; all 3 calib seeds positive). |
| Unit-sd | Divide so **pair-field** sd(φ)=1 (never fu/=sd and fa/=sd). Version tag `norm=v2`. |
| Cosine DC | Keep full DC; interpret as above-baseline directional alignment. |
| softplus vs ReLU | softplus; SoftAND* uses softplus((t−c)/s) with c=1, s=0.25 (pre-registered). |
| SoftThresh grid | Single Phase-0a pass: (τ,s_th) ∈ {(1,0.25),(1.5,0.25),(2,0.25)}; prefer τ=1 then 1.5 then 2 among G0–G6 passers. |
| α freeze | Env scale α set at γ=0, frozen across γ; only b′(γ) re-solved. |
| Confirm seeds | Prefer **310–319** (fresh) for “beyond R*” claim; if reuse 300–309, label **within-world robustness** only. |
| γ* rule | Smallest γ on grid that clears G0–G6 on all 3 calib seeds (min-seed for G1–G3/G6; max-abs for G4/G5). Grid includes {0.25,0.5,1,2}. |
| Lexicographic lock | Among G0–G6 passers: bias `none` ≻ `combined-high`; family SoftAND* ≻ SoftThresh ≻ Cosine; then smallest γ*. Never pick by max ΔΔ_proj. |
| Peeking | No learner arms on 200–202. Phase 0c seed 100 ops-only (no family swap). |

---

## 1. Notation

- Clean: Xᶜ, Yᶜ; biased logger/learner: X, Y (taste dims only for projections if pop column exists).
- z₁ = ⟨xᶜ_u, yᶜ_a⟩; z̃₁ = catalog-pair standardized z₁.
- Truth (all families): ℓ*_γ = α (z̃₁ + γ φ) + b′(γ), with φ after pipeline below, sd(φ)=1 over pairs.
- Projections: G,H ∼ N(0,1)^{d×m}, m=4; RNG key `(seed, "proj", m, proj_tag)` — **not** keyed by transform/τ.
- t_{u,k}, t_{a,k}: **z-score** each projected coordinate (center + divide by sd).
- Pipeline for φ: φ_raw → DC → **⊥_clean_affine_bilinear** → unit_sd.
  - ⊥: remove component in span { ũᵀ M ỹ } on clean [1,Xᶜ],[1,Yᶜ] (factored closed form for SoftAND*/Cosine/PL/NC1; SoftThresh needs one catalog pass).
- NC1: feature-free factors; same DC→⊥→unit_sd (⊥≈noop if already orthogonal to clean features; still run for uniformity).

---

## 2. Families (precise)

### 2.1 SoftAND* (preferred primary)

```
g_{u,k} = softplus( (t_{u,k} − c) / s )     # c=1, s=0.25
h_{a,k} = softplus( (t_{a,k} − c) / s )
φ_raw   = m^{-1/2} Σ_k g_{u,k} h_{a,k}
φ       = unit_sd( ⊥( DC(φ_raw) ) )
```
Interpretation after DC+⊥: residual concordance of **above-threshold** facet activations, with clean-bilinear part removed.

### 2.2 SoftThresh

```
z₂    = m^{-1/2} Σ_k t_{u,k} t_{a,k}
z̃₂   = (z₂ − μ)/σ   # exact catalog moments
φ_raw = softplus( (z̃₂ − τ) / s_th )
φ     = unit_sd( ⊥( DC(φ_raw) ) )
```
Grid (τ, s_th) as in §0. Log kurtosis / p99(|φ|) per world.

### 2.3 Cosine

```
u_u = (t_{u,1},…,t_{u,m}),  v_a = (t_{a,1},…,t_{a,m})   # already z-scored coords
û_u = u_u / max(||u_u||, ε),  â_a = v_a / max(||v_a||, ε)
φ_raw = ⟨û_u, â_a⟩
φ     = unit_sd( ⊥( DC(φ_raw) ) )
```

### 2.4 PL (paired placebo)

```
φ_raw = m^{-1/2} Σ_k t_{u,k} t_{a,k}    # same t as parent proj_tag
φ     = unit_sd( ⊥( DC(φ_raw) ) )         # after ⊥ this should be ≈ 0;
```
**If ⊥ makes PL≈0:** redefine PL for G6 as **pre-⊥** unit_sd(DC(z₂)), and define G6 on ΔΔ_proj(family_post⊥) − ΔΔ_proj(PL_pre⊥_scaled to same γ).  
**Round-2 must settle this.** Interim rule: G6 compares family (full pipeline) to PL **without** ⊥ but with DC+unit_sd and **matched variance of the bilinear part removed from the family before ⊥** (report both).

### 2.5 NC1

Feature-free Gaussian factors, DC → ⊥ → unit_sd. G5: |ΔΔ_proj| ≤ 0.5 at locked γ*.

---

## 3. Gates (Phase 0a)

| Gate | Criterion |
|---|---|
| G0 | After pipeline, clean-bilinear residual share B(φ) ≤ 0.05 (numerical); log pre-⊥ B(φ_raw) |
| G1 | ≥20% argmax flip vs γ=0 |
| G2 | ΔΔ_proj ≥ 2.5 CTR pt (affine on biased features) |
| G3 | value − logger ≥ 9 pt at γ* |
| G4 | \|Δ V_logger\| ≤ 1 pt; ESS ±20% (frozen T) |
| G5 | NC1 \|ΔΔ_proj\| ≤ 0.5 |
| G6 | ΔΔ_proj(family) − ΔΔ_proj(PL_paired) ≥ 1.5 pt (all 3 seeds > 0) |

No family clears G0–G6 → **abort** (no post-hoc new knobs).

---

## 4. DiD Phase 1 (after lock)

- D(γ) = V_gr(OPC/DR) − V_gr(NLL/NLL); DiD = D(γ*) − D(0).
- Go: DiD ≥ 0.5, CI LB > 0, ≥7/10 signs, |DiD_NC1| ≤ 0.3.
- Kill arms: DM, NLL/DR (mandatory decomposition).
- Freeze analysis script hash before Phase 1.
- γ=0 shared across families: hash-check actions/uniforms/HPO/T_log independent of residual_kind.

---

## 5. Run order (proposed)

1. Implement kinds + norm=v2 + ⊥ + paired PL + unit tests.  
2. Phase 0a single-pass oracle grid (seeds 200–202, ml).  
3. Lexicographic lock → fill §9.  
4. Phase 0c seed 100 ops.  
5. Phase 1 confirmatory (prefer seeds 310–319).  
6. Phase 2 mlp only if Phase 1 go, primary only.  
7. Sensitivities as misspec-DR-v1.

---

## 6. Open for Round 2 only

1. Exact G6 definition once ⊥ zeros PL (interim in §2.4).  
2. Confirm seeds 310–319 vs reuse 300–309.  
3. Keep Cosine in Phase-0a grid or drop to exploratory-only (Stat/OPL lean drop/last).  
4. SoftAND* constants (c,s)=(1,0.25) vs small grid {(1,0.25),(1.5,0.25)}.

---

## 9. Lock addendum (empty)

```
protocol_version: misspec-latent-alt-v0.2
primary_family: TBD
...
```
