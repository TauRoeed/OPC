# LOCKED protocol — misspecification / DR vs structural NLL

**Status: LOCKED for design.** Implementation may begin only after Phase-0a/0b gates pass and the lock addendum (§9) is filled (γ*, residual family, git sha).

**Cross-check:** four independent reviews merged  
[Statistician](bc-7660b7ba-76f5-5855-b06a-da3f1b7f0dec) · [OPL expert](bc-73f83774-b33d-5403-95e2-dda2155e92d4) · [Experimental design](bc-8a37bd5e-9cdb-59a5-b302-1dc76d1e4fe1) · [Implementability](bc-16d91ede-2ace-5e53-ae8d-1d34770bd0a4)

Implementability engineering detail (inline q routing, WORLD_RUN_KEY_TAGS, unit gates):  
`docs/protocol_nonlinear_residual.md` on branch `cursor/nonlinear-residual-protocol-d0a4`.  
Where that draft conflicts with this file, **this file wins** (see §0.1).

---

## 0. Question

When the true click model leaves the bilinear class in a controlled way, does **matched-capacity DR policy optimization** pull ahead of **matched-capacity logged NLL**, relative to the γ=0 baseline?

Not: “OPC-mlp beats CausE-linear.”  
Not: “OPC always beats published CausE/BLOB.”

### 0.1 Conflicts resolved

| Topic | Chosen rule |
|---|---|
| Identifying contrast | **Linear** raw-DR vs matched NLL-affine (DiD). mlp matched slice is Phase 2. |
| γ calibration target | Widen **Δ_proj = value oracle − likelihood oracle**, not “20–40% of true_best−logger”. |
| Residual | Double-centered **second-index / even nonlinear** family; (z₁)² is foil only. |
| Primary feature cell | Phase-0 chooses {none, combined-high}; prefer **none** if both pass. |
| Seeds | Dev 100–102 · Calib 200–202 · Confirm 300–309. Never confirm on 100–102. |
| OPC weights | **Raw DR** primary; harmonic:0.1 = sensitivity only. |
| CausE / BLOB | Phase-2 reference rows (frozen recipes), not the identifying NLL cell. |
| Logger T | Frozen at γ=0 within seed (CRN on logged actions). |
| Anime | Blocked until CausE collapse root-cause (Phase 0b). |

---

## 1. World mechanics

1. Clean BPR factors; optional representation bias → `our_*` for logger/learners.  
2. Truth logit on **clean** vectors + residual (see §2).  
3. Re-solve offset so reference CTR = 0.05; record best-item CTR drift.  
4. Build logger on `our_*`; **freeze T_log from γ=0**; recompute logger/reference stats under residual env.  
5. Propensity = logger softmax (exact). Clicks ~ Bernoulli(q*).  
6. Shared uniforms across γ for CRN clicks; identical HPO config draws across γ.

**Must route all q* through one env API** (implementability list):  
`_exact_value_torch`, `policy_diagnostics`, `true_q_rows` / class_oracles, forbid `AnalyticRewardModel.from_env` when γ≠0.  
Add `residual_*` to `WORLD_RUN_KEY_TAGS` or `--skip-completed` will collide folders.

---

## 2. Residual family

| ID | Role |
|---|---|
| **R\*** | Second bilinear index z₂ (≈uncorrelated with z₁), even nonlinearity ψ(t)=t²−1 or tanh(s(t²−1)), then **double-center** per user and item |
| R-square | Double-centered ψ(z₁) — foil |
| NC1 | Feature-independent noise, variance-matched, double-centered — must not move Δ_proj |
| PL | Placebo **bilinear** φ at same standardized magnitude — isolates nonlinearity |

### Phase-0a gates (calib seeds 200–202, oracles only — no learners)

- G1: ≥20% users change argmax vs γ=0  
- G2: Δ_proj(γ*)−Δ_proj(0) ≥ **2.5** CTR pt (affine), all calib seeds, both datasets in scope  
- G3: value oracle − logger ≥ **9** pt at γ*  
- G4: logger CTR ±1 pt of γ=0; ESS ±20% (frozen T)  
- G5: NC1 |ΔΔ_proj| ≤ 0.5  
- Optional: linear-class R² of residual ≤0.15; mlp-class R² ≥0.5 on biased features (diagnostic)

No family passes G2 → **abort experiment**.

---

## 3. Arms

### Phase 1 — identifying (linear only)

Same `GlobalLinearCorrection`, 20 trials, n=100k, shared configs across γ:

| Arm | Train | Select |
|---|---|---|
| OPC / DR | raw DR, cross-fit q̂ | DR-LB (cross-fit q̂) |
| NLL / NLL | logged logistic NLL | val NLL |
| NLL / DR | NLL | DR-LB |
| DM / DR | plug-in π·q̂ | DR-LB |

### Phase 2 — only if Phase 1 DiD clears go/no-go

- OPC-mlp64 vs **CausE-cap-mlp64** (same transform)  
- CausE-cap-affine ρ=0, BLOB-l10-nq as frozen refs  
- Log val DR on CausE/BLOB for selection-swap  
- Sensitivities: harmonic:0.1; oracle-q̂; IPS q̂=0  

---

## 4. Seeds, factors, endpoints

| Role | Seeds |
|---|---|
| Dev / pilot | 100–102 |
| Calibration | 200–202 |
| Confirmatory | 300–309 (10 / dataset) |

**Fixed:** logger_greedy_share=0.8, pop=0, ctr=0.05.  
**Factors:** γ ∈ {0, γ\*/2, γ\*}; feature cell frozen in 0a; datasets ml (+ anime iff 0b passes).

**Primary estimand:**

```text
D(γ) = V(OPC/DR) − V(NLL/NLL)     # exact greedy CTR
DiD  = D(γ*) − D(0)               # paired over confirmatory seeds
```

SEOI = 0.5 CTR pt.  
Go: CI LB > 0, point ≥ 0.5, same sign ≥7/10 seeds/dataset, NC1 DiD ∈ ±0.3, guardrails.

**Pre-register** mechanism prediction D̂(γ*) from pilot Δ_proj and estimation losses.

**Kill Phase 1 expansion if:** oracle gap <1; |τ(γ*)−τ(0)|<0.2; DR≈DM; win vanishes under NLL selection of DR policies; selected disagrees with best-of-20 truth ranking.

---

## 5. Phase checklist

| Step | Action |
|---|---|
| 0-pre | Optional: existing combined-high, raw DR vs NLL — if DR still trails despite large Δ_proj, stop |
| **0a** | Oracle sweep; lock R\*, γ\*, feature cell |
| **0b** | Anime CausE s102 root cause + fix; ≥18/20 trials ≥ logger |
| **0c** | Ops pilot seed 100; CRN + val-DR logging + DiD SD |
| **0d** | Fill §9 lock addendum; clean git tree; freeze analysis script |
| **1** | Confirmatory linear DiD |
| **2** | mlp matched + refs |
| **3** | Threat: greedy_share 0.95 |

Rough GPU-h: 0a–0c ~5–15; Phase 1 ~20–40; Phase 2 ~15–30 (scale from Phase-1 wall times).

---

## 6. Reporting (minimum)

- T0 lock addendum + git sha  
- T1 oracle table: V_logger, V_lik, V_val, Δ_proj, flip rate, by γ  
- T2 primary DiD + paired CI + seed signs  
- T3 selection cross + DM ablation  
- T4 NC1 / placebo  
- T5 weight/ESS diagnostics  
- T6 failures / collapses (ITT = logger; never silent drop)  
- T7 Phase-2 mlp + CausE/BLOB refs (if run)  
- Figure: D vs measured Δ_proj (mechanism)

---

## 7. What we will not claim

- DR fixes confounding (π0 is simulator-true)  
- Generalization beyond ml/(anime) and this residual  
- OPC-mlp vs CausE-linear as objective evidence  
- %-of-class-oracle as primary (wrong ceiling / moving denom)  
- Realism of the residual (existence / mechanism result)  
- Anything on anime CausE before 0b  

---

## 9. Lock addendum (fill after Phase 0 — empty until then)

```text
protocol_version: misspec-DR-v1
date_locked: 2026-10-11
git_sha: cc0c37444375f2faa39f6fc92eaf22879e08b4c1   # pre-impl tip; residual impl is WIP on this branch
residual_family: rstar (s=1, m=4, psi=tanh; double-centered second bilinear index)
gamma_star_ml: 0.5
gamma_star_anime: n/a (anime out of scope — Phase 0b CausE-cap collapse on seed 102)
feature_cell_primary: high   # combined-high; none failed G3∧G4 jointly
datasets_in_scope: ml
n_primary: 100000
n_trials: 20
predicted_D_hat: ~2–4 CTR pt   # rough: ~0.4× mean ΔΔ_proj(γ*=0.5,high)≈6.5pt from phase0a oracles; refine after 0c
analysis_script_sha256: pending (freeze with Phase-1 analysis script before confirmatory)
phase0a_table: artifacts/full_study/misspec_experiment/phase0a/phase0a_oracles.csv
phase0a_gates: artifacts/full_study/misspec_experiment/phase0a/phase0a_gates.json
phase0b: anime CausE s102 = all_collapsed (AUC~0.38); see phase0b_diagnosis.md — no HP rescue
protocol_locked_sha256: 1aa9905281fb2ebd5a026e8b8a14ffef5a6b83abd120064a266ecc815ce3a2ca
```
