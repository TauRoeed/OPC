# Misspecification experiment — protocol draft (in review)

Status: SUPERSEDED by PROTOCOL_LOCKED.md (all four reviews merged).

Working title: **Does matched DR’s advantage track the value−likelihood projection gap?**

## Scientific claim (narrow)

Inside a fixed affine-bilinear policy class, with common random numbers across γ:

```text
D(γ)  = V_greedy(OPC-affine) − V_greedy(NLL-affine)
DiD   = D(γ*) − D(0)
```

**Claim:** DiD > 0 and ≥ 0.5 CTR pt when a residual widens  
`Δ_proj = V(value oracle) − V(likelihood oracle)`  
in that class, without collapsing the value-oracle room above the logger.

Mechanism prediction (pre-register before confirmatory):

```text
D̂(γ*) ≈ Δ_proj(γ*) − (L_OPC − L_NLL)
```

with estimation losses `L` from the pilot. Large miss of D̂ falsifies the mechanism even if DiD > 0.

## Cross-check log

| Reviewer | Status | Absorbed |
|---|---|---|
| [Statistician](bc-7660b7ba-76f5-5855-b06a-da3f1b7f0dec) | done | Outer replicates; no post-hoc γ; matched arms; diagnostics |
| [OPL expert](bc-73f83774-b33d-5403-95e2-dda2155e92d4) | done | Matched NLL/DM; selection cross; raw DR; argmax gates; CausE/BLOB secondary |
| [Experimental design](bc-8a37bd5e-9cdb-59a5-b302-1dc76d1e4fe1) | done | Calibrate on **Δ_proj** not recovery%; double-center residual; freeze logger T; seed split 100s/200s/300s; DiD primary; anime CausE root-cause gate; NC1 noise control; mlp only vs CausE-mlp |
| Implementability (Sonnet) | pending | code hooks, run tags, GPU budget |

### Consensus resolution

| Issue | Resolution |
|---|---|
| Calibrate γ on recovery% of true_best−logger | **Reject.** Target **Δ_proj(γ*)−Δ_proj(0) ≥ 2.5 pt** and value oracle ≥ **9 pt** above logger |
| (x·a)² as primary residual | **Foil / secondary.** Primary: **double-centered second-index** residual (§1) |
| combined-high as only cell | Primary = Phase-0 winner among {none, combined-high}; default lean **none** for clean misspec; combined-high as robustness |
| OPC-mlp vs CausE-linear | **Forbidden** as primary. mlp slice only OPC-mlp64 vs CausE-cap-mlp64 |
| Headline harmonic DR | **Raw DR** primary; harmonic sensitivity |
| Identifying structural arm | **Matched NLL-affine** (same maps as OPC). CausE-cap / BLOB = secondary / refs |
| Seeds 100–102 | **Dev/pilot only.** Calib 200–202; confirm 300–309 |
| Anime CausE collapse | **Phase 0b hard gate** before any anime confirmatory |

---

## 1. Residual and world

### Propensity-safe build

1. Clean scores `z1` from clean BPR factors (pop=0).
2. Bias → `our_*` for logger/learners (cell ∈ {none, combined-high}).
3. Truth = calibrated sigmoid of `z1 + γ · r`, with `r` from §1 residual.
4. **Freeze logger temperature at γ=0** within a seed so logged actions match across γ (CRN). Report greedy-share drift; re-sharpen only as sensitivity at γ*.
5. Shared uniforms for clicks: `1[U < q_γ]` across γ.

### Residual families (variance-matched, **double-centered** per user and item)

| ID | Definition | Role |
|---|---|---|
| **R-primary** | Second index `z2 = x_cᵀ B a_c`, corr(z1,z2)≈0, `r = ψ(z2)` with `ψ=t²−1`, then double-center | Preferred (widens Δ_proj; not absorbable as item intercept) |
| R-square | Double-centered `ψ(z1)` | Foil; report argmax-change rate |
| **NC1** | IID noise field, double-centered, variance-matched, independent of features | Negative control: must **not** move Δ_proj (>0.5 pt fails) |

### Phase-0a gates (calib seeds 200–202, both datasets, oracles only)

All must pass for the frozen family + γ*:

- **G1** Argmax changes for ≥20% of users vs γ=0  
- **G2** Δ_proj(γ*) − Δ_proj(0) ≥ **2.5** pt (affine class), all 3 calib seeds, both datasets  
- **G3** Value oracle − logger ≥ **9** pt at γ* (room above ~5–7 pt OPC estimation loss)  
- **G4** Logger CTR within ±1 pt of γ=0; ESS within ±20% (frozen T)  
- **G5** NC1 changes Δ_proj by ≤ 0.5 pt  

If no family passes G2 → **stop** (mechanism absent).

Also record: Kendall τ on top-50; main-effect share of residual before/after double-centering; value vs likelihood oracles with ≥2 Adam starts.

---

## 2. Arms

### Phase 1 (identifying) — linear class only

Same `GlobalLinearCorrection`, 20 shared HPO configs across γ (CRN), n=100k primary:

| Arm | Train | Select |
|---|---|---|
| OPC-affine | **raw** DR, cross-fit q̂ | val DR-LB (cross-fit q̂) |
| NLL-affine | logged logistic NLL | val NLL |
| NLL→DR | NLL train | DR-LB select |
| DM→DR | plug-in value of q̂ | DR-LB select |

### Phase 2 (only if Phase 1 DiD looks real)

- OPC-mlp64 vs **CausE-cap-mlp64** (capacity-matched)
- CausE-cap-affine ρ=0, BLOB-L10-nq as **frozen recipes**
- Selection swap: CausE/BLOB trials must log val DR for swap analysis
- Ablations (5 seeds, γ*): oracle-q̂ OPC; IPS q̂=0; harmonic:0.1 vs raw

---

## 3. Seeds and factors

| Role | Seeds | Use |
|---|---|---|
| Dev | 100–102 | Pilot / ops only; **never** confirmatory |
| Calib | 200–202 | Pick residual + γ*; oracle sweeps |
| Confirm | 300–309 (10/dataset) | Locked analysis |

| Factor | Confirmatory levels |
|---|---|
| Residual | frozen primary (+ NC1 equivalence check) |
| γ | 0, γ*/2, γ* (DiD uses 0 vs γ*; mid = dose) |
| Bias cell | frozen primary; **none** secondary (5 seeds) if primary was combined-high |
| n | 100k primary; 25k & 400k at γ* on 5 seeds (estimation vs projection) |
| Dataset | ml always; anime only if **0b** passes |

---

## 4. Endpoints

**Primary (Holm over two comps if both run):**

- P1: DiD vs NLL-affine, combined cell, n=100k, 10 seeds × datasets in scope  
- P2: DiD vs BLOB (secondary class; interpret as method, not pure objective)

**SEOI:** 0.5 CTR pt. Re-estimate DiD SD in pilot; if SD>1.0 add seeds for power ≥0.8.

**Go to claim:** Holm LB > 0; point ≥ 0.5; same sign in ≥7/10 seeds/dataset; NC1 DiD ∈ ±0.3; all guardrails.

**Guardrails:** divergence <5%; range-edge <30%; OPC restored-trial ≥90%; failed worlds (all trials < logger) **reported, not dropped**; HL sensitivity.

---

## 5. Phased execution

**0a** Oracle sweep (families × γ grid × cells) — gates G1–G5.  
**0b** Anime CausE s102 root cause + fix + test; ≥18/20 trials ≥ logger.  
**0c** Ops pilot seed 100, γ∈{0,γ*}, all Phase-1 arms: CRN check, val-DR logging, DiD SD.  
**0d** Lock: commit γ*, family, ranges, D̂, analysis script, seed list.  
**1** Confirmatory linear DiD.  
**2** mlp-matched + refs + ablations.  
**3** Threat: greedy_share 0.95 at frozen recipe.

**Pre-kill (optional, cheap):** existing combined-high, raw DR vs NLL-affine, n=100k. If DR trails despite large Δ_proj already → residual unlikely to rescue.

---

## 6. What not to claim

- General “OPC under misspecification”  
- Training-objective win without selection-swap decomposition  
- OPC-mlp vs CausE-linear  
- OPC−BLOB as pure objective effect  
- %-restored ratios as primary  
- Anime CausE before 0b  
- γ=0 as “confirmation” (it’s baseline)  
- Realism / production residual (existence result for the mechanism)

---

## Open for Sonnet (implementability)

1. Hook in `representation_bias.py` / env for R-primary + double-centering + frozen-T CRN.  
2. Minimal NLL-affine trainer twin of OPC linear (or CausE-cap fork without tie).  
3. Log `val_dr_*` on CausE/BLOB trials.  
4. Run tags: `misspec_p0a_oracles`, `misspec_p1_linear`, …  
5. GPU-h quote for 0a (108 oracle worlds) + confirmatory 10×2×3γ.
