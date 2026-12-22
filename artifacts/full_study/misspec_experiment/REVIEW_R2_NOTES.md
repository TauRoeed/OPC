# Round 2 review notes (latent-alt protocol)

Source draft: `PROTOCOL_DRAFT_latent_alt.md` v2.  
Merge into approval plan only after all four reviewers return.

---

## [Exp-design](bc-817ab7de-6a9d-568d-b448-b4068b51239c) — done

### Binding verdicts
1. **G6/PL:** `PL_G6 = unit_sd(DC(z₂))` (no ⊥).  
   `G6_s = ΔΔ_proj,s(family) − max(0, ΔΔ_proj,s(PL_G6))`; gate `min_s G6_s ≥ 1.5`.  
   Drop “matched variance” interim. Assert post-⊥ PL ≈ 0; never `unit_sd` on it.
2. **Seeds:** Primary confirm **310–319**; secondary may use 300–304 as supportive only (no Holm / no CI claim). Seed ledger required.
3. **Cosine:** Drop from Phase-0a lock grid → exploratory-only; abort if SoftAND*+SoftThresh all fail.
4. **SoftAND*:** Lock **(c,s)=(1,0.25)** only. SoftThresh keeps τ grid.

### Lex order (explicit)
`(bias, candidate, γ)` with bias `none` ≻ `combined-high`;  
candidates SoftAND*(1,0.25) ≻ ST(1) ≻ ST(1.5) ≻ ST(2); then smallest γ*.

### Cell count
~48 γ>0 cells × 3 seeds ≈ 144 oracle evals (acceptable). Cosine/SoftAND grid inflate forking, not GPU.

### Pre-reg flags to merge
- G6 ≈ redundant with G2 under `none` bias — state explicitly.
- Pin whether t uses clean vs biased features for family+PL.
- Phase-1 γ factors: prefer `{0,γ*}` or ensure γ*/2 on calib grid.
- Specify CI method (e.g. paired 90% t over 10 seeds).
- Abort = no confirmatory, no substitute family.

Confidence: G6~80%, seeds~90%, Cosine~85%, SoftAND~75%.

---

## [OPL](bc-cb9bc9ff-b1d8-5474-8002-cb80cfe35611) — done

### Binding verdicts
1. **G6/PL:** Bind (c): `φ_PL = DC(z₂)/sd(DC(z₂))`, no ⊥. Same proj_tag/G,H/m/γ*/α/cell/T/CRN.  
   `G6_s = ΔΔ_proj(F) − ΔΔ_proj(PL)`; pass iff mean≥1.5 **and** min>0.  
   Variance-matched shadow PL = diagnostic only; different proj_tag = sensitivity only.
2. **Seeds:** 310–319 primary; 300–309 within-world robustness only.
3. **Cosine:** Exploratory-only (low-rank separable in normalized facets → weak non-bilinear claim).
4. **SoftAND*:** Single lock (1,0.25).

### Identification notes
- ⊥_clean ≠ escape from biased Phase-1 span; if `combined-high`, also check residual share on biased score span ≤0.05.
- SoftAND*/Cosine remain low-rank separable after DC; BlobClass may absorb — limits Phase-2 Blob claims, not linear Phase-1 DiD.
- Do not claim escape from arbitrary bilinear/Blob capacity.

Confidence: high G6/seeds/Cosine; med-high SoftAND*/Blob absorbability.

---

## [Statistician](bc-b272ad4b-3076-595d-86ee-c4bc70952ae4) — done

### Binding verdicts
1. **G6/PL:** PL never through ⊥. Also residualize PL vs e₁=unit(DC(z̃₁)):  
   `p = DC(z₂) − ⟨DC(z₂),e₁⟩e₁`; `φ_PL = p/sd(p)`.  
   Guard: |corr(DC z₂, DC z̃₁)| > 0.5 ⇒ that proj_tag fails G0 (no redraw).  
   `δ_s = ΔΔ_proj(F,γ*_F) − ΔΔ_proj(PL,γ*_F)`; pass mean≥1.5 and min>0.  
   Shadow PL (P_S of family) + B_raw = T4 diagnostic only.
2. **Seeds:** 310–319 primary; 300–309 descriptive R* vs locked-family only.
3. **Cosine:** Exploratory-only; may log in 0a; fallback SoftAND*→SoftThresh→abort.
4. **SoftAND*:** Lock (1,0.25); c=1.5 logged sensitivity only, ineligible.

### Remaining bugs (must settle)
- **G0 vacuous after exact ⊥** → replace with G0a B(φ)≤1e-8 assert; **G0b** retained var r=‖⊥DC φ_raw‖²/‖DC φ_raw‖² ≥ 0.10 (else ineligible).
- **t from clean Xᶜ,Yᶜ** (pin explicitly).
- Lex order: bias ≻ family ≻ SoftThresh τ ≻ smallest γ*.
- Secondary: if claimed, also on 310–319 + Holm; else descriptive on 300–304 only (no Holm with n=5).

Confidence: G6 structure high / thresholds med; seeds/Cosine high; SoftAND* med.

---

## [Implementability](bc-c80ef188-28ff-5e3a-94d0-cbab3f56b6e4) — done

### Binding verdicts
1. **G6/PL:** PL never through ⊥ (`φ_PL=unit_sd(DC(z₂))`). Family `unit_sd(⊥(φ_raw))` — DC after ⊥ redundant. G6: mean≥1.5 ∧ min>0. SoftThresh ⊥ via catalog accumulation.
2. **Seeds:** 310–319; CRN/T_log path has no coupling that blocks fresh seeds.
3. **Cosine:** Drop from 0a grid (compute cost of oracle fits, not code).
4. **SoftAND*:** Hardcode (1,0.25); always put c,s / τ,s_th in run-key suffix.

### Blockers pinned
Cosine ε=zero-guard; softplus=stable log1p; scale order m^{-1/2}→⊥→unit_sd; proj RNG key `(seed,"proj",m,proj_tag)`; taste-only clean for ⊥; never call no-op `_project_orthogonal_to_linear`.

---

## Final settlement → `PROTOCOL_APPROVAL_latent_alt.md`

| Micro | Settlement |
|---|---|
| G6 pass | mean≥1.5 ∧ min>0 (3/4; drop Exp-design min-only + max(0,·)) |
| PL ⟂ e₁ | Optional T4 only (not gating) |
| G0 | G0a B≤0.05 bug + G0b retained r≥0.10 eligibility |
| Secondary | Default none; 300–304 descriptive only |
| Phase-1 γ | {0,γ*}; γ*/2 only if on calib grid |
| Cosine / SoftAND* / seeds | Unanimous as above |
