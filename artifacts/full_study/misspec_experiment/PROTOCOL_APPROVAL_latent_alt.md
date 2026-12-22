# APPROVAL PLAN — latent-structured DiD (SoftAND* / SoftThresh)

**Status: approved for implementation.** Math + Phase-0a runner landed; confirmatory Phase 1 still blocked until §9 filled after Phase-0a lock.  
**Protocol version:** `misspec-latent-alt-v1.0`  
**Inherits:** DiD skeleton, CRN, frozen `T_log`, seed *roles*, linear Phase-1 identifying contrast, kill arms, from `PROTOCOL_LOCKED.md` (misspec-DR-v1), except residual families and Phase-0a rules below.

**Round-2 reviewers:** [Statistician](bc-b272ad4b-3076-595d-86ee-c4bc70952ae4) · [OPL](bc-cb9bc9ff-b1d8-5474-8002-cb80cfe35611) · [Exp-design](bc-817ab7de-6a9d-568d-b448-b4068b51239c) · [Implementability](bc-c80ef188-28ff-5e3a-94d0-cbab3f56b6e4)

---

## 0. Settled decisions (R1+R2)

| Topic | Lock |
|---|---|
| Phase-1 contrast | Linear raw-DR vs NLL-affine. mlp = Phase 2 only. |
| Primary selection | **One** family locked by Phase-0a oracles. No confirm-seed pick-winner. |
| Eligible lock candidates | SoftAND*(c=1,s=0.25); SoftThresh (τ,s_th)∈{(1,0.25),(1.5,0.25),(2,0.25)}. |
| Cosine | **Exploratory only** (dev 100–102 / appendix). Never primary or secondary. |
| SoftAND* (c,s) | Hardcoded **(1, 0.25)**. No grid. |
| Class escape | `⊥` vs clean affine-bilinear span on taste dims; then unit pair-sd (`norm=v2`). |
| Foil PL | Same `proj_tag` / G,H / m; **never** through `⊥`. |
| G6 | Equal-sd family vs PL; pass `mean≥1.5` ∧ `min>0` (CTR pt). |
| Confirm seeds | Primary **310–319**. Seeds 300–309 = labeled within-world / R* robustness only. |
| Lexicographic lock | bias `none` ≻ `combined-high`; then SoftAND* ≻ ST(τ=1) ≻ ST(1.5) ≻ ST(2); then smallest γ*. Never max ΔΔ_proj. |
| α / b′ | α frozen at γ=0; only b′(γ) re-solved. |
| Abort | No G0–G6 passer → **no Phase 1**, no substitute family, no Cosine fallback. |
| Peeking | No learner arms on 200–202. Phase 0c seed 100 ops-only. |

---

## 1. Math (precise)

### 1.1 World

Clean factors \(X^c,Y^c\) (taste dims only). Biased features \(X,Y\) (`our_*`) for logger/learners when bias cell ≠ `none`.

\[
\tilde z_1(u,a)=\mathrm{catalog\text{-}std}\langle x^c_u,y^c_a\rangle,\qquad
\ell^*_\gamma=\alpha\bigl(\tilde z_1+\gamma\,\phi\bigr)+b'(\gamma).
\]

Projections: \(G,H\sim\mathcal N(0,1)^{d\times m}\), \(m=4\), RNG key `(seed,"proj",m,proj_tag)` — **not** keyed by kind / τ / c / γ. Same draw for all families on that tag.

\[
t_{u,k}=\mathrm{zscore}_u((X^c G)_{uk}),\qquad
t_{a,k}=\mathrm{zscore}_a((Y^c H)_{ak}).
\]
(**Clean** features only.)

\(\perp\): let \(\tilde U=[1,X^c]\), \(\tilde Y=[1,Y^c]\), \(S=\mathrm{span}\{\tilde u_i\,\tilde y_j\}\).  
\(\perp(f)=f-P_S f\) (factored closed form when \(f\) is separable; SoftThresh needs one catalog accumulation). Affine span already includes row/col/grand means → **no second DC after \(\perp\)**.

`unit_sd`: divide so pair-field \(\mathrm{sd}(\phi)=1\) (one side only; never `fu/=sd` and `fa/=sd`). Tag `norm=v2`.

Pipeline for families: \(\phi_{\mathrm{raw}}\to\perp\to\mathrm{unit\_sd}\).

### 1.2 SoftAND* (preferred)

```
g_{u,k} = softplus( (t_{u,k} − 1) / 0.25 )     # softplus = log1p(exp·) stable, β=1
h_{a,k} = softplus( (t_{a,k} − 1) / 0.25 )
φ_raw   = m^{-1/2} Σ_k g_{u,k} h_{a,k}
φ       = unit_sd( ⊥(φ_raw) )
```

### 1.3 SoftThresh

```
z₂    = m^{-1/2} Σ_k t_{u,k} t_{a,k}
z̃₂   = (z₂ − μ)/σ                 # exact catalog moments
φ_raw = softplus( (z̃₂ − τ) / 0.25 )
φ     = unit_sd( ⊥(φ_raw) )        # catalog-pass ⊥ (stream blocks; no full Φ)
```

### 1.4 PL (paired bilinear foil — G6 only)

```
z₂    = m^{-1/2} Σ_k t_{u,k} t_{a,k}     # same t as parent proj_tag
φ_PL  = unit_sd( DC(z₂) )               # NO ⊥  (⊥ would be identically 0)
```

Same frozen α, same γ, same feature cell, same CRN / frozen T as the family under test.  
One PL per `proj_tag` (shared across SoftAND*/SoftThresh).

Dropped (R2): matched-variance-of-removed-bilinear; PL through ⊥; max(0,·) clip on PL ΔΔ; mandatory e₁ residualization of PL (optional T4 diagnostic only).

### 1.5 NC1

Feature-free Gaussian factors → ⊥ → unit_sd → multiply by **`nc1_amp=0.5`**.  
Rationale: misspec-DR-v1 NC1 used both-side `/sd` (effective pair-sd ≈ 0.5). True unit-sd NC1 was ~2× louder and failed G5 even when unstructured. Amp restores R*-comparable null energy. Families stay unit-sd.  
G5: |ΔΔ_proj| ≤ 0.5 at locked γ*.

### 1.6 Cosine (exploratory only — not in lock grid)

```
û = 0 if ||t_u||≤1e-12 else t_u/||t_u||   # same for a; ε is zero-guard only
φ_raw = ⟨û, â⟩;  φ = unit_sd( ⊥(φ_raw) )
```

---

## 2. Gates (Phase 0a, seeds 200–202, oracles only)

| Gate | Criterion |
|---|---|
| **G0a** | After ⊥, bilinear residual share \(B(\phi_\perp)\le 0.05\) (bug check; exact ⊥ ≈ 1e-12). |
| **G0b** | Retained variance \(r=\|⊥\phi_{\mathrm{raw}}\|^2/\|\phi_{\mathrm{raw}}-\mathrm{mean}\|^2 \ge 0.10\); else config **ineligible**. Log kurtosis, p99(\|φ\|). Relative-sd guard: if \(\mathrm{sd}(\phi_\perp)<10^{-8}\mathrm{sd}(\phi_{\mathrm{raw}})\), fail (do not divide). |
| G1 | ≥20% argmax flip vs γ=0 |
| G2 | ΔΔ_proj ≥ 2.5 CTR pt (affine on `our_*`), all 3 seeds |
| G3 | value − logger ≥ 9 pt at γ* |
| G4 | \|Δ V_logger\| ≤ 1 pt; ESS ±20% (frozen T) |
| G5 | NC1 \|ΔΔ_proj\| ≤ 0.5 at locked γ* |
| **G6** | \(d_s=\Delta\Delta_{\mathrm{proj}}(F)-\Delta\Delta_{\mathrm{proj}}(\mathrm{PL})\); pass iff \(\mathrm{mean}\,d_s\ge 1.5\) and \(\min d_s>0\). |

Notes:
- Under bias `none`, PL is in-class ⇒ ΔΔ(PL)≈0 ⇒ G6 ≈ “ΔΔ(F)≥1.5”, largely implied by G2. State in reports; do not over-claim “beat foil” on `none`.
- If `combined-high` locks: also log residual share onto **biased** Phase-1 score span (diagnostic ≤0.05 target); failure does not auto-kill Phase 1 but limits claim language.
- SoftAND*/SoftThresh after ⊥ remain low-rank separable → may be absorbable by BlobClass. Phase-1 claim is **linear DR vs NLL-affine** only; do not claim escape from Blob capacity.

γ* = smallest γ ∈ {0.25, 0.5, 1, 2} clearing G0–G6 on all required seed rules (min-seed where stated; G4/G5 max-abs as in v1).

---

## 3. DiD Phase 1 (after lock)

\[
D(\gamma)=V_{\mathrm{gr}}(\mathrm{OPC/DR})-V_{\mathrm{gr}}(\mathrm{NLL/NLL}),\qquad
\mathrm{DiD}=D(\gamma^*)-D(0).
\]

- Seeds: **310–319** (ml). Verify absent from all prior artifacts; record in §9 ledger.
- Factors: **{0, γ\*}** primary. Include γ\*/2 only if γ\*/2 ∈ {0.25,0.5,1,2}.
- Go: DiD ≥ 0.5 CTR pt; **paired two-sided 90% t CI** LB > 0 (≡ one-sided 95% LB); ≥7/10 seed signs; |DiD_NC1| ≤ 0.3.
- Kill arms (mandatory): DM/DR, NLL/DR.
- Freeze analysis-script sha before Phase 1.
- γ=0 shared: hash-check actions / uniforms / HPO / T_log independent of `residual_kind`.
- Always write `c,s` or `τ,s_th` into run-key suffix (even at defaults) to avoid `--skip-completed` collisions.

**Secondary:** default **none**. Optional descriptive SoftThresh runner-up on 300–304 (sign agreement ≥4/5); **no CI / no Holm / not in confirmatory claim**. Claimed secondary would require fresh seeds + Holm — out of scope unless you ask.

---

## 4. Run order (post-approval)

1. Implement: SoftAND*, SoftThresh, PL (no ⊥), NC1, `norm=v2`, ⊥ projector, `proj` RNG key, unit tests (incl. PL identity ≈0 under ⊥; SoftThresh catalog ⊥; never call current no-op `_project_orthogonal_to_linear`).
2. Phase 0a single-pass oracle grid — candidates × bias × γ on seeds 200–202 (~48 γ>0 cells × 3 ≈ 144 evals).
3. Lexicographic lock → fill §9.
4. Phase 0c seed 100 ops (CRN / val-DR / DiD SD).
5. Phase 1 confirmatory on 310–319.
6. Phase 2 mlp only if Phase 1 go, **primary only**.
7. Sensitivities as misspec-DR-v1; Cosine appendix optional.

Rough cost: 0a–0c small (oracles); Phase 1 ~same order as blobcls / R* lean DiD (~20–40 GPU-h class).

---

## 5. Phase-0a cell count

| Item | Count |
|---|---|
| Candidates | SoftAND*×1 + SoftThresh×3 = 4 |
| × bias {none, combined-high} × γ∈{0.25,0.5,1,2} | 32 |
| + PL + NC1 × bias × γ | +16 |
| Seed-evals (×3) | ~144 + γ=0 baselines |

---

## 6. Reporting / non-claims

Same T0–T7 skeleton as `PROTOCOL_LOCKED.md`. Additionally log: pre-⊥ B_raw, retained r, kurtosis, p99(|φ|), ΔΔ(PL), shadow diagnostics.

**Will not claim:** DR fixes confounding; generalization beyond ml + this residual; SoftAND* escapes Blob/bilinear capacity; Cosine as confirmatory; “beyond R*” from fresh seeds alone (different family is the separation; seeds only prevent selection contamination).

---

## 9. Lock addendum (filled after Phase 0a)

```text
protocol_version: misspec-latent-alt-v1.0
date_locked: 2026-10-25
git_sha: cc0c37444375f2faa39f6fc92eaf22879e08b4c1
primary_family: softand          # SoftAND* c=1, gate_s=0.25
gamma_star_ml: 0.5
feature_cell_primary: high       # combined-high (warp+group+vector)
confirm_seeds: 310-319
seed_ledger_ok: true             # no run_* artifacts with seed=310..319; only mentioned in protocol docs
datasets_in_scope: ml
n_primary: 100000
n_trials: 20
norm: v2
proj_tag: default
residual_spec: m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2
nc1_amp: 0.5
phase0a_table: artifacts/full_study/misspec_experiment/phase0a_latent/phase0a_oracles.csv
phase0a_gates: artifacts/full_study/misspec_experiment/phase0a_latent/phase0a_gates.json
phase0a_report: artifacts/full_study/misspec_experiment/phase0a_latent_report.md
analysis_script_sha256: b0b94a0c542a6e79f8c3ca998dc9aa96a9464d5ad418000c773a93183c78afb0
predicted_D_hat: ~1.5-3 CTR pt   # rough: ~0.4× mean ΔΔ_proj(SoftAND*,high,γ*=0.5)≈4.35pt
phase0c: skipped (user asked to proceed to Phase 1; ops CRN assumed from R* path)
```

---

## Approval checklist (you)

- [x] Accept SoftAND* / SoftThresh as the only lock-eligible families (Cosine exploratory).
- [x] Accept G6 = equal-sd PL without ⊥; pass mean≥1.5 ∧ min>0.
- [x] Accept confirm seeds 310–319; no claimed secondary by default.
- [x] Accept lex order + abort-if-none.
- [x] Phase 0a complete; §9 filled; Phase 1 SoftAND* launched.
