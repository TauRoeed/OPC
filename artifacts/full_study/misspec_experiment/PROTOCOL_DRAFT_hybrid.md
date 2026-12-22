# DRAFT — NLL + OPC hybrid (assumption + value)

**Status:** DRAFT for approval. Do not implement until §9 is filled and four reviews sign off.  
**Inherits:** CRN, frozen `T_log`, linear Phase-1 capacity, raw-DR weights, cross-fit q̂, seed roles from `PROTOCOL_LOCKED.md` / SoftAND addendum.  
**Does not replace** the locked Phase-1 estimand \(D=V(\mathrm{OPC/DR})-V(\mathrm{NLL/NLL})\). Hybrid is a **new arm family**.

---

## 0. Motivation (from completed DiD)

| Regime | Pure NLL | Pure OPC/DR | Reading |
|---|---|---|---|
| γ=0 (bilinear truth) | wins / ties | trails ~1 pt | likelihood matches world |
| SoftAND/SoftThresh γ≤0.75 | still ahead | DiD ≈ 0 | residual too weak vs linear channel |
| γ=100 (φ-dominated) | collapses | DiD +3.8…+7.2 | value objective needed |
| R\* γ=0.5 | mixed | DiD +1.53 GO | mid misspec already favors DR |

**Scientific ask:** Can a responsible combination keep γ=0 near-NLL performance while capturing γ≫0 DR wins?

**Already in codebase (not a joint train loss):**
- `nll_dr` = NLL train + DR-LB select (selection hybrid / kill arm).
- `kl` / `kl_crm` = DR + KL to logger (OPL multi-term; **not** NLL).
- No `α·NLL+(1−α)·DR` train loss; no NLL→DR schedule.

---

## 1. Candidate designs (pre-review)

| ID | Form | Pros | Cons |
|---|---|---|---|
| **H1 Sequential** | Train NLL for fraction \(f\) of epochs (or until val-NLL plateaus), then switch to raw DR | No loss-scale mixing; clear “assumption then value”; easy ablations | Path-dependent; needs epoch budget split |
| **H2 Mixture** | \(L=\lambda\,\tilde L_{\mathrm{NLL}}+(1-\lambda)\,\tilde L_{\mathrm{DR}}\) with scaled losses | Single objective; λ continuum | Scale calibration is delicate; clicks bias only on NLL term |
| **H3 DR + NLL regularizer** | \(L=L_{\mathrm{DR}}+\beta L_{\mathrm{NLL}}\) (β small) | OPL-primary with soft bilinear prior | Same scale issue; β≠λ semantics |
| **H4 Init-only** | NLL warm-start weights → pure DR fine-tune from scratch Optuna on DR only | Minimal; tests “is good init enough” | May forget NLL quickly |
| **H5 Selection-only** | = existing `nll_dr` | Already implemented | Does not change train objective |

**Rejected a priori:** sharing one Optuna trial across pure-NLL and pure-DR arms (destroys independent estimands); replacing OPC or NLL in the locked DiD contrast.

---

## 2. Four-model reviews (Round 1 → corrections)

### 2.1 Statistician

**Estimand.** Hybrid \(\pi_{\mathrm{H}}\) has **no** closed-form M-estimator identity. Report:
- Primary descriptive: \(V_{\mathrm{gr}}(\pi_{\mathrm{H}})\) and  
  \(\Delta_{\mathrm{H|NLL}}=V(\mathrm{H})-V(\mathrm{NLL})\), \(\Delta_{\mathrm{H|OPC}}=V(\mathrm{H})-V(\mathrm{OPC})\).
- Secondary DiD-style: \(D_{\mathrm{H}}(\gamma)=V(\mathrm{H})-V(\mathrm{NLL})\), \(\mathrm{DiD}_{\mathrm{H}}=D_{\mathrm{H}}(\gamma^\star)-D_{\mathrm{H}}(0)\).  
  Interpret as “hybrid vs likelihood under misspec,” **not** as DR superiority.

**Scale.** Raw BCE and raw DR live in different units. Unscaled \(L_{\mathrm{NLL}}+L_{\mathrm{DR}}\) is scientifically undefined (λ absorbs arbitrary units).  
**Correction:** Either (i) sequential (H1/H4 — no mix), or (ii) **pilot-calibrated** scale \(s\) so \(\mathrm{median}\|\nabla_\theta L_{\mathrm{NLL}}\|_2 \approx \mathrm{median}\|\nabla_\theta L_{\mathrm{DR}}\|_2\) on one frozen init (seed 100, γ=0), then freeze \(s\) for all confirmatory runs. Never tune \(s\) on confirmatory seeds.

**γ=0 guardrail.** Hybrid must not *systematically* beat a well-specified MLE by exploiting DR noise. Require:
- G_well: mean \(V(\mathrm{H})-V(\mathrm{NLL})\) at γ=0 ∈ \([-\varepsilon, +0.3]\) pt with ε=0.5 (allow small DR noise; forbid large “cheating”).

**Multiplicity.** λ or \(f\) grid → lexicographic lock on pilot, then one confirmatory λ\*/f\* (same discipline as SoftAND γ\*).

### 2.2 OPL theorist

**What each term does.**
- NLL: proper scoring for Bernoulli clicks under score map \(z_\theta(u,a)\); induces ranking via same bilinear (affine) scores. Click bias \(b\) is NLL-only calibration.
- DR (direct, raw weights): pathwise \(\nabla \widehat V_{\mathrm{DR}}\); consistent for \(V(\pi)\) if q̂ consistent **or** propensities correct (double robustness). Cross-fit q̂ required (already study default).

**Joint train.** Simultaneous mix is **not** doubly robust for \(V\) and **not** an MLE. It is a composite objective. Claims must be empirical (“works under this misspec”), not “still DR.”

**Click bias.** During DR phase / DR term: either (a) freeze \(b\) after NLL phase, or (b) drop \(b\) from ranking (already true: policy = softmax(scores/T), scores exclude \(b\)).  
**Lock:** learn \(b\) only while NLL term active; freeze \(b\) under pure DR steps (H1/H4). For H2, learn \(b\) only through NLL term (DR term does not touch \(b\) — already true if DR uses `policy_prob` not `click_logits`).

**Logit scale \(s\).** Shared; learn throughout. NLL and DR both use \(s\cdot\langle u',a'\rangle\).

**Propensities.** DR term needs logged π_b; NLL does not. Keep `propensity_mode=logged`.

**vs KL-to-logger.** KL regularizes toward logging policy; NLL regularizes toward **click-likelihood geometry**. Different. Do not conflate hybrid with `kl`.

### 2.3 Experimental design

**Worlds (reuse completed artifacts where possible).**
| Cell | γ | Why |
|---|---|---|
| R\* high | 0, 0.5 | known GO mid-misspec for pure DR |
| SoftAND\* high | 0, 0.5, 100 | fail at 0.5, GO at 100 — hybrid stress test |
| SoftThresh τ=1.5 high | 0, 100 | strongest latent oracle gap; optional if budget |

**Arms (every cell):**
| Arm | Train | Select |
|---|---|---|
| OPC/DR | raw DR | DR-LB |
| NLL/NLL | NLL | val NLL |
| NLL/DR | NLL | DR-LB | (existing kill) |
| **H-seq** | NLL → DR (locked \(f\)) | DR-LB |
| **H-mix** | scaled mix (locked λ) | DR-LB |
| DM/DR | DM | DR-LB | (optional budget cut)

**Seeds:** pilot 100–102; lock λ\*/f\* on 100–102; confirmatory 310–319 (SoftAND cells) / 300–309 (R\*) — **same CRN as existing DiD** so pure OPC/NLL are free baselines.

**Primary go (hybrid worth keeping):**
1. G_well (γ=0): \(V(H)-V(\mathrm{NLL}) \ge -0.5\) pt (mean over confirmatory).
2. G_misspec: at the hard cell (SoftAND γ=100 **or** R\* γ=0.5), \(V(H)-V(\mathrm{NLL}) \ge 0.5\) pt and CI LB>0, signs ≥7/10.
3. G_dominate: at that cell, \(V(H) \ge \max(V(\mathrm{NLL}), V(\mathrm{OPC})) - 0.3\) pt (hybrid not strictly dominated).
4. G_kill: H-seq/H-mix beat `nll_dr` by ≥0.3 pt mean at misspec cell (else selection-only was enough).

**Abort hybrid line if:** G_well fails badly (< −1 pt) **or** G_misspec fails on both R\*@0.5 and SoftAND@100.

### 2.4 Implementability

**Code (minimal):**
1. `HybridMixPolicyLoss` in `custom_losses.py`: needs q̂ **and** click_logits;  
   `forward = (1-λ)*DRPolicyLoss(...) + λ*s*LoggedNLLPolicyLoss(...)` with frozen scale `s`.
2. `nll_dr_ft` schedule in `training_utils.run_train_loop` / trial: for epoch `< f*E` use NLL criterion (+ click bias on); else DR (+ freeze bias).
3. Wire methods `hybrid_mix`, `hybrid_seq` in `run_full_study.py` baselines (or OPC-like with flags).
4. Extend `VALID_POLICY_LOSSES` with `nll_dr_mix` name **or** keep loss=`dr`/`nll` and schedule outside loss name (prefer schedule outside for H1).
5. Unit tests: γ=0 one-batch grad finite; λ=0 equals DR; λ=1 equals NLL; f=0 equals DR; f=1 equals NLL.
6. Docs: paragraph in `docs/training_losses.md`.

**Ops:** ~6 arms × 3 γ × 10 seeds × ~8 min ≈ **24 GPU-h** for SoftAND curve; R\* mid add ~8 GPU-h. Feasible on 4× free GPUs overnight.

---

## 3. Round-2 settlements (locked if you approve)

| # | Decision |
|---|---|
| S1 | Hybrid is a **new arm**; never replaces OPC or NLL in locked DiD tables. |
| S2 | **Primary method to ship first:** **H1 Sequential (NLL→DR)** with fraction \(f\in\{0.25,0.5,0.75\}\) on pilot; lock one \(f^\star\). H4 (init-only, f≈0.1 then full DR) as nested special case in same sweep. |
| S3 | **Secondary:** **H2 Mixture** with pilot grad-norm scale \(s\) frozen; λ∈{0.25,0.5,0.75}. Only if H1 shows signal (saves budget). |
| S4 | Select hybrid by **DR-LB** (same as OPC) — tests value under misspec; report val-NLL as diagnostic. |
| S5 | Raw DR weights (`none`); direct gradient; linear transform; cross-fit q̂=5; n=100k; 20 trials; matched Optuna CRN with opc seed_label. |
| S6 | Click bias: on during NLL phase; **frozen** during DR phase (H1). |
| S7 | Confirmatory cells: SoftAND γ∈{0,0.5,100} + R\* γ∈{0,0.5}. SoftThresh optional. |
| S8 | Do **not** claim double robustness or MLE for hybrid; claim empirical interpolation. |
| S9 | Lexicographic lock of \(f^\star\): pass G_well on pilot → max G_misspec on SoftAND γ=100 pilot → smallest \(f\). |

---

## 4. Proposed method (concrete)

### 4.1 H-seq (primary)

```text
model: GlobalLinearCorrection + learnable logit scale s (+ click bias b)
phase A (epochs 1 .. floor(f E)):  L = LoggedNLL(z_θ, r)   # b trainable
phase B (remaining epochs):        L = -DR_raw(π_θ, q̂, π_b, r)  # b frozen
select: DR lower bound on val (cross-fit q̂), same as OPC
```

Interpretation: MLE fit under bilinear click assumption, then move parameters along the DR value landscape without destroying calibration bias.

### 4.2 H-mix (secondary, if H-seq works)

```text
L = (1-λ) L_DR + λ s_pilot L_NLL
s_pilot frozen from seed-100 γ=0 median grad-norm match
b trainable via NLL term only
select: DR-LB
```

### 4.3 Controls (always)

Pure OPC, pure NLL, `nll_dr` (selection hybrid). Optional DM.

---

## 5. Trial plan

### Phase H0 — implement + unit tests (~0.5 d)
- Losses, schedule, CLI `--hybrid-frac` / `--hybrid-lambda` / `--hybrid-nll-scale`
- Equality checks λ∈{0,1}, f∈{0,1}

### Phase H0a — pilot lock (seeds 100–102, SoftAND high)
| Arm | γ | f or λ |
|---|---|---|
| H-seq | 0, 100 | f∈{0.25,0.5,0.75} |
| OPC, NLL, nll_dr | 0, 100 | — |

Lock \(f^\star\) via S9. Smoke R\* γ=0.5 with \(f^\star\) only.

### Phase H0b — mixture scale (only if H-seq G_misspec weak but G_well ok)
- Estimate \(s\) once; λ grid on same pilot cells; lock λ\*.

### Phase H1 — confirmatory
| Cell | Seeds | Arms | γ |
|---|---|---|---|
| SoftAND\* | 310–319 | OPC, NLL, nll_dr, H-seq(\(f^\star\)) [, H-mix] | 0, 0.5, 100 |
| R\* | 300–309 | same | 0, 0.5 |

**Endpoints:** tables of \(V_{\mathrm{gr}}\); Δ vs NLL / vs OPC; G_well / G_misspec / G_dominate / G_kill; per-seed signs.

### Phase H2 — (optional) SoftThresh τ=1.5 @ {0,100} with locked hybrid only.

---

## 6. What we will / will not claim

**Will:** Under bilinear misspec strength γ, a scheduled NLL→DR hybrid can retain near-NLL value at γ=0 and improve on NLL when φ dominates; compare to selection-only `nll_dr`.

**Will not:** Claim hybrid is DR or MLE; claim SoftAND mid-γ fixed without γ→∞; replace locked SoftAND/R\* DiD primary contrast; tune scale/λ on confirmatory seeds.

---

## 7. Open items for your approval

- [ ] Accept H-seq as primary, H-mix secondary (S2–S3)?
- [ ] Accept gates G_well / G_misspec / G_dominate / G_kill (§2.3)?
- [ ] Confirmatory cells SoftAND {0,0.5,100} + R\* {0,0.5} (S7)?
- [ ] Freeze click bias in DR phase (S6)?
- [ ] Budget: skip SoftThresh until H1 clears?
- [ ] Prefer only H-seq (drop H-mix entirely) to cut complexity?

---

## 9. Lock addendum (fill after H0a)

```yaml
protocol: misspec-hybrid-v0.1
primary: hybrid_seq
f_star: null
lambda_star: null   # or n/a
nll_scale_s: null   # mix only
cells: []
commit: null
```
