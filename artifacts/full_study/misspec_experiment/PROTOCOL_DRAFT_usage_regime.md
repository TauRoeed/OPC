# PROTOCOL DRAFT — Method usage manual + observable geometry regime

**Status:** SUPERSEDED — see `PROTOCOL_LOCKED_usage_regime.md` (2026-12-11 Asia/Jerusalem)  
**Depends on:** Paper A audit + Paper B matched-\(B\) (`paper_ab_RESULTS.md`, `NOTE_audit_structure_phone.pdf`)  
**SoftAND-geometry:** still NO-GO as novelty; this is the **extension** track.

---

## 0. Goal

Turn the torture chamber into a **method usage manual**:

> Given logged bandit data and a locked score class \(\mathcal{F}\), which arm should you ship — **SGD-NLL**, **converged ETO/DM**, **DR/OPC**, or **capacity-up** — and can you estimate how far the problem is from the likelihood loss without knowing \(\gamma\) or oracle \(B\)?

Oracle \(B=\Delta\Delta_{\mathrm{proj}}\) stays the **lab ruler**. The product is an **observable plug-in** \(\widehat{B}\) or a **regime label** \(\widehat{R}\in\{\texttt{ETO-OK},\texttt{DR-residue},\texttt{capacity-first},\texttt{inconclusive}\}\).

---

## 1. Literature anchors (what is already known)

| Line | Claim about *when* | Implication for us |
|---|---|---|
| Dudík et al. DR (2011); Jiang–Li DR-RL | DR consistent if **either** reward model **or** propensities OK; often lower variance than IPS | With **known** \(\pi_0\) (our sim), DR’s remaining edge must come from **value geometry / optimization**, not propensity identification |
| Hu–Kallus–Mao “Fast rates for CLO” (2021) | Under **well-spec** \(\mathcal{F}\), **ETO can beat** integrated ERM on regret rates; under **misspec**, IERM keeps best-in-class in \(\Pi_{\mathcal{F}}\) | Matches Paper A (γ=0 → ETO/DM wins) vs Paper B (residuals → DR residue) |
| Elmachtoub–Grigas SPO / SPO+ | Train for **decision error**, not prediction error, especially under misspec | DR/OPC ≈ decision-aware path in bandits; SPO is the OR sibling |
| Qi et al. ETO vs IEO stochastic dominance (2023) | Well-spec + enough data: ETO **stochastically dominates** IEO regret; misspec reverses | Exact theoretical twin of our A→B split |
| Voloshin et al. OPE empirical study (NeurIPS Datasets 2021) | **No universal winner**; mismatch, horizon, stochasticity flip HM vs DM | Manual must be **conditional**, not “always DR” |
| Jeunen et al. Joint Policy-Value / log-IPS | CE/NLL and IPS-style objectives differ under stochastic rewards; log-IPS stabilizes “winner-take-all” | Recsys already knows CE≠value; we need a **dial for when that gap matters** |
| Saito / propensity contradiction; production critiques of IPS | Propensity pathologies in real recsys | Our known-\(\pi_0\) chamber is cleaner than production — manual must flag that |

**Gap (possible contribution):** theory says “well-spec → ETO; misspec → IEO/DR,” but practitioners lack an **observable** for which regime they are in. Our chamber can **calibrate** proxies against oracle \(B\) and against \(D_{\mathrm{DM}}\).

---

## 2. Candidate observable regime proxies (pre–model-consult ranking)

Ranked for (i) computable from logged data + fits, (ii) killable in our sim, (iii) maps to NLL/DM/DR advice.

| Pri | Proxy | Sketch | Advice map | Kill if |
|---|---|---|---|---|
| P0 | **Three-arm gap vector** | Fit SGD-NLL, DM, DR on same fold; report \((D, D_{\mathrm{DM}}, \Delta_{\mathrm{ETO}})\) | If \(\lvert D_{\mathrm{DM}}\rvert\!\ll\!\lvert D\rvert\) → ship DM/converged ETO, not “DR”; if \(D_{\mathrm{DM}}\!\gg\!0\) → DR residue | Useless if always \(D_{\mathrm{DM}}\!\approx\!0\) even under R\* (contradicts Paper B) |
| P1 | **\(\widehat{B}_{\mathrm{obs}}\) (nested DR)** | \(\widehat{V}_{\mathrm{DR}}(\hat\pi_{\mathrm{DM}})-\widehat{V}_{\mathrm{DR}}(\hat\pi_{\mathrm{NLL}})\) with outer cross-fit (GPT flagship) | CI∋0 → NLL/ETO-OK; stable \(>0\) → DM/DR territory | Fails to rank oracle \(B\); SoftThresh > R\* at matched \(B\) |
| P2 | **Argmax disagreement** | Fraction of contexts where \(\arg\max s_{\mathrm{NLL}}\neq\arg\max \hat q\) (or top-\(K\) Jaccard) | High disagreement → not ETO-OK | Flat across γ ladder |
| P3 | **Residual R² of \(\hat q\) after bilinear** | Fit bilinear on features; residual variance of \(\hat q\) or of logged \(r\) after projection onto \([x,a,x{\cdot}a]\) | High residual → misspec / try DR or capacity | Collapses SoftThresh vs R\* (loudness only) |
| P4 | **Capacity sensitivity** | \(\Delta D\) when swapping linear→mlp64 under same objective | If NLL improves more than DR → capacity-first | Always zero |
| P5 | Weight ESS / clip mass | Already failed as primary dial | Diagnostic only | — |

**Flagship bet (pre-consult):** **P0 + P1** — the usage manual’s first page is the three-arm audit; the geometry dial is disagreement / \(\widehat{B}_{\mathrm{DM}}\) calibrated to oracle \(B\) on the residual ladder.

---

## 3. Usage manual flowchart (draft)

```
1. Fit three arms: SGD-NLL, DM (converged q̂), DR  [same F, same splits]
2. Compute Δ_ETO = DM − NLL and D_DM = OPC − DM
3. If |D_DM| ≈ 0 and Δ_ETO ≫ 0:
      → REGIME ETO-OK / optimizer confound
      → Ship DM or converge NLL; do NOT claim DR
4. Else if D_DM ≫ 0 (CI clear):
      → REGIME DR-residue
      → Keep DR; optionally check capacity (5)
5. Fit mlp64 NLL (and optionally mlp-q̂):
      If NLL_mlp ≫ NLL_lin and beats DR_lin:
      → REGIME capacity-first
6. Optional: compute B̂_DM / argmax disagreement
      If high and D_DM > 0 → consistent with misspec structure
7. If signals conflict → REGIME inconclusive; A/B test online
```

---

## 4. Simulator falsification plan (reuse chamber)

| Step | Cell | Expectation |
|---|---|---|
| F1 | γ=0 bias=none (Paper A) | Proxy → ETO-OK; \(\widehat{B}\) small; \(D_{\mathrm{DM}}\le 0\) at large \(N\) |
| F2 | R\* @ matched mid/high \(B\) | Proxy → DR-residue; \(\widehat{B}\) tracks \(B\); \(D_{\mathrm{DM}}>0\) |
| F3 | SoftThresh @ matched \(B\) | \(\widehat{B}\) similar to R\* but **learner** \(D_{\mathrm{DM}}\) smaller (structure) — proxy must not treat SoftThresh as “more DR” just because loud |
| F4 | SoftAND mlp64 γ=2 | Proxy → capacity-first |
| Kill | Any proxy that ranks SoftThresh > R\* for DR need at matched \(B\) | Loudness confound (same failure mode as equal-γ SoftAND) |

Seeds: 320–329 CRN with Paper A/B where possible. Metric: accuracy of regime label vs oracle regime from \((B, D_{\mathrm{DM}}, \text{capacity flip})\); Spearman(\(\widehat{B},B\)).

---

## 5. Novelty odds (blunt, pre-consult)

| Deliverable | Odds it is more than a checklist |
|---|---|
| Three-arm audit manual alone | Low — engineering hygiene (still publishable workshop) |
| Observable \(\widehat{B}\) that tracks oracle \(B\) **and** predicts SoftThresh≠R\* at matched dose | Medium — actual contribution |
| End-to-end “always pick DR when \(\widehat{B}>t\)” | Low — Voloshin already says no universal winner |

**Best framing:** *A usage manual for NLL vs DM vs DR in restricted-class OPL, with an observable plug-in for decision-gap regime calibrated in a residual dial.* SoftAND stays a falsifier, not the product.

---

## 6. Model consult fold-in

### 6.1 GPT ([bc-ed938068](bc-ed938068-be7e-5988-832a-055ccd1cf2c3)) — folded

**Core claim:** a deployable “geometry” parameter is **not identifiable** without overlap/nuisance assumptions. Target a **cross-fitted policy-contrast diagnostic**, not another ESS-like intrinsic score.

**Flagship (overrides draft P1 wording):** nested DR likelihood-to-value gap
\[
\widehat{B}_{\mathrm{obs}}
=\widehat{V}_{\mathrm{DR}}(\hat\pi_{\mathrm{DM}})
-\widehat{V}_{\mathrm{DR}}(\hat\pi_{\mathrm{NLL}}),
\]
policies + nuisances trained inside each outer fold. CI∋0 → NLL; stable positive → DM/DR territory.

**Also ranked:** DM correction distance \(\widehat{D}_{\mathrm{DM}}\); val-NLL ↔ DR-value rank discordance; boundary-weighted residual stress; capacity/optimizer learning curves. Weight tails = **feasibility veto**, not regime dial.

**Manual nodes GPT:** (1) propensities/tails OK? (2) converge + cross-fit (3) capacity help? (4) NLL≈DM away from ties? (5) \(\widehat{B}_{\mathrm{obs}}>0\)? (6) \(\widehat{D}_{\mathrm{DM}}\) negligible → DM (7) else DR (8) fold instability ≠ geometry.

**Kill:** equal-γ / different-\(B\) collapse; weak rank corr with oracle \(B\); selection gains vanish out-of-family.  
**Novelty odds:** checklist 10–20%; transferable \(\widehat{B}_{\mathrm{obs}}\) + held-out winner prediction 35–50%.

### 6.2 Claude ([bc-a1aa8326](bc-a1aa8326-a3af-59d4-b691-5c63f5f07bfa)) — folded

**Core claim:** most of the manual is already ETO/IEO + Voloshin + Hausman/White. Contribution only if an observable beats **held-out DR model selection**.

**Flagship (competes with GPT \(\widehat{B}_{\mathrm{obs}}\)):** debiased **decision Newton decrement** \(\widehat{B}_{\mathrm{ND}}\). Soften greedy around \(\theta_{\mathrm{NLL}}\); DR policy-gradient correction \(g=\widehat{\mathbb{E}}_\mu[w\nabla\log\pi\,(r-\hat q)]\); U-stat fold-split
\[
\widehat{B}_{\mathrm{ND}}=\tfrac12\, g_A^\top \hat H_V^{-1} g_B.
\]
One-Newton-step estimate of value gained by moving from likelihood projection toward value projection ≈ first-order \(\Delta\Delta_{\mathrm{proj}}\).

**Also ranked:** score-transfer \(S_\pi\) (Hausman-style under \(\pi\) vs \(\mu\)); DM over-optimism \(C=\widehat{V}_{\mathrm{DR}}(\pi_{\hat q})-\widehat{V}_{\mathrm{DM}}(\pi_{\hat q})\); \(\Delta_{\mathrm{opt}}\) = SGD vs converged-sklearn held-out NLL; capacity slope of \(S_\pi\); greedy disagreement. **Baseline every proxy must beat:** \(\widehat{V}_{\mathrm{DR}}(\pi_{\mathrm{OPC}})-\widehat{V}_{\mathrm{DR}}(\pi_{\mathrm{NLL}})\).

**Manual nodes Claude:** overlap → \(\Delta_{\mathrm{opt}}\) → disagreement → \(S_\pi\)/\(C\) → capacity double → \(\widehat{B}_{\mathrm{ND}}\) → held-out DR arbiter.

**Kill (pre-register):** (a) γ=0 CI covers 0 ≥90% seeds; (b) Spearman(\(\widehat{B}_{\mathrm{ND}},B)\ge0.7\); (c) tracks \(B\) not \(\gamma\) (SoftThresh≫SoftAND≫R\* at equal γ); (d) predicts sign(OPC−DM) AUC≥0.75 **and** +0.05 AUC over held-out DR gap; (e) survives 6.25k.

**Novelty odds:** flowchart alone ~70% “engineering checklist”; \(\widehat{B}_{\mathrm{ND}}\) beating DR selection ~25% main-track; if \(\widehat{B}_{\mathrm{ND}}\)≈DR gap → <10%, lean Paper-A audit writeup.

**Cheap first action Claude insists on:** run \(\Delta_{\mathrm{opt}}\) on every existing A/B cell (how much of Paper B’s OPC≫DM is still optimizer?).

### 6.3 Gemini ([bc-1b81bcdd](bc-1b81bcdd-2d9d-533a-8534-bbc068ce83a1)) — folded

**Core claim:** do **not** make \(\widehat{B}\) the flagship — Paper B already broke \(B\mapsto D_{\mathrm{DM}}\) (R\* \(D_{\mathrm{DM}}=+3.15\) vs SoftThresh \(+1.35\) at equal \(B\approx7.5\)). Flagship = **projected residual SNR** + **paired DR gain**, not noiseless \(B\).

**Trap:** naive \(\widehat{B}_{\mathrm{DM}}=V(\pi_{\hat q})-V(\pi_{\mathrm{NLL}})\) fails both papers (screams +8.7pp on Paper A SGD lag; collapses on Paper B when both misspecify).

**Flagship pair:**
1. **\(T_{\mathrm{res}}^{\mathrm{CF}}\)** — cross-fitted projected residual score at \(\theta_{\mathrm{DM}}\) (pre-training screen; zero DR train). Null → ETO-OK; large → run DR. Must rank R\* > SoftThresh at matched \(B\).
2. **\(\widehat{D}_{\mathrm{DM}}^{\mathrm{CF}}\)** — paired DR contrast \(\pi_{\mathrm{DR}}\) vs \(\pi_{\mathrm{DM}}\) under flexible \(\hat q_{\mathrm{flex}}\); variance only on disagreement set.

**Also:** \(\Delta_{\mathrm{cap}}\), \(\Delta_{\mathrm{ETO}}\) hygiene, \(\widehat{B}_{\mathrm{flex}}\) as asymptotic ceiling only.

**Kill:** >15% false DR on Paper A; SoftThresh ≥ R\* at matched \(B\); CI width >3pp @25k.

**Novelty:** flowchart alone 10–15%; \(T_{\mathrm{res}}^{\mathrm{CF}}\) explaining equal-\(B\) separation 35–45% if Fisher-SNR theory + F1–F4 + one estimated-\(\hat\pi_0\) cell.

### 6.4 Grok ([bc-ee6db54a](bc-ee6db54a-8c40-5d47-94e6-b3e9498b30d1)) — folded

**Core claim:** literature already fixes the *when*; hole is a dial. Draft \(\widehat{B}\) estimates the **wrong gap**. Flagship = \(g=\nabla_\theta\widehat{V}_{\mathrm{DR}}(\pi_\theta)|_{\hat\theta_{\mathrm{ETO}}}\), not \(B\).

**Kill now:** \(\widehat{B}=V(\pi_{\hat q})-V(\pi_{\mathrm{NLL}})\) and argmax of two ETO heads — already falsified by Paper B (reads ~0 when \(B\) is 5–7.5pt).

**Manual:** π₀ OK → Δ_ETO hygiene → \(g\) → capacity → only then OPC → ship by SNIPS. ESS never votes.

**Novelty:** checklist ~15%; \(g\) through F1–F3 ~35%; plug-in-\(B\) <10%.

### 6.5 LOCKED consensus

→ **`PROTOCOL_LOCKED_usage_regime.md`**: flagship \(g\) / \(T_{\mathrm{res}}^{\mathrm{CF}}\) (value-stationarity of ETO); demote \(\widehat{B}\); ship by held-out SNIPS.

---

## 7. Next actions

1. Fold Grok into §6; then pick flagship (Gemini’s anti-\(B\) argument is strong — lean \(T_{\mathrm{res}}^{\mathrm{CF}}\)).  
2. Lock `PROTOCOL_LOCKED_usage_regime.md` with one flagship (+ \(\Delta_{\mathrm{opt}}\)/\(\Delta_{\mathrm{ETO}}\) hygiene).  
3. Implement proxy metrics in analysis (reuse existing `all_summary_metrics` + \(\hat q\) dumps).  
4. Run F1–F4 smoke on existing A/B tags before new sweeps; **also** \(\Delta_{\mathrm{opt}}\) on Paper A/B cells.  
5. Phone note / manual PDF after lock.

**Do not:** reopen SoftAND-null; mega-N; hybrid zoo.
