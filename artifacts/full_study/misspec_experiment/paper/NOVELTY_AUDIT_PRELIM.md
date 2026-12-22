# Novelty audit — preliminary (before multi-model round)

**Date:** 2026-12-08 (Asia/Jerusalem)  
**Question:** Is there conference-worthy novelty, or only careful re-demonstration of known ETO/IEO facts?

## Literature fence (what is already known)

| Result | Status |
|---|---|
| DR consistent under misspec if π₀ known | Dudík et al. — **known** |
| Misspec → IEO/value opt beats ETO/likelihood-greedy; well-spec → ETO can dominate | Elmachtoub et al. 2023 (arxiv 2304.06833); Hu–Kallus–Mao; SPO | **known** |
| Local/mild misspec: **no universal winner**, bias–variance tradeoff | NeurIPS 2025 arxiv 2510.18215 | **known** (very close to “phase diagram” slogan) |
| DR not always best in recsys finite samples | Jeunen REVEAL 2020 | **known** |
| CausE / BLOB address exposure / organic+bandit | Bonner & Vasile; BLOB | **prior methods**, not your dial |

So: **“DR beats NLL under misspecification” is not novel.** Selling that slogan will get rejected on novelty at ICML/AISTATS.

## What might still be novel (candidate ranking)

### 1. SoftAND null — oracle projection gap ≠ learner DiD (strongest candidate)
- SoftAND @ γ=0.5: oracle ΔΔ_proj ≈ **4.35** pt, learner DiD **+0.09** CI through 0.
- Content: a large *orthogonal logit residual* does **not** transfer to greedy-policy DiD while a bilinear channel remains; γ→∞ recovers DiD.
- Why this could be new: theory papers often treat misspec ζ as if it maps to regret; recsys sims often use unstructured noise. A **locked residual family** that *fails* the transfer test is a negative/methodological result.
- Risk: reviewers say “obvious once linear channel remains” → then novelty is **showing the magnitude of the failure** under a pre-registered protocol, not the qualitative idea.

### 2. Protocol object: residual dial + CRN DiD hygiene (incremental–methodological)
- Pre-registered estimand DiD = D(γ*)−D(0), NC1 kill, seed roles, CRN HPO.
- Novelty is **empirical methodology for recommender OPL sims**, not a theorem.
- Survives only if framed as evaluation contribution (RecSys Eval / TMLR), not as discovering IEO>ETO.

### 3. R* confirmatory DiD +1.53 (instance, not concept)
- Clean positive under even residual at moderate γ.
- Conceptually an instance of known IEO>ETO under misspec.
- Value = **existence + effect size under matched capacity / CRN**, not new principle.
- SoftAND null next to R* positive is the interesting contrast (family-dependent transfer).

### 4. SoftAND N-scaling / re-entrant D(N) (empirical detail)
- U-shape; mild DiD≈0; DiD(2) grows with N.
- Theory already predicts sample-size / misspec tradeoffs (local misspec paper).
- Novelty only if crossings are carefully measured **and** DiD-netted (raw D is confounded by bias=high).

### 5. Capacity flip SoftAND→NLL (expected)
- Theory: more capacity shrinks misspec → ETO returns.
- SoftAND @100k mlp clear NLL is a useful **qualification**, not a discovery.

### 6. Hybrid NLL→DR (not novel as estimator)
- Warm-start / sequential fine-tune; Dual Bandit / joint objectives exist.
- MLP counterexample kills “default hybrid.”

### 7. Embedding-noise geometry / ESS veto kill
- Geometry ranking unstable; ESS kill is a useful negative for practitioners using ρ as gate — thin novelty.

## Honest answer (preliminary)

**Yes, there is thin but real novelty — but only if the paper is rewritten around the SoftAND null + family-dependent transfer + DiD protocol, not around “OPC beats NLL.”**

- **ICML:** likely **no** (no theorem; known principle).
- **AISTATS:** **maybe** if SoftAND null + dial is the lead, with ETO/IEO positioning and ablations.
- **RecSys Eval / TMLR:** **best fit** — a methodology + negative-transfer result for misspec sims.

## What is NOT novel (do not lead with)
- Misspec favors DR/value opt.
- Hybrid as the solution.
- Persistent asymptotic OPC gap.
- Thumb rules / N*.
- ESS mediation as a discovery.

## Waiting on
~~Four independent novelty audits~~ → **done.** Final: `NOVELTY_AUDIT.md`.

---

## GPT 5.6 ([GPT novelty](bc-660874d7-229f-521c-a4b6-ddd08bee9ccb)) — done

**Scores:** RecSys Eval **5/10** · AISTATS **3/10** · ICML **no**  
**Verdict:** Thin RecSys-Eval novelty only. No claim earns unqualified **Novel**. Central phase-diagram already implied by ETO/IEO + local-misspec theory.

### Top 3 (all Incremental)
1. SoftAND oracle≠learner null — Med conf. Concrete counterexample; survives as negative about this stack, not a theorem. Unmatched \(\hat q\) + bias=high + orthogonal residual limit attribution.
2. Residual dial + CRN DiD protocol — High conf. Evaluation methodology, not new estimand.
3. SoftAND \(N\)-scaling / re-entry — Low conf. Exploratory; bias=high; n=10 dip vs n=20 middle nulls.

### Definitely not novel
R\* DiD (known IEO>ETO instance); capacity→NLL; hybrid; noise ranking (overclaim); ESS veto; γ=100 stress.

### To make novelty real
Theory of when proj-gap transfers; bias=none×N×γ×capacity factorial + matched stacks; many residual directions; estimated π₀ + OPE selection; hybrid vs Dual Bandit / joint / IPS.

---

## Claude Opus 5.5 ([Claude novelty](bc-26b1b033-4a7c-587e-b0e0-959408ad7bae)) — done

**Scores:** RecSys Eval **4/10** (→~6 with fixes) · AISTATS **2/10** (→5–6 only with quantitative theory test) · ICML **no**  
**Verdict:** Thin RecSys-Eval port of already-known ETO/IEO phase diagram (esp. arxiv 2510.18215). Distinctive claim is family-dependent transfer — **but amplitude-confounded**.

### Critical code-level find (new)
- R\* Phase-1 uses **norm=v1**: `_project_orthogonal_to_linear` is a **legacy no-op**; residual SD ≈2.5× louder (not unit after ⊥).
- SoftAND/ST use **norm=v2** (orthogonalized, unit SD).
- So “same moderate γ” is **not** the same perturbation: Phase-0a oracle — R\* flips ~91% users / ~6.5 pt gap vs SoftAND 66% / 4.35 pt at γ=0.5.
- SoftAND @γ=2 DiD-like growth already R\*-like; SoftAND DiD (+0.09) < its own NC1 (+0.26).
- NC1 amp was lowered after failing G5 — hygiene caveat.
- bias=high also on **headline R\*** Phase-1, not only scaling.

### Top 3
1. Oracle gap ↛ learner DiD — Low–Med (mechanism-free; R\* contrast confounded).
2. Recsys logged-bandit port of (N,γ,capacity) design — Med as artifact, low reviewer value.
3. Partial-feedback capacity flip + γ=0 feature-bias anomaly — Low.

### Definitely not novel
Same list as GPT + “re-entrant” overclaim (n=10 50k dip; n=20 P1 has no clear-NLL cell).

### To make novelty real (Claude)
1. Rebuild R\* on v2 / match families on oracle gap or flip rate + energy-matched NC1.  
2. Decompose non-transfer (oracle-q̂, DM, oracle select, pop DR).  
3. **Quantitatively test 2510.18215** (predict \(N^\star\) before ladder).  
4. bias=none + estimated π₀ + real randomized log.  
5. Hybrid vs Dual Bandit / joint / pessimistic DR or drop.

---

## Gemini 4 neon ([Gemini novelty](bc-2a164430-d9f5-5b67-bb59-80ebacc9ea11)) — done

**Scores:** RecSys **3.5/10** · AISTATS **2/10** · ICML desk-reject on novelty.  
Hardest tone: no novel estimator/theorem/discovery; surprising empirics **collapse under confounds** (2.4× energy mismatch, unmatched \(\hat q\), bias=high, unreplicated 50k dip, endogenous ESS). Top hooks only Incremental after cleanup; warp ranking ≈ linear-algebra tautology.

---

## Grok 4.7 ([Grok novelty](bc-30549ede-b449-5696-b6ac-26f31d7425fa)) — done

**Scores:** RecSys Eval **3/10** · AISTATS **2/10**.  
SoftAND null **Overclaim as mechanism**: γ=0 under bias=high already has ~+5 pp full-info value−likelihood gap; SoftAND repeats that. \(R^\star\) not residualized (not in LATENT_KINDS). DiD subtracts finite-sample DR penalty, does not discover a regime. U-shape needs reason theory doesn’t already have (theory predicts ≤1 crossing).
