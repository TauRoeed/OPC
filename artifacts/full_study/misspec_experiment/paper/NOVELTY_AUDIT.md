# Novelty audit — final (4-model + literature)

**Date:** 2026-12-08 (Asia/Jerusalem)  
**Question:** Is there conference-worthy novelty?

**Sources:** [GPT novelty](bc-660874d7-229f-521c-a4b6-ddd08bee9ccb) · [Claude novelty](bc-26b1b033-4a7c-587e-b0e0-959408ad7bae) · [Gemini novelty](bc-2a164430-d9f5-5b67-bb59-80ebacc9ea11) · [Grok novelty](bc-30549ede-b449-5696-b6ac-26f31d7425fa) · literature fence (ETO/IEO, arxiv 2510.18215, Jeunen, Dudík)

---

## Consensus verdict

**There is no new principle.** All four models agree: “misspec → DR/IEO beats NLL/ETO, with \(N\)/capacity mediating” is already in Elmachtoub et al., Hu–Kallus–Mao, and especially **Lan et al. NeurIPS 2025 (arxiv 2510.18215)**.

What you have is a **careful recommender measurement / evaluation instrument** of that known tradeoff. As currently framed, that is at best a **thin RecSys Eval / workshop** contribution — not AISTATS/ICML novelty.

| Venue | GPT | Claude | Gemini | Grok | Consensus |
|---|---:|---:|---:|---:|---|
| RecSys Eval | 5 | 4 | 3.5 | 3 | **~3.5–4 / 10** |
| AISTATS | 3 | 2 | 2 | 2 | **~2–3 / 10** |
| ICML | no | no | desk-reject | — | **no** |

No claim earned an unqualified **Novel** from any model.

---

## What looked novel and why it got cut down

### SoftAND “oracle gap, null learner” — best remaining hook, but wounded
All four put this in the top tier as the only non-textbook empirical hook. Then three independently found the same killers:

1. **Amplitude confound:** \(R^\star\) (Phase-1) uses **norm=v1** (not orthogonalized; sd-ratio ≈1.19 / ~59% var share at γ=0.5). SoftAND uses **norm=v2** (⊥ + unit SD; sd-ratio ≈0.50 / ~20% var share). “Same γ, R\* wins / SoftAND null” is **not** a clean geometry contrast — it reads as **loud vs quiet** mild-vs-severe under 2510.18215.
2. **γ=0 already has a huge full-info value−likelihood gap** under bias=high (~+5 pp oracle). SoftAND “null” partly **repeats** a γ=0 story one notch louder (Grok).
3. SoftAND DiD (+0.09) is **smaller than its own NC1** (+0.26) in Claude’s read; SoftAND @γ=2 already shows DiD-like growth ~+1 at 100k.

So SoftAND null is a **real measurement**, not a **demonstrated geometric theorem**. Confidence it is “structure not energy”: **Low (~25–35%)** until amplitude-matched.

### Residual dial + CRN DiD protocol — incremental methodology
Agreed useful as RecSys evaluation hygiene. Not a new estimand. Ceiling drops unless bias=high / unmatched \(\hat q\) / known-π₀ limits are fixed or disclosed as scope.

### \(R^\star\) DiD +1.53 — known instance
Clean number, locked protocol — still textbook IEO>ETO under (loud) misspec with known π₀.

### Phase diagram / re-entrant U / hybrid / capacity / ESS / noise geometry
- Phase diagram: **Known** (2510.18215).
- Re-entrant U: **does not replicate** in n=20 P1 (50k dip absent) → Overclaim / unidentified.
- Capacity→NLL: **Known** (richer class restores ETO).
- Hybrid: Dual Bandit / warm-start folklore; MLP counterexample kills estimator claim.
- Warp ranking: near **tautology** if GlobalLinearCorrection inverts linear warp.
- ESS veto kill: expected / reverse-causal if ρ is post-treatment.

---

## Definitely NOT novel (do not lead with)

- Misspecification favors DR / value opt over logged NLL  
- No universal winner under mild misspec; \(N\) crossings  
- Capacity restores NLL  
- Hybrid as the answer  
- “Persistent” / asymptotic OPC gap  
- ESS as a discovery  
- Beating CausE on DiD while trailing BLOB in level  

---

## What would make novelty real (intersection of all four)

1. **Match residual amplitude** across \(R^\star\) / SoftAND / SoftThresh / PL (same sd-ratio, var share, or oracle ΔΔ) — preferably rebuild \(R^\star\) on v2. If SoftAND-null vs R\*-positive **survives**, geometry-transfer becomes a real claim.
2. **`bias=none`** so γ=0 oracle gap is near zero; otherwise nulls are about feature bias.
3. **Matched stacks:** NLL-as-\(\hat q\), DM-only, MLP-\(\hat q\) with MLP policy; val ∝ \(N\).
4. **Same objective on both sides of “transfer”:** population NLL vs population DR (oracle \(q\)) next to ΔΔ_proj — or a **sufficient condition** for when L²-orthogonal residuals are decision-impactless (not just restating 2510.18215).
5. **Optional AISTATS path:** quantitatively **predict \(N^\star\) from 2510.18215 bias/variance terms before** running the ladder; confirm or refute.

---

## Honest one-liner for the authors

**Yes, the work is careful. No, it is not novel as a scientific claim about DR vs NLL.** The publishable residue is a RecSys evaluation note: *do not read oracle projection gaps as learner DiD — and here is a locked dial that shows why* — **after** fixing the R\*/SoftAND loudness confound. Without that fix, even the SoftAND-null story is on soft ground.
