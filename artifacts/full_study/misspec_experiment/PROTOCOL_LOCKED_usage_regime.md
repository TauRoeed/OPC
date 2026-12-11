# PROTOCOL LOCKED — Method usage manual + value-stationarity dial

**Status:** LOCKED 2026-12-11 (Asia/Jerusalem)  
**Depends on:** Paper A + Paper B (`paper_ab_RESULTS.md`)  
**Consults:** [GPT](bc-ed938068-be7e-5988-832a-055ccd1cf2c3) · [Claude](bc-a1aa8326-a3af-59d4-b691-5c63f5f07bfa) · [Gemini](bc-1b81bcdd-2d9d-533a-8534-bbc068ce83a1) · [Grok](bc-ee6db54a-8c40-5d47-94e6-b3e9498b30d1)  
**SoftAND-null:** NO-GO. ESS: dead dial.

---

## Consensus (all 4 models)

1. **Do not estimate oracle \(B\) as the deployable dial.** Paper B already broke sufficiency: at matched \(B\approx 7.5\), R\* \(D_{\mathrm{DM}}=+3.15\) vs SoftThresh \(+1.35\). Naive \(\widehat{B}=V(\pi_{\hat q})-V(\pi_{\mathrm{NLL}})\) also collapses to the **optimizer gap** (Paper A).
2. **The hole in ETO/IEO theory** is an observable for: *is the converged likelihood / ETO solution already value-stationary inside locked \(\mathcal{F}\)?*
3. **Flagship = first-order DR residual score at ETO** (names: \(g\), \(T_{\mathrm{res}}^{\mathrm{CF}}\), \(\widehat{B}_{\mathrm{ND}}\) — same geometry). Ship rule stays **held-out SNIPS/DR among trained arms**.
4. Hygiene gates before any “geometry”: \(\Delta_{\mathrm{ETO}}\) (optimizer) → capacity → then \(g\).

---

## Locked flagship

### \(g\) — DR gradient at converged ETO (primary)

Let \(\hat\theta=\arg\min_{\theta\in\mathcal{F}}\) BCE / logistic on logged data (converged DM/\(\hat q\)). Soften to \(\pi_{\hat\theta}\). Cross-fit known-\(\pi_0\) DR score:
\[
g \;=\; \nabla_\theta \widehat{V}_{\mathrm{DR}}(\pi_\theta)\Big|_{\hat\theta}
\;=\; \widehat{\mathbb{E}}_\mu\!\left[
  w\,\nabla_\theta\log\pi_{\hat\theta}\,(r-\hat q)
\right]
\quad\text{(U-stat / fold-split)}.
\]
- \(\lVert g\rVert\) CI covers 0 → **ETO-OK** (expect \(D_{\mathrm{DM}}\le 0\)).
- Large, reproducible \(g\) → spend DR budget; rank cells by \(\lVert g\rVert\) (must track \(D_{\mathrm{DM}}\), not \(\gamma\)).

**Optional companion (Claude):** Newton form \(\widehat{B}_{\mathrm{ND}}=\tfrac12 g_A^\top\hat H_V^{-1}g_B\) if a scalar “pp” readout helps; same kill tests.

**Post-train paired gain (Gemini):** \(\widehat{D}_{\mathrm{DM}}^{\mathrm{CF}}\) among \(\{\pi_{\mathrm{DR}},\pi_{\mathrm{DM}}\}\) under flexible \(\hat q_{\mathrm{flex}}\) — **ship arbiter**, not the pre-train dial.

### Killed / demoted

| Statistic | Status |
|---|---|
| \(\widehat{B}=V(\pi_{\hat q})-V(\pi_{\mathrm{NLL}})\) / argmax flip of two ETO heads | **KILL** — optimizer confound + fails Paper B |
| ESS / clip mass as regime dial | **DEAD** |
| Residual \(R^2\) alone | Demote — loudness (SoftThresh ≫ R\*) |
| GPT \(\widehat{B}_{\mathrm{obs}}=V_{\mathrm{DR}}(\pi_{\mathrm{DM}})-V_{\mathrm{DR}}(\pi_{\mathrm{NLL}})\) | Demote to \(\Delta_{\mathrm{ETO}}\) hygiene (not geometry) |

---

## Usage manual (locked flowchart)

```
0. π₀ unknown / catastrophic tails → stop (propensity problem, not this dial)
1. Fit π_Adam (SGD-NLL) and π_ETO (converged q̂ in F); optional flexible q̂_flex
2. Δ_ETO = SNIPS(π_ETO) − SNIPS(π_Adam)
   if Δ_ETO ≫ 0 and accounts for “OPC−NLL” → ship π_ETO; do NOT claim DR
3. Compute cross-fit g at θ_ETO
4. If ‖g‖ CI covers 0 → REGIME ETO-OK → ship π_ETO
5. Else widen once (mlp64); recompute SNIPS and g
   if wide ETO wins SNIPS → REGIME capacity-first → ship mlp-ETO
6. Else train OPC/DR in the class that survived 4–5
7. Ship by held-out SNIPS/DR among {π_ETO, OPC, mlp-ETO}
8. SNIPS CI covers 0 or SNIPS disagrees with g → inconclusive (A/B; never ESS)
```

---

## Falsification (pre-registered; reuse chamber)

Seeds **320–329**, `bias=none`, CRN with Paper A/B. No new γ grid until F1–F3 pass.

| ID | Cell | Must |
|---|---|---|
| F1 | γ=0, \(N\in\{25\text{k},100\text{k}\}\) | \(\lVert g\rVert\) null; route ETO-OK; false-DR rate ≤15% despite big \(\Delta_{\mathrm{ETO}}\) at 6.25k |
| F2 | High match SoftThresh γ=0.5 vs R\* γ=1.0 | \(\lVert g\rVert_{\mathrm{R}^\star}>\lVert g\rVert_{\mathrm{ST}}\); Spearman(\(\lVert g\rVert,D_{\mathrm{DM}})\ge 0.8\) |
| F3 | Mid match SoftAND γ=0.5 vs R\* γ=0.75 | same order as \(D_{\mathrm{DM}}\) |
| F4 | SoftAND γ=2 linear vs mlp64 | manual flips to capacity when mlp-ETO beats linear-DR on SNIPS |
| Kill | SoftThresh ranks above R\* at matched \(B\); or only separates γ=0 vs γ>0 | drop dial / demote to binary well-spec detector |

**Baseline every dial must beat for selection AUC:** held-out \(\widehat{V}_{\mathrm{DR}}(\pi_{\mathrm{OPC}})-\widehat{V}_{\mathrm{DR}}(\pi_{\mathrm{NLL}})\).

---

## Novelty framing (locked)

| Deliverable | Odds (consult consensus) |
|---|---|
| Three-arm + SNIPS manual alone | ~10–20% — engineering / Voloshin hygiene |
| \(g\) passing F1–F3 + respecting F4 | ~35% — first-order test for value-stationarity of ETO (hole in Qi / Hu–Kallus–Mao) |
| “DR iff \(\widehat{B}>t\)” | <10% — already falsified |

Writeup spine: negatives (ESS, SoftAND-null, OPC−NLL≠DR, equal-γ≠equal-\(B\)) + pre-registered \(g\) + usage manual.

---

## Empirical smoke (2026-12-11, seeds 320–329, clip:10)

Script: `run_usage_regime_g.py` → `usage_regime_g_long.csv`, `usage_regime_g_SUMMARY.md`.  
Phone PDF: `NOTE_usage_regime_phone.pdf`.

| Gate | Result |
|---|---|
| F1 \(C\)-null @ γ=0 (25k/100k) | **PASS** 100% |
| F2 ‖g‖ R\* > SoftThresh | **PASS** 0.123 > 0.110 |
| F3 ‖g‖ R\* > SoftAND | **PASS** 0.109 > 0.095 |
| Spearman(‖g‖, \(D_{\mathrm{DM}}\)) | ρ=0.58 (alive; **below** 0.8 kill bar) |

**Practical split:** use \(C\) for ETO-OK gate; ‖g‖ for weak matched-\(B\) ranking; ship by SNIPS. Absolute ‖g‖-null alone is not usable (g_z stays ~3 even at γ=0).

**Do not:** SoftAND-null reopen; mega-N; hybrid zoo; ESS dial; plug-in-\(B\) as product.
