# Locked — Small‑N / ESS / SoftAND·SoftThresh / Bias‑axis program

**Locked:** 2026-12-03 (Asia/Jerusalem)  
**Goal:** Decide **when and why OPC beats NLL at small \(N\)**, with **ESS reported everywhere**, using **SoftAND\*** / **SoftThresh** as the primary residual families, and quantify **warp (global) / group (cluster) / vector (personal)** representation noise. Deliver **thumb rules**.

Primary score = **exact‑greedy CTR %**.  
\(D = V_{\mathrm{OPC}}-V_{\mathrm{NLL}}\) (pp). Clear winner = 95% Student‑\(t\) CI for \(D\) excludes 0.  
Always report **clipped Kish ESS** (`weights_ess`) and \(\rho=\mathrm{ESS}/N_{\mathrm{train}}\) beside \(V,D\).

---

## Scientific questions (ordered)

1. **Q‑smallN.** At \(N\lesssim 25\mathrm{k}\), is OPC’s edge real (CI‑clear) under SoftAND/ST, or an R\* artifact?
2. **Q‑why.** Is the small‑\(N\) edge explained by (a) NLL underfitting the absorbable projection of truth into \(\mathcal{F}\), (b) OPC’s sharper selection, (c) ESS collapse / IW skew, or (d) representation mismatch alone (γ=0)?
3. **Q‑ESS.** Does \(\rho=\mathrm{ESS}/N\) **mediate** \(\mathrm{sign}(D)\), or is it a nuisance that collapses while \(D\) stays + under strong misspec?
4. **Q‑bias.** Holding SoftThresh γ fixed, which bias axis moves \(D\) most: warp / group / vector?
5. **Q‑rule.** Thumb rules: given \((N,\gamma,\rho,C,\text{family})\), prefer OPC / NLL / hybrid.

---

## Models (fit after each wave; pre‑registered)

### M1 — Crossover / dose in \(N\)
For each (family, γ, capacity):
\[
D(N)= a(\gamma)+b(\gamma)\,\log N+\varepsilon,\qquad
N^\star(\gamma)=\exp\big(-a/b\big)\ \text{when }b<0.
\]
Also report empirical band = first ladder step with mean \(D\le 0\) after \(D>0\).  
**Kill:** SoftAND/ST \(N^\star\) bands disagree with R\* by >2 ladder steps at same γ → family‑specific rules, not one curve.

### M2 — ESS mediation (does *not* track sign\(D\))
At each cell, regress seed‑level:
\[
D_i = \alpha + \beta_N\log N_i + \beta_\rho\,\rho_i + \beta_{N\rho}(\log N_i)\rho_i + \varepsilon_i.
\]
Secondary: Baron–Kenny style — path \(N\to\rho\to D\) vs direct \(N\to D\).  
**Predict (from Phase‑1 R\*):** \(\beta_\rho\) weak / wrong sign for explaining OPC wins; \(\rho\sim 0.3\%\) at γ=2 while \(D>0\).  
**Kill:** \(\rho\) alone flips predicted winner vs \(D\) CI rule on >20% of SoftAND/ST cells.

### M3 — Small‑\(N\) mechanism (two‑term split)
At \(N\in\{6.25\mathrm{k},12.5\mathrm{k},25\mathrm{k}\}\), SoftThresh γ∈{0,0.5,2}:
- \(V^{\mathrm{greedy}}\) (deployment) vs stochastic \(V\)
- `logit_scale`, IW Gini, \(\rho\)
- optional pin: strong linear likelihood oracle in \(\mathcal{F}\) (A3‑0 style) vs finite‑N NLL  

**Claim template:** OPC wins small‑\(N\) when NLL is far from the in‑class pin **and** greedy CI for \(D\) excludes 0; stochastic‑only wins without greedy CI = sharpness artifact (not a rule).

### M4 — Bias‑axis ANOVA (warp / group / vector)
Fixed SoftThresh γ=0.5, linear, \(N\in\{12.5\mathrm{k},100\mathrm{k}\}\), seeds 300–309.  
Configs (warp/group/vector):

| label | spec |
|---|---|
| none | `none` |
| all‑high (locked) | `high` |
| warp‑only | `high/none/none` |
| group‑only | `none/high/none` |
| vector‑only | `none/none/high` |

Model:
\[
D = \mu + \tau_{\mathrm{warp}}+\tau_{\mathrm{group}}+\tau_{\mathrm{vector}} + \text{interactions (2‑way if powered)}.
\]
**Report:** main‑effect Δpp for each axis at each \(N\); which axis recreates most of all‑high \(D\).

### M5 — Family transfer SoftAND ↔ SoftThresh
Compare \(N^\star(\gamma)\) and \(D(N)\) curves SoftAND vs SoftThresh (same seeds/HPO).  
DiD: \(\Delta D = D_{\mathrm{ST}}-D_{\mathrm{AND}}\) at fixed \((N,\gamma)\).  
**Thumb:** if |ΔD|<1 pp and same clear‑winner → quote SoftAND/ST jointly; else family‑conditional rules.

---

## Experimental waves (run order)

### Wave 0 — ESS everywhere (analysis only, immediate)
Rebuild ladder tables from existing `runs_long.csv` with columns  
`V_OPC, V_NLL, D [CI], clear, ESS_OPC, ESS_NLL, ρ_OPC, ρ_NLL`.  
Source tags: `scale_p1_*`, `scale_p2_*`, `scale_cap_*`, SoftThresh p2.  
Script: `analyze_ess_everywhere.py` → `NOTE_thumb_rules_draft.md` scaffold.

### Wave 1 — SoftAND\* identifying N‑ladder (PRIMARY new compute)
| Knob | Value |
|---|---|
| Dataset | ml, frozen BPR emb |
| Family | SoftAND\* locked `m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2` |
| γ | {0, 0.5, 2} |
| N | {6.25, 12.5, 25, 50, 100, 200, 400}k nested |
| Methods | nll, opc, hybrid_seq_f0.5 |
| Seeds | 300–309 |
| HPO | n_trials=60, linear, clip:10 |
| Tags | `scale_sm_softand_g{0,0.5,2}` |

**Priority:** finish γ=2 and γ=0.5 through 100k first (small‑N story), then fill large N.

### Wave 2 — SoftThresh densify / align (if p2 incomplete)
Reuse / complete `scale_p2_st15_g*` so SoftAND and SoftThresh share the same N grid + seeds for M5.

### Wave 3 — Bias‑axis probe
Tags: `scale_bias_st15_g0.5_{none,high,warp,group,vector}`  
N∈{12.5k,100k} only (fast), SoftThresh γ=0.5, linear, seeds 300–309.  
Fits M4.

### Wave 4 — Mechanism pins (optional, after M1–M3)
Small oracle/pin runs at N∈{6.25k,25k} SoftThresh γ∈{0,2} if M3 still ambiguous.

### Deferred / demoted for this program
- R\*‑only capacity surface expansion (Phase 3 R\*) — demoted; SoftAND/ST first.
- 800k/1.6M — keep SoftThresh 2b if already running; do **not** start new R\* 2b until SoftAND Wave 1 through 100k is green.
- Multi‑ds Phase 4 — after M1/M5 on ML.

---

## Thumb‑rule draft targets (fill after Wave 1+3)

| If… | Prefer |
|---|---|
| \(N\) small (≲25k) **and** greedy CI(\(D\))>0 | **OPC** (or hybrid) |
| Mild γ, large \(N\), capacity↑ moves \(N^\star\) earlier | **NLL** past \(N^\star\) |
| Strong γ (SoftAND/ST sd_ratio≈γ loud), linear class | **OPC** even at 100k–400k |
| \(\rho\) tiny but \(D\) CI>0 | still **OPC** — do not use ESS alone as veto |
| Only stochastic \(D\)>0, greedy CI includes 0 | **no claim** (sharpness) |
| Bias = vector‑only vs warp‑only (from M4) | TBD — fill numbers |

---

## Drivers / artifacts
- Protocol: this file  
- Runner: `run_scaling_smallN_softand.sh`, `run_scaling_bias_axes.sh`  
- Analyzer: `analyze_ess_everywhere.py`  
- Conclusions: `NOTE_thumb_rules_draft.md` → later PDF  

## Kill switches
- SoftAND γ=2 small‑N: greedy CI(\(D\)) includes 0 at all \(N\le 25\mathrm{k}\) → reopen sharpness / support diagnostics before thumb rules.
- Bias‑axis: all single‑axis \(D\) ≈ 0 while all‑high \(D\) large → interactions dominate; need 2‑way cells.
- ESS mediation M2: if \(\rho\) predicts winner better than \(D\) CI on SoftAND/ST → revise “ESS does not track sign” claim.
