# NOTE — Off-policy cookbook full elaboration

**Updated:** 2026-12-15 ~12:15 Asia/Jerusalem  
**Companion short summary:** `NOTE_dm_dr_then_nll_full_summary.{md,pdf}`  
**Authoritative LOCK:** `PROTOCOL_LOCKED_offpolicy_cookbook.md` (2026-12-12 Asia/Jerusalem)  
**Math outline:** `paper/COOKBOOK_PAPER_OUTLINE.{tex,pdf}` on `cursor/conference-review-rewrite-a817`  
**Precursor usage manual:** `PROTOCOL_LOCKED_usage_regime.md`, `NOTE_usage_regime_phone.pdf` (2026-12-11)  
**Inventory:** `COOKBOOK_WHAT_WE_HAVE.md` · pedagogic panels: `COOKBOOK_PEDAGOGIC_NOTES.md`

**Purpose:** Elaborate *everything* behind the Monday path — decision problem, math of the three heads, SNIPS/ESS scoring, residual-chamber simulation and data, locked ship rules, evidence, and prior Paper A/B lessons. Wakefulness writeup style: absolute CTR / regret with CIs or $Q_{0.9}$, clear PASS only when locked bars clear, state non-claims. If anything conflicts with the LOCK protocol, **the LOCK wins**.

---

## 0. One-paragraph picture

After every release, a recommender team with **known** logging policy $\pi_0$ must spend the next dollar on either a **propensity correction** (DR / OPC) or a **better click model** (capacity under NLL). Classical OPE scores a policy in hand; it does not say which candidate to train next. The cookbook trains a plug-in value optimizer (**DM**) and its DR twin (**OPC**) in the same locked score class, **duels them on held-out hybrid-ESS SNIPS**, and routes capacity through the **likelihood** head (`nll_mlp64`) when DM wins — **without** putting OPC and NLL on the same SNIPS ladder. ABSTAIN is decided by a rate-adjusted proper score (BCE/Brier), not a live A/B. The residual dial chamber is an **evaluation stress world**, not a Monday input.

---

## 1. Why: the budget decision

| Wrong spend | Cost |
|---|---|
| DR where the model was already adequate | Variance for no gain |
| Widening a class that still cannot absorb the residual | Burned compute |
| Crediting “OPC−NLL” without auditing the optimizer | Mistaking SGD lag for a DR win (Paper A) |

**Audience assumptions:** IPS, DM, DR as value estimators. SNIPS, ESS, ETO vs IEO, and residual dials are defined below before reuse.

**Positioning:** Operational recipe + residual stress chamber — not a new estimator. Related: Dudík DR, Swaminathan–Joachims SNIPS, SPO / Hu–Kallus–Mao, Jeunen DM vs DR, Open Bandit Pipeline hygiene.

**Non-claims (high level):** not a new DR consistency theorem; not unknown-$\pi_0$ robustness; not “DR fixes confounding”; not “DM win ⇒ drop OPE forever”; not “widen cures all misspec.”

---

## 2. Math — value, policies, three training heads

### 2.1 Value and the two policies of a score

$$
V(\pi)=\mathbb{E}_{x}\sum_{a}\pi(a\mid x)\,q^\star(x,a),\qquad
q^\star(x,a)=\mathbb{E}[r\mid x,a].
$$

A score $s(x,a)$ induces two policies that must never be confused:

$$
\pi^{g}_{s}(a\mid x)=\mathbf{1}\{a=g_s(x)\},\quad
g_s(x)=\arg\max_{a'}s(x,a')
\quad\text{(ties: smallest index)},
$$

$$
\pi^{T}_{s}(a\mid x)=\mathrm{softmax}\bigl(s(x,\cdot)/T_\pi\bigr).
$$

**Production ships $\pi^{g}_{s}$.** Softmax $\pi^{T}_{s}$ is the differentiable training surrogate. For peaked scores, $V(\pi^{T}_{s})\le V(\pi^{g}_{s})$.

### 2.2 Locked score class

All compared heads live in $\mathcal{F}_k$ at capacity rung $k$ (linear at $k{=}0$; MLP width 64 or 256 at $k\ge 1$).  
**“Matched capacity”** means matched **policy head**, not matched nuisance $\hat q$.

### 2.3 Shared external reward model

A shared $\hat q$ (sklearn logistic on $[x,a,x\odot a]$, fitted on a **separate** slice) is fixed for **DM and OPC**. **NLL never uses $\hat q$.**

### 2.4 NLL — logged likelihood (the only ETO / capacity head)

$$
\mathcal{L}_{\mathrm{NLL}}(\theta)
=
-\frac{1}{n}\sum_{i=1}^{n}
\Bigl[
  r_i\log\sigma(s_\theta(x_i,a_i))
  +(1-r_i)\log\bigl(1-\sigma(s_\theta(x_i,a_i))\bigr)
\Bigr].
$$

Fits clicks **inside** $\mathcal{F}_k$; ships $\pi^{g}_{s_{\hat\theta}}$.

### 2.5 DM and OPC — both optimize value under $\hat q$

$$
J_{\mathrm{DM}}(\theta)
=
\frac{1}{n}\sum_{i}\sum_{a}\pi^{T}_\theta(a\mid x_i)\,\hat q(x_i,a),
$$

$$
J_{\mathrm{OPC}}(\theta)
=
J_{\mathrm{DM}}(\theta)
+
\frac{1}{n}\sum_{i}
\min\!\Bigl(\tfrac{\pi^{T}_\theta(a_i\mid x_i)}{p_{0,i}},\,M\Bigr)
\bigl(r_i-\hat q(x_i,a_i)\bigr).
$$

- **DM** maximizes plug-in value over $\theta\in\mathcal{F}_k$ (no propensity term).  
- **OPC** = DM + clipped importance correction.  
- **Stage-1 therefore asks whether the correction pays**, not “ETO vs DR.”  
- Because DM’s policy cannot beat greedy $\hat q$, widening $\mathcal{F}_k$ under the DM loss is **definitionally capped by $\hat q$** — “DM flat under mlp” is a design consequence, not a surprise.

### 2.6 Two population targets (why heads can disagree)

$$
\theta_{\mathrm{NLL}}
=
\arg\min_{\theta\in\mathcal{F}_k}
\mathbb{E}_{x,a\sim\pi_0}\ell(r,s_\theta),
\qquad
\theta_{V}
=
\arg\max_{\theta\in\mathcal{F}_k}
V(\pi^{g}_{s_\theta}).
$$

They agree in ranking when $q^\star\in\mathcal{F}_k$; under residual misspec they need not.

---

## 3. Math — how trained policies are scored offline

### 3.1 Logged tuples and splits

Each row is $(x_i,a_i,r_i,p_{0,i})$ with $p_{0,i}=\pi_0(a_i\mid x_i)$ **known**.

| Split | Role |
|---|---|
| train | Fit heads ($n$) |
| tune | Supervised HPO (**never** SNIPS) |
| select | Rank / duel ($n_{\mathrm{sel}}$) |
| confirm | Never retunes thresholds |
| oracle (lab) | Chamber post-action regret |

### 3.2 IPS and SNIPS

Importance weights $w_i=\pi(a_i\mid x_i)/p_{0,i}$.

$$
\widehat V_{\mathrm{IPS}}=n_{\mathrm{sel}}^{-1}\sum_i w_i r_i
\quad\text{(unbiased under correct $p_0$; high variance)}.
$$

Self-normalized IPS (**SNIPS**):

$$
\widehat{V}_{\mathrm{SNIPS}}(\pi)
=
\frac{\sum_i w_i r_i}{\sum_i w_i}.
$$

SNIPS is a **ratio** estimator ($O(1/n)$ bias even unclipped). Clipping $w_i\leftarrow\min\{w_i,M\}$ adds clip bias; default soft clip $M{=}10$.  
**SNIPS is the held-out ship arbiter for already-trained policies — not an inner training objective.**

**Soft vs greedy SNIPS:**

| Variant | Weights | Clip |
|---|---|---|
| Soft | from $\pi^{T}_{s}$ | usually clipped ($M{=}10$) |
| Greedy | $w^{g}_i=\mathbf{1}\{a_i=g_s(x_i)\}/p_{0,i}$ | **unclipped** |

Deploy is greedy. Soft SNIPS can severely **underestimate** confident NLL heads.

### 3.3 ESS as trust, not a vote

Kish effective sample size:

$$
n_{\mathrm{eff}}(w)
=
\frac{\bigl(\sum_i w_i\bigr)^2}{\sum_i w_i^2},
\qquad
\rho^{g}_m
=
n_{\mathrm{eff}}(w^{g}_m)\,/\,n_{\mathrm{sel}}.
$$

ESS selects an **estimator** per arm (greedy vs soft SNIPS) and **never** acts as a regime predictor. Report how often duel arms land on opposite sides of $\rho_{\min}$.

### 3.4 Hybrid ship score $S_m$

$$
S_m
=
\mathbf{1}\{\rho^{g}_m\ge\rho_{\min}\}\,\widehat V^{\mathrm{g}}_m
+
\mathbf{1}\{\rho^{g}_m<\rho_{\min}\}\,\widehat V^{\mathrm{soft}}_m,
$$

with code default $\rho_{\min}{=}0.02$ (relative ESS).  
$S_m$ is a **decision score**: across arms it can mix greedy and soft estimands. In paired bootstrap, **recompute the gate inside each resample**.

**Why NLL is out of Stage-1:** Soft SNIPS is biased low for soft NLL heads; greedy SNIPS often collapses ESS (match rate $\approx\rho^{g}$). Exclusion is a **scoring fairness** issue, not a claim that NLL loses true CTR. $S_m$ *can* score NLL; Stage-1 *refuses* to. NLL returns only after a DM win (hygiene/capacity) or on the ABSTAIN proper-score menu.

---

## 4. Simulation chamber (evidence world, not Monday input)

### 4.1 Residual dial DGP

Clean BPR factors define a bilinear index $\tilde z_1$. The learner may see **biased** features. Truth:

$$
\ell^\star_\gamma
=
\alpha\,\tilde z_1
+
\gamma\,\phi_f
+
b'(\gamma),
\qquad
q^\star=\sigma(\ell^\star_\gamma),
$$

with $\phi_f\perp\mathrm{span}_{\mathrm{aff\text{-}bilin}}$, unit SD, and $b'(\gamma)$ holding mean CTR $\approx 5\%$.

Logger $\pi_0$ is sharpened and **frozen at $\gamma{=}0$**; propensity exact; clicks $r\sim\mathrm{Bernoulli}(q^\star)$; CRN across $\gamma$.

**In words:** freeze how the logger behaves in a bilinear world, then add nonlinear structure to the *true* click mechanism without changing the logger’s scores or temperature.

### 4.2 SoftAND residual (capacity cell)

$$
\phi_{\mathrm{SoftAND}}
=
\mathrm{normalize}\!\bigl(\sigma(\beta\phi_1)\,\sigma(\beta\phi_2)\bigr).
$$

At $\gamma{=}2$, roughly **80%** of logit variance sits outside a linear score. Loudness $B_f$ differs by family ($R^\star$ is louder at equal nominal $\gamma$). SoftAND is **one cell**, not a law that every residual yields to width.

Other families used in the broader program: **R\*** (second bilinear index + even warp), **SoftThresh**, noise / NC1 placebos. Nominal $\gamma$ is not comparable across families without $\Delta_{\mathrm{proj}}$ / realized scale.

### 4.3 Population decision gap $B$ (lab ruler, not the product)

$$
B=V\bigl(\pi^\star_{\mathrm{value}}\bigr)-V\bigl(\pi^\star_{\mathrm{likelihood}}\bigr)
$$

inside locked $\mathcal{F}$ with infinite data. $B{=}0$ means ETO is already optimal in $\mathcal{F}$. **Do not ship on $\widehat B$:** even true $B$ misranks families (Paper B: at $B\approx 7.5$, $D_{\mathrm{DM}}$ is $+3.15$ for R\* vs $+1.35$ for SoftThresh). Plug-in $\widehat B=V(\pi_{\hat q})-V(\pi_{\mathrm{NLL}})$ collapses to the **optimizer gap** $\Delta_{\mathrm{ETO}}$.

### 4.4 Decomposition of the headline gap

$$
\underbrace{V_{\mathrm{OPC}}-V_{\mathrm{NLL}}}_{D}
=
\underbrace{V_{\mathrm{OPC}}-V_{\mathrm{DM}}}_{D_{\mathrm{DM}}}
+
\underbrace{V_{\mathrm{DM}}-V_{\mathrm{NLL}}}_{\Delta_{\mathrm{ETO}}}.
$$

- $D$ = headline “DR vs NLL.”  
- $D_{\mathrm{DM}}$ = what DR adds over a good ETO/DM model.  
- $\Delta_{\mathrm{ETO}}$ = optimizer gap between two ETO fits (SGD-NLL vs converged DM).

---

## 5. Data

### 5.1 Primary ML residual chamber

| Item | Setting |
|---|---|
| Catalog | MovieLens BPR embeddings ($d{=}32$ frozen in many ladders) |
| Bias cell | often `high` / combined-high; cookbook W0 uses `bias=none` |
| Target CTR | $\approx 0.05$ after intercept resolve |
| Train sizes | cell-dependent (e.g. SoftAND capacity @ $n{=}100\mathrm{k}$) |
| Propensity | exact logger softmax |
| Metric for LOCK | post-action regret $R=V(\pi^\star_{\mathrm{post}})-V(\pi_{\mathrm{ship}})$; mean and $Q_{0.9}$ |

### 5.2 Gemini MVP 8-span (cookbook chambers)

| Cell | Role |
|---|---|
| W0_smallN / W0_midN | Well-spec; over-widen / ABSTAIN→DM |
| SA_null / SA_capflip | SoftAND; capacity flip at γ=2 bias=high |
| Rstar_persist / Rstar_high | Capacity-resistant / noise |
| Noise_high / ST_lowESS | Residual noise / low ESS |

### 5.3 Transfer data

- **Anime@mlsize:** `BPR/embeddings_mlsize` (catalog matched to ML), cells `anime_W0` + `anime_SA_capflip`.  
- **Not LOCKED:** full $73\mathrm{k}\times 10\mathrm{k}$ anime.

### 5.4 Long artifacts (often host-local / gitignored)

`cookbook_v1_bce_mvp_long.csv`, `cookbook_v1_harden_long.csv`, `cookbook_v1_brier_probe_long.csv`, `cookbook_anime_eval_long.csv`, `usage_regime_g_long.csv`.

---

## 6. Locked rules — the cookbook procedure

### 6.1 Preconditions

Known $\pi_0$. If propensities are estimated or every candidate has catastrophic weight tails → **stop** (propensity problem, not this dial).

### 6.2 Menus (LOCKED)

$$
\begin{aligned}
\mathcal{M}_1 &= \{\mathrm{DM},\,\mathrm{OPC}\}
&& \text{Stage-1 duel (hybrid SNIPS)},\\
\mathcal{M}_{\mathrm{cap}} &= \{\mathrm{NLL}_{\mathrm{mlp}}\}
&& \text{DM-win capacity (no OPC re-duel)},\\
\mathcal{M}_{\mathrm{ab}} &= \{\mathrm{DM},\,\mathrm{NLL}_{\mathrm{mlp}}\}
&& \text{ABSTAIN offline A/B (proper score)}.
\end{aligned}
$$

### 6.3 Locked constants

| Symbol | Value | Role |
|---|---|---|
| $\tau=\rho_{\min}$ ESS/$N$ | **0.02** | hybrid ESS gate |
| Soft SNIPS clip $M$ | **10** | when $\rho^g<\tau$ |
| $z$ | **1.0** | Stage-1 ABSTAIN ($\|\Delta\|\le z\cdot\mathrm{se}$) |
| $\kappa$ | **0.5** | hygiene $\Delta_{\mathrm{PL}}$ fraction |
| BCE multiplier | **0.95** | freeze even / validate odd |

### 6.4 Stage-1 duel and ABSTAIN

On select, compute $S_m$ for $m\in\mathcal{M}_1$ and $\Delta=S_{\mathrm{DM}}-S_{\mathrm{OPC}}$ with paired bootstrap (gate inside each resample):

$$
\textsf{ABSTAIN}
\iff
|\widehat\Delta|\le z\cdot\widehat{\mathrm{se}}(\Delta)
\;\vee\;
\mathrm{sign}(\Delta^{\mathrm{cf}})\ne\mathrm{sign}(\widehat\Delta).
$$

Otherwise pick $\arg\max_{m\in\mathcal{M}_1}S_m$.  
**Note:** $z{=}1$ is a ~68% noise bar — **not** “CI covers zero.”

### 6.5 If OPC wins → DR regime

Allow **exactly one** matched-head OPC widen (e.g. `opc_mlp64`) and re-duel on hybrid SNIPS + CONFIRM. If OPC still wins, **ship OPC**.

### 6.6 If DM wins → hygiene vs capacity

Hygiene (ship linear DM) only if NLL is greedily ESS-scoreable ($\rho^g_{\mathrm{NLL}}\ge\tau$) and

$$
\widehat\Delta_{\mathrm{PL}}=S_{\mathrm{DM}}-S_{\mathrm{NLL}},
\qquad
\textsf{HYGIENE}
\iff
\widehat\Delta>0
\;\wedge\;
\widehat\Delta_{\mathrm{PL}}\ge\kappa\,\widehat\Delta.
$$

Else **CAPACITY**: ship `nll_mlp64` immediately — **do not** put OPC back on a SNIPS ladder with NLL.

### 6.7 ABSTAIN → rate-adjusted proper score

Fit one `nll_mlp64`. Offline A/B on $\mathcal{M}_{\mathrm{ab}}$:

1. **Well-spec** (`family=none`, `bias=none`): keep DM (NLL widen overfits; W0 cells).  
   **Lab / chamber label only** — not a Monday log field. Raw $0.95\cdot H(p)$ alone false-ships W0_midN.  
2. Else ship `nll_mlp` iff  
   $\mathrm{BCE}_{\mathrm{SELECT}}(\texttt{nll\_mlp}) < 0.95\cdot H(p)$,  
   where $p$ is the SELECT click rate and  
   $H(p)=-[p\log p+(1-p)\log(1-p)]$ is the Bernoulli null.

**Brier analog** (binary clicks): Brier vs $0.95\cdot p(1-p)$ — agreed with BCE on **28/29** ABSTAIN rows in the probe.  
Plug-in $\hat q$ value is **not** a valid A/B under misspec (DM owns that $\hat q$).

### 6.8 Flowchart (Monday)

```text
0. π₀ unknown / catastrophic tails → STOP
1. Train DM and OPC in locked F_k; fit shared q̂ on its slice
2. Stage-1 hybrid-ESS SNIPS duel {DM, OPC}
   ├── OPC confirmed → optional one opc_mlp64; ship opc
   ├── DM confirmed  → hygiene dm if ESS_NLL≥τ and Δ_PL≥κΔ
   │                   else CAPACITY ⇒ nll_mlp64  (NO OPC SNIPS re-duel)
   └── ABSTAIN       → fit nll_mlp64
                       ├── well-spec (lab) → keep DM
                       └── else BCE < 0.95·H(p) → nll_mlp64
```

### 6.9 Forbidden

- Plug-in $\hat q$ A/B under misspec.  
- Blind ABSTAIN → NLL.  
- SNIPS capacity menu including **OPC + NLL**.  
- Treating ESS as a regime dial / “tiny ESS drops OPC.”  
- Equating greedy CTR table with the ship rule.  
- Equating DM with “NLL run to convergence.”  
- Capacity = widen DM under fixed $\hat q$.

### 6.10 Worked toy path (intuition)

Contexts $u,v$ each with probability $1/2$.  
$q^\star(u,\cdot)=(0.10,0.04)$, $q^\star(v,\cdot)=(0.02,0.06)$;  
logger $\pi_0(\cdot\mid u)=(0.1,0.9)$, $\pi_0(\cdot\mid v)=(0.9,0.1)$.  
Class = item-only scores (cannot represent context).  
Likelihood sees $\mathbb{E}[r\mid a]=(0.028,0.042)$ ⇒ NLL ships item 2 with $V{=}0.05$.  
Value maximization (DM with correct $\hat q$, or OPC) ships item 1 with $V{=}0.06$.  
Widening to context×item reaches $V{=}0.08$ by NLL.  
At $n_{\mathrm{sel}}{=}1000$ the paired SNIPS gap is inside noise (abstain): well-spec would keep DM; a residual cell that clears BCE ships widened NLL. The gap becomes decisive near $n_{\mathrm{sel}}{\approx}40\mathrm{k}$.

**Takeaway:** Misspec decides whether NLL and value-heads disagree; the logger decides support; ESS picks the Stage-1 estimator; select size decides abstain; proper score decides the ABSTAIN widen.

---

## 7. Evidence (LOCKED)

Estimand: $R=V(\pi^\star_{\mathrm{post}})-V(\pi_{\mathrm{ship}})$; report mean and $Q_{0.9}(R)$ vs always-OPC.

### 7.1 Primary grids

| Grid | $n$ | mean / $Q_{0.9}$ regret | always-OPC $Q_{0.9}$ | ABSTAIN agree |
|---|---:|---|---|---|
| ML MVP (BCE doctrine) | 120 | **+0.36 / +1.42** | +3.51 **PASS** | 61/62 |
| Brier probe (4 cells) | 40 | +0.45 / +1.55 | +3.01 **PASS** | BCE=Brier **28/29** |
| Anime@mlsize transfer | 20 | +0.43 / +2.25 | +3.59 **PASS** | **13/13** |

BCE mult **0.95**: freeze even / validate odd → **29/29**.  
F-panel $Q_{0.9}$ can still trail always-OPC (keep-DM conservatism); **N-panel** is where the cookbook wins.

### 7.2 Design ablation (same ML 80-row rescore family)

| Variant | mean | $Q_{0.9}$ | Note |
|---|---:|---:|---|
| v0 original SNIPS ladder | +1.66 | +3.18 | **LOCK FAIL** (history) |
| capacity⇒NLL, ABSTAIN=DM | +0.98 | +3.12 | q90 still weak |
| ABSTAIN widen + oracle A/B | +0.32 | +0.99 | lab ceiling |
| **BCE ABSTAIN (locked)** | **+0.36** (n=120) | **+1.42** | production offline proxy |

### 7.3 SoftAND γ=2 capacity physics

Simulator greedy CTR % ($n{=}100\mathrm{k}$, bias=high, SA_capflip):

| Head | linear | mlp64 | $\Delta$ |
|---|---:|---:|---:|
| **NLL** | 18.58 | 21.85 | **+3.27** |
| OPC | 18.56 | 19.83 | +1.27 |
| DM | 16.55 | 16.58 | +0.03 |

Under LOCK: ships `nll_mlp` on **28/30** SA_capflip seeds.

### 7.4 false-DM honesty

N-panel almost never ships DM (CAPACITY/BCE → `nll_mlp`).  
F-panel DM-ships on well-spec ABSTAIN are **intentional conservatism**.  
Do **not** apply a residual “false-DM ≤15%” bar to well-spec keep-DM rows.

---

## 8. Precursor — Papers A/B and the usage-regime dial (2026-12-11)

The cookbook LOCK (12-12) **supersedes** the ship path of the usage-regime manual, but A/B lessons remain load-bearing pedagogy.

### 8.1 Paper A — clean world ($\gamma{=}0$, `bias=none`, seeds 320–329)

| $N$ | $D$ (OPC−NLL) | $D_{\mathrm{DM}}$ | $\Delta_{\mathrm{ETO}}$ |
|---:|---:|---:|---:|
| 6.25k | +9.57 | +0.83 | **+8.73** |
| 25k | +6.26 | −0.27 | +6.53 |
| 100k | +1.54 | −0.66 | +2.20 |

At 6.25k, “OPC beats NLL by 9.6 pp” was mostly **under-trained SGD vs converged DM**. From 25k on, DM **beats** OPC.

### 8.2 Paper B — misspecified, matched loudness $B$ ($N{=}100\mathrm{k}$)

| family | $B$ | $D$ | $D_{\mathrm{DM}}$ | $\Delta_{\mathrm{ETO}}$ |
|---|---:|---:|---:|---:|
| SoftThresh γ=0.5 | 7.54 | +0.83 | **+1.35** | −0.52 |
| R\* γ=1.0 | 7.40 | +2.52 | **+3.15** | −0.62 |
| SoftAND γ=0.5 | 5.47 | +1.18 | +0.97 | +0.21 |
| R\* γ=0.75 | 5.18 | +2.14 | +2.03 | +0.12 |

Optimizer gap near zero; DR really beats DM by 1–3 pp; **shape** of misfit matters at matched $B$.

### 8.3 Usage-regime flagship $g$ (alive, weak)

At converged ETO $\hat\theta$, cross-fit DR gradient:

$$
g=\nabla_\theta\widehat{V}_{\mathrm{DR}}(\pi_\theta)\Big|_{\hat\theta}
=
\widehat{\mathbb{E}}_\mu\!\left[
  w\,\nabla_\theta\log\pi_{\hat\theta}\,(r-\hat q)
\right].
$$

Smoke (seeds 320–329): F1 $C$-null PASS; F2/F3 $\|g\|$ order PASS; Spearman($\|g\|$, $D_{\mathrm{DM}}$)=**0.58** (below 0.8 kill bar).  
**Practical:** use $C$ for ETO-OK gate; $\|g\|$ for weak ranking; **ship by SNIPS** (cookbook). ESS dial **DEAD**. SoftAND-null **NO-GO**.

---

## 9. Capacity head details

| Claim | Detail |
|---|---|
| Production widen | `nll_mlp64` = logged NLL with matched `linear+mlp` hidden **64** |
| Identifying linear | Stays the small-$\mathcal{F}$ identifying arm in misspec DiD work |
| Width 256 | Sensitivity; γ=0 hybrid cost worsens (−1.19 vs −0.63 @64) |
| Forbidden old transform | `--policy-transform mlp` with LN+dropout / non-identity start |
| Optional | mlp256 SoftAND-only third rung |

Fair-π companion: `capacity_fair_pi/REPORT.md` on `cursor/fair-linear-mlp64-efa2`.

---

## 10. Lab vs Monday honesty

| Issue | Status |
|---|---|
| Well-spec gate not Monday-observable | Documented; log-only surrogate **open** |
| F-panel $Q_{0.9}$ can lose to always-OPC | Intentional keep-DM conservatism |
| Hygiene SNIPS $\Delta_{\mathrm{PL}}$ biased against NLL | CAPACITY is primary |
| $z{=}1$ ≠ CI covers zero | Explicit in LOCK |
| Brier ≠ continuous MSE | Binary-click scope only |
| Anime mlsize ≠ full anime | Non-claim |

---

## 11. Runners & file map

| Role | Path |
|---|---|
| LOCK protocol | `PROTOCOL_LOCKED_offpolicy_cookbook.md` |
| Inclusive inventory | `COOKBOOK_WHAT_WE_HAVE.md` |
| Pedagogic panels | `COOKBOOK_PEDAGOGIC_NOTES.md` |
| Formal outline | `paper/COOKBOOK_PAPER_OUTLINE.{tex,pdf}` |
| Short summary (this PR) | `NOTE_dm_dr_then_nll_full_summary.{md,tex,pdf}` |
| This elaboration | `NOTE_snips_cookbook_full_elaboration.md` (+ phone PDF) |
| ML doctrine eval | `run_cookbook_v1_harden.py` |
| Production trial (schema≥3) | `run_offpolicy_cookbook_trial.py` |
| Anime HPO / eval | `run_cookbook_anime_lock.sh`, `run_cookbook_anime_eval.py` |
| BCE mult calib | `calibrate_cookbook_bce_mult.py` |
| Usage-regime precursor | `PROTOCOL_LOCKED_usage_regime.md`, `run_usage_regime_g.py` |
| Branch for LOCK docs | `cursor/conference-review-rewrite-a817` |

---

## 12. Notation quick reference

| Symbol | Meaning |
|---|---|
| $V(\pi)$ | policy value |
| $\pi^{g}_{s},\pi^{T}_{s}$ | greedy ship / softmax surrogate |
| $\mathcal{F}_k$ | score class at capacity rung $k$ |
| $\gamma,\phi_f,B_f$ | residual dial, family, loudness (Evidence) |
| $S_m,\rho_{\min}$ | hybrid ship score, ESS floor |
| $\mathcal{M}_1,\mathcal{M}_{\mathrm{cap}},\mathcal{M}_{\mathrm{ab}}$ | Stage-1 / capacity / ABSTAIN menus |
| $\Delta_{\mathrm{PL}},\kappa$ | hygiene gap and fraction |
| $H(p),0.95$ | Bernoulli null and BCE mult |
| $R,Q_{0.9}(R)$ | post-action regret and upper-tail estimand |
| $D,D_{\mathrm{DM}},\Delta_{\mathrm{ETO}}$ | OPC−NLL / OPC−DM / DM−NLL gaps |

---

## 13. Bottom line

1. **Math:** three heads (NLL / DM / OPC); SNIPS + ESS → hybrid score $S_m$; Stage-1 only $\{DM,OPC\}$.  
2. **Simulation:** residual dial chamber with frozen logger; SoftAND γ=2 shows capacity must go through **NLL**, not DM.  
3. **Data:** ML MVP 8-span + anime@mlsize transfer; regret vs post-action oracle.  
4. **Rules:** OPC win → ship DR; DM win → CAPACITY `nll_mlp64` (no SNIPS re-duel); ABSTAIN → BCE vs $0.95\cdot H(p)$ (lab well-spec keeps DM).  
5. **Evidence:** MVP n=120 **+0.36 / +1.42** vs OPC q90 **+3.51** PASS; SoftAND NLL +3.27 CTR under mlp64.

*End of elaboration. LOCK protocol wins on conflict.*
