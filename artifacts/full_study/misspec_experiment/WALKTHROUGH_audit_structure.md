# What we are doing now — audit + structure walkthrough

Self-contained tour of the **post SoftAND-geometry** program: Paper A (optimizer / DM audit) and Paper B (residual structure at matched population decision gap $B$). Each section presents the **math**, restates it **in plain words**, and then points to the **real calculation** in the repo.

> **How to read the formulas in Cursor**
>
> 1. Built-in preview: open this file, open the command palette, and choose **“Markdown: Open Preview”** (`markdown.math.enabled` is already set).
> 2. Richer KaTeX preview: choose **“Markdown Preview Enhanced: Open Preview to the Side”** (extension `shd101wyy.markdown-preview-enhanced` is installed).
> 3. Formulas use `$...$` and `$$...$$`, which both previews render.

**Companion memos:** phone note `NOTE_audit_structure_phone.{tex,pdf}` (pedagogic, portrait), `PROTOCOL_LOCKED_audit_structure.md`, `paper_ab_RESULTS.md`, `novelty_oracle_ladder.md`, `paper/PAPER_DRAFT.md` (§5.5 go/no-go), older geometry tour `WALKTHROUGH.md` (historical SoftAND/hybrid spine — **not** the current claim).

---

## 0. Stage (read this first)

| Item | Status (2026-12-11 Asia/Jerusalem) |
|---|---|
| SoftAND-null / residual-geometry as main novelty | **NO-GO** (Round-2 reviews 3/10; kill suite) |
| Population oracle ladder $B(\gamma)$ (3 seeds) | **Done** — `novelty_oracle_ladder.csv` |
| Mid matched DiD (R\* γ=0.75 ↔ SoftAND γ=0.5) | **Done** |
| Paper A audit @ γ=0 (`nll`/`opc`/`dm`) | **Done** — `paper_a_audit_results.md` |
| Paper B structure @ matched $B$ (+ DM) | **Done** — `paper_ab_RESULTS.md` |
| GPUs / docker study jobs | **Idle** |
| **Current work** | **Write-up** — rewrite Abstract/Intro/Conclusion around A+B spine; not more SoftAND γ zoo |

**One sentence:** we are no longer selling SoftAND-as-null geometry; we are writing an **audit + matched-$B$ structure** note from a finished kill suite.

---

## 1. One-paragraph picture (current claim)

We still use the residual dial world from the older walkthrough: truth logit = bilinear taste + $\gamma\cdot\alpha\cdot\phi$, frozen logger, learners see (optionally biased) features and logged clicks. The **scientific question changed**.

Old (killed) question: “Does SoftAND geometry create a large projection gap $B$ but null learner DiD?”  
New questions:

1. **Paper A (audit).** At clean $\gamma=0$, is the finite-sample OPC−NLL gap mostly **Direct Method / converged $\hat q$** vs under-trained SGD-NLL?
2. **Paper B (structure).** After matching families on population decision gap $B$, does residual **family** still move $D=V_{\mathrm{OPC}}-V_{\mathrm{NLL}}$ (and $D_{\mathrm{DM}}=V_{\mathrm{OPC}}-V_{\mathrm{DM}}$)?

- Protocol lock: `PROTOCOL_LOCKED_audit_structure.md`
- Results dump: `paper_ab_RESULTS.md`
- Launchers used: `run_novelty_matched_did.sh`, `run_paper_ab_queue.sh` (A on GPU0; B SoftThresh / R\* on GPU1/3)

### Symbol glossary (this memo)

- $V_m$: exact-greedy CTR for method $m\in\{\mathrm{NLL},\mathrm{OPC},\mathrm{DM}\}$.
- $D = V_{\mathrm{OPC}}-V_{\mathrm{NLL}}$: raw method gap (percentage points when written as pp).
- $D_{\mathrm{DM}} = V_{\mathrm{OPC}}-V_{\mathrm{DM}}$: DR-specific residue after removing the DM/ETO arm.
- $\mathrm{DM}-\mathrm{NLL} = V_{\mathrm{DM}}-V_{\mathrm{NLL}}$: size of the optimizer / $\hat q$ confound.
- $B=\Delta\Delta_{\mathrm{proj}}$: population oracle projection gap (decision gap between value-greedy and likelihood-greedy affine-bilinear oracles). Units: probability; reported in **pt** ($100\cdot B$).
- Matched $B$: choose different $\gamma$ per family so mean $B$ aligns across seeds 300–302.

---

## 2. Why SoftAND-geometry died (kills that forced the pivot)

### 2.1 Clean features explode the “small-$N$ OPC” story

Under `bias=none`, SoftAND $\gamma=0$:

$$
D(6.25\mathrm{k})\approx +10.3\,\mathrm{pp},
\qquad
\text{while population } B(0)\approx +0.11\text{–}0.16\,\mathrm{pt}.
$$

**In words:** the world is nearly well-specified in the residual channel, yet OPC looks far better than NLL. That cannot be “misspecification discovered DR.”

DiD of high vs none was **negative** (bias was suppressing the artifact, not causing it).

### 2.2 DM tracks OPC at $\gamma=0$

$$
V_{\mathrm{DM}}\approx V_{\mathrm{OPC}} \gg V_{\mathrm{NLL}}
\quad\text{at small }N\text{ under bias=none}.
$$

**In words:** giving DR a converged sklearn $\hat q$ on $[x,a,x{\cdot}a]$ while NLL trains a linear head with Adam for a few epochs is an unfair horse race. The “DR edge” was mostly **ETO / Direct Method**.

### 2.3 Capacity reverses SoftAND $\gamma=2$

With `mlp64`, SoftAND $\gamma=2$: $D$ goes from near zero / slightly positive at small $N$ to about $-4.2\,\mathrm{pp}$ at $400\mathrm{k}$ (NLL wins and the lead grows).

**In words:** “try capacity before switching objective” is a negative control, not SoftAND novelty.

Round-2 consensus: SoftAND-geometry spine **NO-GO**; venue workshop / RecSys Eval / maybe TMLR after rewrite — not AISTATS SoftAND-null.

---

## 3. Paper A — Audit math and locked cell

### 3.1 Contrasts

For each train size $N$:

$$
D(N)=V_{\mathrm{OPC}}(N)-V_{\mathrm{NLL}}(N),
\qquad
D_{\mathrm{DM}}(N)=V_{\mathrm{OPC}}(N)-V_{\mathrm{DM}}(N),
\qquad
\Delta_{\mathrm{ETO}}(N)=V_{\mathrm{DM}}(N)-V_{\mathrm{NLL}}(N).
$$

**Kill rule:** if $D_{\mathrm{DM}}\approx 0$ (or $|D_{\mathrm{DM}}|\ll|D|$) while $\Delta_{\mathrm{ETO}}\approx D$, the “DR win” is an optimizer/ETO confound.

### 3.2 Locked run

| Knob | Value |
|---|---|
| Tag | `audit_g0_biasnone_nll_opc_dm` |
| Residual | SoftAND spec, $\gamma=0$ (residual channel off) |
| Bias | `none` |
| $N$ | 6.25k, 25k, 100k |
| Seeds | 320–329 |
| Arms | `--methods nll opc dm` |

### 3.3 Results (done)

| $N$ | $D$ (OPC−NLL) | $D_{\mathrm{DM}}$ (OPC−DM) | DM−NLL |
|---|---|---|---|
| 6.25k | $+9.57$ $[+8.43,+10.70]$ | $+0.83$ $[+0.47,+1.20]$ | $+8.73$ |
| 25k | $+6.26$ $[+5.41,+7.12]$ | $\mathbf{-0.27}$ $[−0.38,−0.16]$ | $+6.53$ |
| 100k | $+1.54$ $[+1.00,+2.07]$ | $\mathbf{-0.66}$ $[−0.83,−0.49]$ | $+2.20$ |

**In words:** at clean $\gamma=0$, almost all of OPC−NLL is DM−NLL. From 25k up, **DM beats OPC**. Paper A audit thesis is **confirmed**.

Arms live in the study runner as opt-in methods (`dm`, `nll`, `opc`):

```59:62:training/run_full_study.py
VALID_STUDY_METHODS = ("opc", "no_propensity")  # the default arms
# Opt-in baselines (--methods): dm = policy trained and selected on q_hat alone (no propensities);
BASELINE_METHODS = ("dm", "tempered_logger", "nll", "nll_dr")
```

---

## 4. Population $B$ and matched dose (Paper B prerequisite)

### 4.1 Definition

$B$ is the population decision gap between a value-oracle and a likelihood-oracle in the affine-bilinear score class (computed by the novelty oracle ladder, not by finite-sample learners):

$$
B(\gamma)
=
V_{\mathrm{greedy}}(\pi^\star_{\mathrm{value}};\gamma)
-
V_{\mathrm{greedy}}(\pi^\star_{\mathrm{likelihood}};\gamma).
$$

**In words:** how many CTR points you leave on the table if you fit the locked class by likelihood instead of by value, with infinite data and true $q_\gamma$. Equal $\gamma$ is **not** equal loudness: SoftThresh ≫ SoftAND ≫ R\* ≫ NC1 ≫ PL in mean $B$ at the same $\gamma$.

Driver: `run_novelty_oracle_ladder.py` → shards `novelty_oracle_ladder_{rstar,softand,softthresh,pl_nc1}.csv` → merged `novelty_oracle_ladder.csv`.

### 4.2 Locked matches (3-seed means, `bias=none`)

| Role | Family | $\gamma$ | mean $B$ (pt) |
|---|---|---|---|
| Mid | R\* | 0.75 | 5.18 |
| Mid | SoftAND | 0.5 | 5.47 |
| Structure | SoftThresh | 0.5 | 7.54 |
| Structure | R\* | 1.0 | 7.40 |

---

## 5. Paper B — Structure at matched $B$

### 5.1 Question

After matching $B$ (and using the **same** `nll`/`opc`/`dm` stack, seeds 320–329, $N=100\mathrm{k}$, `bias=none`):

$$
\text{Does } D(\text{family}) \text{ still differ across SoftThresh / SoftAND / R\*?}
$$

**Kill:** if SoftThresh and SoftAND sit on the same $D=f(B)$ curve as R\* (CIs overlap) → structure dead; scalar $B$ (+ optimizer) dominate.  
**Survive:** if R\* remains clearly above SoftThresh/SoftAND on $D$ and $D_{\mathrm{DM}}$ → family/structure still matters — **scoped**, not SoftAND-null.

### 5.2 Results (done)

**High match ($B\approx 7.5\,\mathrm{pt}$):**

| Family | $\gamma$ | $D$ | $D_{\mathrm{DM}}$ |
|---|---|---|---|
| SoftThresh | 0.5 | $+0.83$ $[+0.39,+1.27]$ | $+1.35$ |
| R\* | 1.0 | $\mathbf{+2.52}$ $[+1.68,+3.37]$ | $\mathbf{+3.15}$ |

**Mid match ($B\approx 5.3\,\mathrm{pt}$, DM backfill included):**

| Family | $\gamma$ | $D$ | $D_{\mathrm{DM}}$ |
|---|---|---|---|
| SoftAND | 0.5 | $+1.18$ $[+0.64,+1.71]$ | $+0.97$ |
| R\* | 0.75 | $\mathbf{+2.14}$ $[+1.47,+2.82]$ | $\mathbf{+2.03}$ |

**In words:** SoftThresh (and SoftAND) fall **off** R\*’s curve at matched loudness. Under residuals, OPC **beats** DM — unlike the $\gamma=0$ audit cell. Structure survives as a scoped observation; SoftAND-null does not return.

Tags: `struct_st15_g0.5_biasnone_nll_opc_dm`, `struct_rstar_v2_g1.0_biasnone_nll_opc_dm`, mid `nov_geom_*` + DM backfill.

---

## 6. Combined spine (what we are writing toward)

> Under clean well-spec ($\gamma=0$), finite-sample OPC−NLL gaps are an **optimizer / ETO confound**: DM matches or beats OPC while SGD-NLL lags. Under **amplitude-matched** residual families, **structure reappears**: R\* yields a larger OPC edge than SoftAND/SoftThresh at the same population $B$, and OPC beats DM — so DR is not always “just DM,” but SoftAND geometry remains the wrong novelty claim.

**Venue posture:** workshop / RecSys Eval / TMLR-style audit+structure note. Not AISTATS SoftAND-null.

---

## 7. What to do next (and what not to do)

### Do

1. Rewrite Abstract / Intro / Conclusion of `paper/PAPER_DRAFT.md` to match §6 (stop selling SoftAND-null).
2. Lead figures: (i) γ=0 NLL/DM/OPC vs $N$; (ii) matched-$B$ family panel with $D$ and $D_{\mathrm{DM}}$.
3. Keep SoftAND/mlp64/DiD(high−none) as **falsification appendix**, not the title.

### Do not

- More SoftAND $\gamma$ / mega-$N$ / hybrid zoo as novelty.
- Equal-$\gamma$ R\* vs SoftAND plots as the main claim.
- Treat the ~1–2 pp R\*−SoftAND gap as a standalone conference spine without A.

### Optional follow-ups (only if write-up demands)

- Converged L-BFGS / long-epoch NLL (stronger “matched optimizer” than DM-as-ETO proxy).
- `val∝N` on the small-$N$ audit cell.
- SoftAND γ=0.75 as optional third mid-ladder point (not required for the kill already in hand).

---

## 8. File map for this stage

| File | Role |
|---|---|
| `PROTOCOL_LOCKED_audit_structure.md` | Locked A+B protocol |
| `paper_ab_RESULTS.md` | Numbers + combined thesis |
| `paper_a_audit_results.md` / `paper_b_struct_peek.md` | Intermediate peeks |
| `novelty_oracle_ladder.{csv,md}` | $B(\gamma)$ ladder |
| `matched_did_mid_results.md` | Mid R\*/SoftAND without DM (superseded by DM backfill in `paper_ab_RESULTS`) |
| `run_paper_ab_queue.sh` / `run_novelty_matched_did.sh` | Launchers |
| `paper/PAPER_DRAFT.md` | Manuscript (needs Abstract/Intro rewrite to §6) |
| `WALKTHROUGH.md` | **Old** SoftAND/hybrid geometry tour — historical |

---

## 9. Bottom line

**Where we are:** compute for A+B is finished; SoftAND-geometry is dead; audit confirmed; matched-$B$ structure is weakly but clearly alive (R\* > SoftThresh/SoftAND; OPC≫DM under residuals).

**What we are trying to do now:** write the paper as an **honest torture-chamber note** — nuisance audit first, scoped structure second — not a SoftAND-null theory paper.
