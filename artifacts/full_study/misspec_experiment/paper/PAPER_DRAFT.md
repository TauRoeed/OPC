# Decision Regret of Logged Likelihood vs Doubly Robust Learning: An Oracle Phase Diagram

**Working draft** · Offline policy learning / recommender bandits · Target: RecSys (Eval/Methods) / TMLR; AISTATS if DiD+theory holds  
**Protocol:** misspec-DR-v1 + latent-alt-v1.0 + hybrid-seq · Artifacts under `artifacts/full_study/misspec_experiment/`

> **One-line claim.** In a restricted score class, logged NLL vs DR is a sample-size / capacity race. The primary positive result is confirmatory DiD under the even residual \(R^\star\); SoftAND\* null at moderate \(\gamma\) and SoftAND/SoftThresh \(N\)-scaling form a qualification phase diagram—not a second paper. NLL→DR epoch warm-start is a linear-class schedule, not a default estimator or asymptotic misspecification theorem.

---

## Abstract

Offline policy learning for recommender bandits often pits structural likelihood fitting (logged NLL; estimate-then-optimize) against doubly robust (DR) value optimization (decision-aware / IEO). Empirical comparisons entangle capacity, HPO, sample size, and class misspecification. We introduce a **controlled residual dial** \(\gamma\) on a synthetic click world from MovieLens BPR factors, with logging policy and HPO held by common random numbers. The primary estimand is

\[
D(\gamma)=V(\pi^{\mathrm{DR}}_\gamma)-V(\pi^{\mathrm{NLL}}_\gamma),\qquad
\mathrm{DiD}=D(\gamma^\star)-D(0).
\]

On the pre-registered even residual \(R^\star\), confirmatory DiD at \(\gamma^\star=0.5\) is **\(+1.53\) CTR points** (95% CI \([+0.97,+2.09]\), \(10/10\) seeds). Soft-gate residuals (SoftAND\*/SoftThresh) open large *oracle* projection gaps at moderate \(\gamma\) but yield **null** learner DiD until \(\gamma\to\infty\) (\(\gamma=100\)). SoftAND \(N\)-scaling under bias=high shows \(D(N)\) at \(\gamma\in\{0,0.5\}\) overlay through \(\sim 100\mathrm{k}\) (DiD\(\approx 0\)); what grows with \(N\) is \(D(2)-D(0)\), with a **re-entrant** linear gap at \(\gamma=2\). SoftAND MLP capacity flips \(\gamma=2\) toward clear NLL by \(100\mathrm{k}\) (extends in flight). An NLL→DR warm-start schedule helps in the linear class but loses to NLL on SoftAND MLP \(\gamma=2\) @\(100\mathrm{k}\). We argue for DiD hygiene, phase diagrams over thumb rules, and for treating hybrid as a schedule—not an asymptotic claim. Misspec favoring DR is known; the dial, SoftAND null, and measured \(N\) crossings are the empirical contribution.

---

## 1. Introduction

**Problem.** Industrial recommender logging still optimizes logged logistic likelihood. Offline policy learning (OPL) theory recommends IPS/DR when propensities are known, but practitioners lack a clean answer to: *when* does DR beat a well-tuned NLL baseline of the *same* policy-head capacity?

**Gap.** Prior sims often change bias, model class, and objective together. Wins for DR can be capacity or HPO artifacts. Wins for NLL can be well-specification—or small-\(N\) / embedding-bias effects—in disguise. Theory already knows misspecification can favor DR; what is missing is a recommender dial with DiD hygiene and measured crossings in \(N\) and capacity.

**Approach.** Fix logger temperature. Dial a residual \(\phi\) in the *true* click model. Compare DR vs NLL under shared Optuna draws (CRN). Primary contrast is DiD of the value gap at fixed \(N\), with SoftAND/SoftThresh \(N\)-scaling as qualification.

**One spine (not two papers).**

1. **Primary positive:** confirmatory \(R^\star\) DiD at moderate \(\gamma\).
2. **Qualification:** SoftAND\* null DiD at the same moderate \(\gamma\) (large oracle gap, null learner); SoftAND/ST phase diagram in \(N\) (γ=0 overlay; γ=2 re-entrant); capacity can flip SoftAND toward NLL.
3. **Schedule note:** NLL→DR warm-start interpolates in the *linear* class; not a default estimator (MLP SoftAND counterexample).

**What we do *not* claim.** DR does not “fix confounding” here (π₀ is simulator-true). SoftAND\* does not escape arbitrary bilinear/Blob capacity. Hybrid is neither MLE nor doubly robust—only an empirical epoch schedule. Finite mega-\(N\) under free HPO is not a proved asymptotic. \(\gamma=0\) under `--bias-configs high` is not clean well-spec.

---

## 2. Related work

- **DR / OPL:** Dudík et al.; SNIPS; continuous-action and contextual bandit off-policy estimators. We use raw DR with cross-fit \(\hat q\) as the Phase-1 identifying loss.
- **ETO vs IEO / decision-aware learning:** Estimate-then-optimize vs integrate-estimate-optimize / decision-focused training (e.g. Elmachtoub & Grigas; Hu–Kallus–Mao and related decision-aware bandit / OPL work). Our empirical framing is recommender ETO (logged NLL → greedy) vs IEO (DR value optimization) under a locked class-misspec dial.
- **Logged bandits & recommenders:** CausE, BLOB / score-class methods, BPR embeddings as simulators. We treat CausE/BLOB as Phase-2 references, not the identifying NLL cell.
- **Misspecification studies:** Often unstructured noise or reward-model error; DR consistency under misspec is known. We target **class misspecification** of the click logit relative to affine-bilinear learners and contribute a dial, SoftAND null at moderate \(\gamma\), and measured \(N\)/capacity crossings—not a new consistency theorem.
- **Multi-objective OPL:** KL-to-logger and CRM variance penalties exist in our codebase; they regularize toward π₀, not toward likelihood geometry. Our hybrid is NLL→DR warm-start, distinct from KL.

---

## 3. Setup and estimand

### 3.1 World

Clean user/item factors from BPR on MovieLens-1M. Optional combined-high representation bias produces logging features `our_*`. Truth uses clean factors. Logger softmax temperature is **frozen at \(\gamma=0\)** within each seed; reference CTR is held at 5% by resolving an offset \(b'(\gamma)\).

### 3.2 Misspecification dial

\[
\ell^*_\gamma(u,a)=\mathrm{scale}\langle x_u,y_a\rangle+b'(\gamma)+\gamma\,\alpha\,\phi(u,a),
\qquad \mathrm{sd}(\phi)=1.
\]

Thus \(\gamma\) is the residual-to-linear SD ratio. \(\gamma=0\) is bilinear truth *in the residual channel*; \(\gamma=100\) is effectively \(\phi\)-dominated ranking (empirically \(\mathrm{sd}(\mathrm{residual})/\mathrm{sd}(\mathrm{linear})\approx 90\text{–}100\)).

### 3.3 Residual families

| Family | Construction | Role |
|---|---|---|
| \(R^\star\) | Second random projection index; even map \(\psi(t)=\tanh(s(t^2-1))\); double-center; unit-SD | **Primary** positive result |
| SoftAND\* | Softplus gates on projected coords (\(c=1,s=0.25\)); product; ⊥ to clean affine-bilinear span; unit-SD | Named stress test / latent alternative |
| SoftThresh | Softplus threshold on standardized \(z_2\); catalog ⊥ | Named stress test / latent alternative |
| PL | Pure bilinear \(z_2\) (no ⊥) | Foil: second linear channel |
| NC1 | Feature-free noise, energy-matched (`nc1_amp=0.5`) | Negative control |

### 3.4 Learners (Phase 1)

Matched **policy-head** capacity: `GlobalLinearCorrection` on both sides + learnable logit scale.  
**Disclose:** DR also fits an extra sklearn \(\hat q\) on `[x,a,x*a]` — matched capacity is policy-head only, not the full estimator stack.  
Arms: **OPC/DR** (raw DR, direct gradient, DR-LB select), **NLL/NLL**, kill arms **NLL/DR** and **DM/DR**.  
Identifying Phase-1: \(n=10^5\) train, val \(2\cdot10^4\), 20 Optuna trials, shared random-search configs across \(\gamma\).  
Scaling ladders reuse fixed val \(20\mathrm{k}\) for all train \(N\) (at \(6.25\mathrm{k}\), val ≫ train). Known \(\pi_0\); oracle greedy CTR.

### 3.5 Estimand and go rule

Exact greedy CTR \(V_{\mathrm{gr}}\). SEOI \(=0.5\) pt. Go: DiD point \(\ge 0.5\), CI LB \(>0\), same sign \(\ge 7/10\) seeds; NC1 \(|\mathrm{DiD}|\le 0.3\) (R\* protocol).

---

## 4. Protocol discipline

Phase-0a oracle gates (flip, \(\Delta\Delta_{\mathrm{proj}}\), headroom, logger drift, NC1, foil separation) lock \((\text{family},\gamma^\star,\text{bias})\) *before* confirmatory training. SoftAND\* won lexicographically over SoftThresh on combined-high at \(\gamma^\star=0.5\) despite SoftThresh’s larger \(\Delta\Delta_{\mathrm{proj}}\)—by design, not max-gap cherry-picking. Confirmatory seeds are disjoint from calibration (R\*: 300–309; SoftAND: 310–319).

---

## 5. Main results

### 5.1 \(R^\star\): moderate misspec favors DR (primary)

**Table 1.** Mean greedy CTR (%) and \(D=V(\mathrm{DR})-V(\mathrm{NLL})\) on ml, combined-high, seeds 300–309.

| \(\gamma\) | NLL | DR (OPC) | \(D\) (pt) |
|---:|---:|---:|---:|
| 0 | 18.06 | 16.99 | −1.07 |
| 0.25 | 17.96 | 17.26 | −0.70 |
| 0.5 | 17.96 | **18.42** | **+0.46** |

**DiD** \(=D(0.5)-D(0)=\) **\(+1.53\)** pt · 95% CI \([+0.97,+2.09]\) · **10/10** seeds positive · **GO**.

NC1 control DiD \(=+0.20\) (within \(\pm 0.3\)). Kill switches: win does not collapse to DM; does not vanish under NLL→DR selection (`nll_dr`).

BLOB-class lean DiD (5 seeds): \(+1.31\) pt, CI crosses the 7/10 rule (underpowered) but same sign pattern.

### 5.2 SoftAND\* / SoftThresh: oracle ≠ learner at moderate \(\gamma\)

**Phase-0a (oracle).** SoftAND\* @ \(\gamma=0.5\): mean \(\Delta\Delta_{\mathrm{proj}}=4.35\) pt, passes G0–G6. SoftThresh \(\tau=1.5\): \(6.95\) pt (larger gap, lower lex priority).

**Phase-1 DiD @ \(\gamma\in\{0.25,0.5,0.75\}\) (seeds 310–319).** All SoftAND/SoftThresh DiDs are **null** (SoftAND @0.5: \(+0.09\), CI \([-0.11,+0.29]\)). Absolute CTRs rise for *both* NLL and DR under SoftThresh; the gap does not flip.

**Interpretation.** Projection-gap oracles overstate transferable misspec when a large linear channel remains: NLL’s bilinear fit still tracks value. SoftAND null at moderate \(\gamma\) is an insight, not a failure—large proj gap with null learner DiD.

### 5.3 \(\gamma=100\): \(\phi\)-dominated regime

**Table 2.** DiD at \(\gamma=100\) vs \(\gamma=0\).

| Residual | DiD (pt) | 95% CI | Signs |
|---|---:|---|---|
| SoftAND\* | +3.76 | [+2.07, +5.46] | 10/10 |
| SoftThresh \(\tau=1\) | +4.64 | [+2.84, +6.45] | 10/10 |
| SoftThresh \(\tau=1.5\) | +6.09 | [+4.45, +7.73] | 10/10 |
| SoftThresh \(\tau=2\) | +7.17 | [+5.24, +9.10] | 10/10 |
| \(R^\star\) | +6.10 | [+4.58, +7.62] | 10/10 |

At \(\gamma=100\), DR overtakes NLL for every family. SoftThresh’s larger oracle gaps finally appear as larger DiDs once the linear channel is drowned out.

### 5.4 Hybrid: NLL → DR warm-start (\(f^\star=0.5\))

Train logged NLL for fraction \(f\) of epochs (click bias on), freeze bias, continue with raw DR; select by DR-LB. Pilot (seeds 100–102) locks \(f^\star=0.5\).

**Table 3.** Confirmatory mean greedy CTR (%). H = `hybrid_seq_f0.5`.

*SoftAND\** (310–319)

| \(\gamma\) | H | NLL | DR | nll_dr | \(V(H)-V(\mathrm{NLL})\) | Gates |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 18.23 | 18.49 | 17.34 | 16.99 | −0.26 | G_well ✓ |
| 0.5 | 18.97 | 18.73 | 17.67 | 17.13 | +0.24 | misspec ✗ (CI) |
| 100 | **21.79** | 18.01 | 20.63 | 18.01 | **+3.78** | misspec ✓ · >DR |

*R\** (300–309)

| \(\gamma\) | H | NLL | DR | nll_dr | \(V(H)-V(\mathrm{NLL})\) | Gates |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 17.91 | 18.06 | 16.99 | 14.10 | −0.15 | G_well ✓ |
| 0.5 | **19.50** | 17.96 | 18.42 | 14.57 | **+1.54** | misspec ✓ · >DR |

Hybrid beats selection-only `nll_dr` everywhere meaningful (G_kill). Selection hybrid `nll_dr` can crash −3–4 pp relative to train-objective hybrid — DR-LB selection variance is a credibility risk, not a recommended deploy path.

**Table 4 (sensitivity).** All three \(f\) on confirmatory seeds — mean greedy CTR (%).

*SoftAND\**

| \(\gamma\) | \(f{=}0.25\) | \(f{=}0.5\) | \(f{=}0.75\) | NLL | DR |
|---:|---:|---:|---:|---:|---:|
| 0 | 18.13 (−0.36) | **18.23** (−0.26) | 18.22 (−0.27) | 18.49 | 17.34 |
| 0.5 | 18.82 (+0.10) | **18.97** (+0.24) | 18.95 (+0.22) | 18.73 | 17.67 |
| 100 | 21.74 (+3.74) | **21.79** (+3.78) | 21.58 (+3.57) | 18.01 | 20.63 |

*R\**

| \(\gamma\) | \(f{=}0.25\) | \(f{=}0.5\) | \(f{=}0.75\) | NLL | DR |
|---:|---:|---:|---:|---:|---:|
| 0 | 17.38 (−0.68)⚠ | **17.91** (−0.15) | 17.95 (−0.11) | 18.06 | 16.99 |
| 0.5 | 19.10 (+1.14) | 19.50 (+1.54)✓ | **19.56** (+1.60)✓ | 17.96 | 18.42 |

(Parentheses = vs NLL in CTR pt. ⚠ fails G_well; ✓ passes G_misspec.)

**Reading.** \(f{=}0.5\) and \(f{=}0.75\) are nearly tied on confirmatory cells; \(f{=}0.25\) is too DR-heavy (fails G_well on R\*@0). Hybrid is a **linear-class schedule**, not a new estimator. SoftAND MLP \(\gamma=2\) @\(100\mathrm{k}\) is a counterexample where NLL leads and hybrid loses (§5.5).

### 5.5 Scaling in \(N\), embedding noise, capacity, mega-\(N\) (SoftAND / SoftThresh qualification)

**Phone lab note (compiled):** `paper/REPORT_smallN_ess_bias_infinity.{tex,pdf}` · figures in `paper/figs/` · absolute CTR tables `FULL_RESULTS_CTR.md`.

**Disclose (all SoftAND/ST scaling).** Main bias=high ladders: \(\gamma=0\) is **not** clean well-spec (biased features + covariate shift). DR has unmatched sklearn \(\hat q\) on `[x,a,x*a]`. Val fixed at \(20\mathrm{k}\) unless noted. Known \(\pi_0\); oracle greedy CTR.

**`bias=none` SoftAND (done; kill for attribution).** Clean-feature SoftAND \(\gamma\in\{0,0.5,2\}\) **inflates** small-\(N\) OPC (\(D(0)=+10.3\) at \(6.25\mathrm{k}\) vs \(+1.6\) under high) and **never** flips \(\gamma=0\) to NLL through \(400\mathrm{k}\) (\(D=+0.31\) clear OPC). DiD\(_{\mathrm{high}-\mathrm{none}}\) is strongly **negative** (\(\approx -7\) to \(-9\) pt at small \(N\)). **DM (\(n=10\)) on \(\gamma=0\) tracks OPC** (e.g. \(6.25\mathrm{k}\): DM \(28.2\) vs OPC \(29.1\); \(400\mathrm{k}\): DM \(30.0\) vs OPC \(29.7\)) — the small-\(N\) OPC edge is mostly \(\hat q\)/direct-method, not residual misspec. Do **not** claim bias=high explains small-\(N\) OPC. val∝N, WD, SoftThresh/R\*v2, oracle-\(\hat q\), and matched-\(B\) DiD are in flight.

**Raw \(D\) vs DiD (SoftAND linear, bias=high).** At \(\gamma\in\{0,0.5\}\), \(D(N)\) curves **overlay** through \(\sim 100\mathrm{k}\): clear OPC at \(6.25\mathrm{k}\) (\(D(0)=+1.61\), \(D(0.5)=+1.58\)) flips to clear NLL by \(100\mathrm{k}\) (\(D(0)=-1.45\), \(D(0.5)=-1.37\)). Thus DiD \(D(0.5)-D(0)\approx 0\) **within bias=high**. What grows with \(N\) is \(D(2)-D(0)\).

**Re-entrant \(\gamma=2\) (linear SoftAND).** \(D(N)\) is **U-shaped**, not a persistent gap: clear OPC at \(6.25\mathrm{k}\) (\(D=+1.70\)), clear NLL dip at \(50\mathrm{k}\) (\(D=-0.56\)), clear OPC again at \(400\mathrm{k}\) (\(D=+0.93\); P1 \(n=20\): \(D=+1.15\)). Free-HPO SoftAND @ \(3.2\mathrm{M}\): \(D=+2.85\) \([+2.20,+3.51]\) under this **linear** class — report as “through \(3.2\mathrm{M}\) under free HPO,” never as a proved infinity limit. SoftThresh \(\gamma=2\) free @ \(3.2\mathrm{M}\): \(D=+6.68\). SoftThresh mild \(\gamma=0.5\) free @ \(3.2\mathrm{M}\) is **clear OPC** (\(D=+0.87\)), contradicting any deployable “mild → NLL” thumb rule (possible second crossover \(N^{\star\star}\)). Locked \(n_{\mathrm{trials}}=1\) falsely revived mild-\(\gamma\) OPC at mega-\(N\) (footnote artifact); do not join locked↔free HPO as one curve.

**Hybrid schedule (linear).** Under \(\gamma\approx 2\), `hybrid_seq_f0.5` (and adapt) usually maximize absolute greedy CTR from mid \(N\) through mega-\(N\) in the linear class. This is warm-start / optimization behavior, not a default estimator.

**Embedding noise (matched `signal_kept`).** Group/cluster noise yields the largest OPC/hybrid edges; vector/personal is muddier; warp alone is softest for OPC and often NLL at \(100\mathrm{k}\). All-three cocktail @ kept\(\approx 0.5\) + mild \(\gamma\): clear NLL at \(100\mathrm{k}\). (Fairness figure: all50 kept≈0.50 vs solos @0.85 are not matched across bars.)

**Capacity (mlp64 done through \(400\mathrm{k}\)).** SoftAND \(\gamma=2\) + bias-high: linear \(D\) unclear at \(100\mathrm{k}\); mlp64/256 flip **clear NLL** by \(100\mathrm{k}\). mlp64 extend **complete** (\(n=10\)): NLL lead **grows** — \(D=-2.8\) @\(100\mathrm{k}\), \(-3.8\) @\(200\mathrm{k}\), \(-4.2\) @\(400\mathrm{k}\). Hybrid still loses to NLL at \(100\mathrm{k}\) (mlp64: NLL \(22.5\) vs hybrid \(21.4\)). Existing \(R^\star\) mlp256 through \(400\mathrm{k}\) compresses point \(D\) (\(+2.04\to +0.93\)) but stays non-negative (wide CIs, \(n=5\)) — do not overclaim SoftAND capacity as universal.

**Go/no-go (2026-12-08).** SoftAND-null / residual-geometry novelty chase: **NO-GO**. Under bias=none, DM tracks OPC while NLL lags (~+10 pp at 6.25k is mostly \(\hat q\)/DM). DiD\(_{\mathrm{high}-\mathrm{none}}\) is negative. Keep confirmatory \(R^\star\) DiD + capacity qualification; demote SoftAND geometry as a paper claim.

**Paper A+B (2026-12-10).** Audit @ γ=0 `bias=none` (seeds 320–329): OPC−NLL = +9.6/+6.3/+1.5 pp at 6.25k/25k/100k, but OPC−DM = +0.8/−0.3/−0.7 — **DM matches or beats OPC**; the “DR win” is SGD-NLL vs converged ETO. Structure @ matched \(B\): R\* γ=1.0 (B≈7.4) D=+2.5 vs SoftThresh γ=0.5 (B≈7.5) D=+0.8; mid pair R\* γ=0.75 D=+2.1 vs SoftAND γ=0.5 D=+1.2; both residual cells show **OPC≫DM**. Spine: well-spec gaps are optimizer confounds; under matched loudness, residual *family* still moves DR residue (R\* > SoftAND/SoftThresh) — not SoftAND-null. See `paper_ab_RESULTS.md`.

**ESS.** Kish \(\rho\) does not mediate \(\mathrm{sign}(D)\) (M2 kill: 56\% disagreement).

**Exploratory only.** Deployable thumb rules (“mild γ → NLL after \(N^\star\)”) contradict SoftThresh mild-\(\gamma\) mega-\(N\) clear OPC and the SoftAND γ=0 overlay; demote to lab notes or drop.

### 5.6 Phase-2 references: CausE / BLOB (standalone; already run)

Identifying contrast remains Phase-1 linear. Phase-2 asks whether the R\* DiD pattern survives against prior-work recipes under matched mlp capacity. Full tables: `paper/PHASE2_CAUSE_BLOB_ADDENDUM.md`.

**Table 5.** OPC-mlp64 vs CausE-cap-C-mlp64 (seeds 300–309). \(D=V(\mathrm{OPC})-V(\mathrm{CausE})\).

| \(\gamma\) | \(D\) (pt) |
|---:|---:|
| 0 | −1.46 |
| 0.25 | −0.87 |
| 0.5 | **+0.87** |

**DiD = +2.32** pt · 95% CI \([+1.11,+3.54]\) · **9/10** signs.

Absolute at \(\gamma^\star\): OPC-mlp **19.55%**, CausE-C-mlp 18.68%, CausE-C-linear 19.04%, **BLOB-l10-nq 20.09%**. Refs DiDs (OPC-mlp − ref): vs CausE-linear **+1.86** (10/10); vs BLOB **+1.20** (8/10) — OPC *closes gap* but still **trails BLOB in level**. Do not claim “OPC beats BLOB.”

**Two BLOBs.** `BLOB-l10-nq` is the published ELBO prior-work arm (`methods=blob`). The lean **blobcls** DiD (§5.1, +1.31 / 4/5 seeds) uses `policy_transform=blob` (ScoreClass \(x^\top Ma+\kappa\)) under matched OPC vs NLL — same phenomenon, different method. CausE/BLOB *train* hybrids are not in `hybrid_seq` today; see `PROTOCOL_DRAFT_phase2b.md`.

### 5.7 Multi-dataset hybrid (R\*, \(f=0.5\), \(n=20\))

**Table 6.** \(V(H)-V(\mathrm{NLL})\) at \(\gamma^\star\) and H−NLL DiD \(D_H(\gamma^\star)-D_H(0)\) (CTR pt, 95% \(t\) CI). Full cell tables: `hybrid_by_cell/REPORT.md`.

| Dataset | \(\gamma^\star\) | H−NLL @\(\gamma^\star\) | 95% CI | signs | H−NLL DiD | 95% CI | signs |
|---|---:|---:|---|---:|---:|---|---:|
| ml | 0.5 | +0.99 | [+0.33,+1.65] | 14/20 | +1.19 | [+0.59,+1.79] | 17/20 |
| anime | 0.6 | +0.72 | [+0.39,+1.05] | 17/20 | +0.50 | [+0.08,+0.92] | 16/20 |
| myket | 0.5 | +0.77 | [+0.29,+1.25] | 17/20 | +0.69 | [+0.16,+1.22] | 14/20 |
| kuairand (mlsize) | 0.5 | +0.53 | [+0.14,+0.92] | 13/20 | +1.31 | [+0.92,+1.69] | 20/20 |
| kuairec (mlsize) | 0.5 | +0.58 | [+0.12,+1.04] | 15/20 | +0.72 | [−0.06,+1.50] | 14/20 |
| kuairand (full) | 0.5 | +0.03 | [−0.41,+0.47] | 11/20 | +0.61 | [+0.12,+1.11] | 16/20 |
| kuairec (full) | 0.5 | +0.61 | [+0.09,+1.15] | 14/20 | +1.30 | [+0.72,+1.88] | 18/20 |

At \(\gamma=0\), H is near NLL on ml/anime/myket (mean H−NLL \(\approx -0.2\) to \(+0.2\)); kuairand full pays a clearer tax (\(-0.58\), CI entirely below 0). SoftThresh \(\tau=1.5\) @ \(\gamma=100\): H−NLL **+6.10** [+4.04,+8.15] (10/10).

### 5.8 Decision analysis for the hybrid *schedule* (exploratory; linear-class cells)

We treat each locked (dataset, misspec, \(\gamma\)) cell as a unit and ask which *deployable* policy minimizes **summed regret** relative to the better of \(\{H,\mathrm{NLL}\}\) by the sign of mean \(V(H)-V(\mathrm{NLL})\):

\[
R(\pi)=\sum_c \mathbf{1}\{\pi(c)\neq \pi^\star(c)\}\,\lvert \Delta_c\rvert,
\qquad \Delta_c=V_c(H)-V_c(\mathrm{NLL}).
\]

**Empirical regret (CTR pt summed over cells; see `hybrid_by_cell/when_to_use.json`).**

| Policy | Summed regret |
|---|---:|
| Always NLL | 16.50 |
| Always hybrid (\(f=0.5\)) | **3.03** |
| Hybrid iff OPC−NLL \(\ge 0.5\) | 6.62 |
| Hybrid unless OPC−NLL \(\le -1.0\) | **0.62** |

**Regime means of H−NLL.** Well-spec (\(\gamma=0\)): \(-0.27\) pt (0/10 cells with CI LB\(>0\)). Mid \(\gamma\): \(+0.70\) (6/9 clear). Extreme (\(\gamma=100\)): \(+4.94\) (2/2 clear).

**Reading (downgraded).**
1. On this **linear-class** locked grid, always-hybrid’s in-sample regret beats always-NLL — but the table is overweight in \(\gamma=100\) cells and is **not** a recommendation to ship hybrid as a default estimator.
2. SoftAND MLP \(\gamma=2\) @\(100\mathrm{k}\) is a clear counterexample (NLL leads; hybrid loses).
3. **Do not** gate hybrid on “OPC already beats NLL by \(\ge 0.5\)” even within the linear grid: that rule misses mid-\(\gamma\) SoftAND cells where OPC still trails NLL but hybrid already helps.
4. Adaptive val-NLL plateau switching (`hybrid_seq_adapt`, \(n=20\)) matches fixed \(f=0.5\) within noise:
   R\* A−NLL DiD **+1.44** [+1.03,+1.85] vs H−NLL +1.19; SoftAND@100 A−NLL **+3.64** vs H **+3.80**;
   SoftThresh@100 A−NLL **+6.39** vs H **+6.71**. A−H CIs cover 0 everywhere — no clear win over locked \(f^\star\).

---

## 6. Discussion

**Mechanism.** DiD tracks whether misspecification creates a *value–likelihood* projection gap that linear NLL cannot close. \(R^\star\)’s even structure does so at moderate \(\gamma\). SoftAND\*/SoftThresh need near-infinite \(\gamma\) (or large \(N\) under strong orthogonal residuals) before learner DiD grows—oracle \(\Delta\Delta_{\mathrm{proj}}\) alone is not sufficient for Phase-1 transfer. SoftAND \(N\)-scaling shows the small-\(N\) OPC edge is shared with \(\gamma=0\) under bias=high; DiD nets that baseline out.

**Theory framing.** Empirically this is recommender ETO vs IEO / decision-aware learning under a locked dial. Misspec favoring DR is known; contribution is the dial, confirmatory \(R^\star\) DiD, SoftAND null at moderate \(\gamma\), and measured \(N\)/capacity crossings.

**Hybrid.** NLL→DR is a linear-class warm-start schedule. Absolute CTR gains under strong SoftAND/ST \(\gamma\) are interesting in practice but may also signal DR under-optimization after a cold start. Do not export “default hybrid” from the in-sample regret table.

**Capacity.** Try capacity before switching objective: SoftAND mlp64 flips \(\gamma=2\) toward NLL by \(100\mathrm{k}\) and the NLL lead grows through \(400\mathrm{k}\) (partial); \(R^\star\) mlp256 through \(400\mathrm{k}\) still shows non-negative point \(D\).

**Phase-2.** Matched mlp OPC vs CausE-cap reverses with \(\gamma\) (DiD +2.32). Published BLOB remains a strong absolute baseline; relative DiD ≠ level win. Score-class (blobcls) DiD should not be read as a test of the BLOB ELBO.

**Limits.** Simulator-true π₀; policy-head-matched identifying contrast with unmatched DR \(\hat q\); SoftAND\* still low-rank after residualization; main SoftAND/ST scaling used bias=high (bias=none SoftAND now shows the small-\(N\) OPC story is *not* confound-driven); \(\gamma=100\) is a stress test; external validity restricted to restricted-class greedy value, not practitioner selection with estimated DR; multi-ds Phase-0a aborts for kuai under locked gates (learner tables still reported).

**Practice.** (i) Prefer DiD / locked protocols when claiming “DR helps under misspec.” (ii) Do not trust oracle projection gaps without learner DiD. (iii) Map \(D(N,\gamma)\) / DiD\((N,\gamma)\) rather than exporting thumb-rule \(N^\star\). (iv) Treat NLL→DR as a schedule to try in the linear class, not a proved default. (v) Name CausE/BLOB refs carefully; separate score-class from ELBO.

---

## 7. Conclusion

Controlled class misspecification can reverse the NLL–DR ranking under matched policy-head capacity. The even residual \(R^\star\) yields a clean confirmatory DiD at moderate \(\gamma\) (primary). SoftAND\* is null at the same moderate \(\gamma\) despite large oracle gaps; SoftAND/SoftThresh \(N\)-scaling qualifies when the claim transfers (γ=0 overlay; γ=2 re-entrant; capacity incomplete). Sequential NLL→DR hybridization is a linear-class warm-start, not an asymptotic misspecification theorem. We release protocols, seeds, and analysis scripts for replication.

---

## Reproducibility

| Item | Location |
|---|---|
| Locked protocols | `PROTOCOL_LOCKED.md`, `PROTOCOL_APPROVAL_latent_alt.md`, `PROTOCOL_DRAFT_hybrid.md` |
| Phase-1 R\* | `phase1_did/`, seeds 300–309 |
| SoftAND / SoftThresh | `phase1_softand_did/`, `phase1_st*_did/`, `*_g100_did/` |
| Hybrid | `hybrid_seq_h1/`, `hybrid_by_cell/`, `run_hybrid_seq.sh` |
| Scaling / capacity lab note | `paper/REPORT_smallN_ess_bias_infinity.{tex,pdf}`, `FULL_RESULTS_CTR.md` |
| Phase-2 CausE/BLOB | `phase2/`, `blobcls_did/`, `PHASE2_CAUSE_BLOB_ADDENDUM.md` |
| Phase-2b draft | `PROTOCOL_DRAFT_phase2b.md` |
| Conference review consensus | `paper/REVIEW_NOTES_CONFERENCE.md` |
| Numbers cache | `paper_results_cache.json` |

---

## Appendix stubs (to expand)

- A. Residual definitions (R\*, SoftAND\*, SoftThresh, ⊥ projector)  
- B. Full Phase-0a gate tables  
- C. Per-seed DiD forests  
- D. Kill-switch and ESS diagnostics  
- E. Hybrid \(f\in\{0.25,0.5,0.75\}\) full confirmatory — see Table 4; reports in `hybrid_seq_h1/*_allf_report.txt`  
- F. Phase-2 mlp / CausE / BLOB — see §5.6 and `PHASE2_CAUSE_BLOB_ADDENDUM.md`  
- G. SoftAND DiD vs raw \(D\) ladders; capacity panel (planned figs: `fig_softand_did`, `fig_capacity_panel`)

---

## Title candidates (pick one)

1. *Decision Regret of Logged Likelihood vs Doubly Robust Learning: An Oracle Phase Diagram*  
2. *Logged NLL vs DR under Controlled Click-Model Misspecification: DiD and a SoftAND Phase Diagram*  
3. *When Does Value Optimization Beat Likelihood? A Difference-in-Differences Phase Diagram for Recommenders*
