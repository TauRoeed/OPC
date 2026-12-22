# Conference-entry review notes (multi-model)

**Target:** AISTATS / ICML / RecSys · Sources: `REPORT_smallN_ess_bias_infinity`, `PAPER_DRAFT` §5.5, `FULL_RESULTS_CTR`  
**Updated:** 2026-12-08 (Asia/Jerusalem)

---

## GPT 5.6 ([GPT review](bc-d53b61c8-b453-5dc7-99d7-452cd72ed2fd)) — done

**Venue:** RecSys best; AISTATS if reframed statistically; ICML weak (low novelty).  
**Claim strength:** Ranking depends on \(N\), residual structure, capacity — **not** “hybrid default” or “asymptotic DR.”  
**Score: 4/10** first submission draft.

### Strengths
1. Clean \(R^\star\) DiD \(+1.53\) \([+0.97,+2.09]\), 10/10 seeds.
2. Strong protocol discipline (locked residual, CRN, matched capacity, NC).
3. Reports nulls (SoftAND@0.5) and free-HPO artifact correction.
4. Capacity result: mlp flips SoftAND γ=2 @100k to clear NLL.
5. Hybrid absolute CTR interesting in practice.

### Weaknesses / rejection risks
1. **Factual overclaim:** §5.5 “γ=2 \(D\) stays non-negative” is false — clear NLL at 50k (\(D=-0.56\)); pattern is **U-shaped / re-entrant**, OPC again at 400k.
2. Small-\(N\) OPC also at γ=0 → not purely a misspecification result.
3. External validity: simulator truth, not real recsys environments.
4. Hybrid regret analysis is in-sample / post hoc.
5. Mechanism thin; NLL→DR needs stronger schedule baselines.

### Rewrite priorities
- Abstract: keep \(R^\star\) DiD + phase-diagram sentence; drop mega-claims.
- Intro: distinguish small-\(N\) (even γ=0), confirmatory DiD, strong-γ linear re-entry, capacity reversal.
- Figures: setup schematic; label U-shape; don’t connect locked↔free HPO as one curve; fix clipped bias title.
- Spine: \(R^\star\) confirmatory + SoftAND as qualification — not two papers.

### Missing experiments reviewers will demand
Capacity×\(N\)×γ factorial; matched free HPO on key ladder; interaction tests; held-out decision rules; hybrid controls; multi-ds SoftAND crossover; mechanism metrics; baselines on cells that support recommendations.

---

## Gemini 4 neon ([Gemini review](bc-49faaf74-ca9f-57aa-8d10-555c7bdd5a40)) — done

**Venue:** RecSys (Evaluation/Methodology) or TMLR after fixes; not ICML/AISTATS yet. Workshop CONSEQUENCES if submitting soon.  
**Score: 4/10** now; **6.5–7.5** ceiling after MLP+baselines+mechanism.  
**Verdict:** Not submission-ready — two disconnected drafts + capacity/baseline/sim-to-real gaps.

### Extra points beyond GPT
- Hybrid ≫ pure linear DR (~+3 pp @400k γ=2) may signal **DR under-optimization**, not only statistical interpolation — diagnose.
- `nll_dr` −3–4 pp crash: DR-LB selection variance is a credibility risk.
- Thumb rules conditioned on **unobservable** γ / \(N^\star\) / exact greedy \(D\) — not deployable as written.
- Regret table overweighting γ=100 cells is misleading.
- Bias figure: cropped title; all50 kept=0.50 vs solos 0.85 is **not** matched across bars (label carefully).
- Infinity figure: don’t imply continuous ladder across HPO protocols.
- Missing baselines: IPS-BCE, joint NLL+λ·DR, KL/CRM (codebase already has some).
- Promote “try capacity before switching objective” as a rule, not a buried caveat.
- Abstract rewrite (Gemini): phase diagram + DiD hygiene + hybrid schedule + ESS/oracle caveats (~139 words) — good spine.

### Priority experiments (Gemini)
1. Hybrid+OPC+NLL × mlp64/256 through ≥400k on SoftAND/R\* γ=2.  
2. IPS-BCE / joint / KL-CRM baselines.  
3. Mechanism: γ=0 small-\(N\) OPC; U-shape; Hybrid≫DR; nll_dr collapse.  
4. One realistic propensity / real logged-bandit or top-K stress.

---

## Claude Opus 5.5 ([Claude review](bc-b0020052-84f1-5132-9cd7-1ad6770e1d9b)) — done

**Score: 4/10** now; **6–7** for AISTATS after rewrite + key ablations.  
**Thesis (Claude):** Phase diagram of NLL vs DR over \((N,\gamma)\) as recommender ETO↔IEO; hybrid tracks the better arm — **not** “misspecification discovers DR.”

### Code-level red flags Claude verified
1. Scaling/MLP/infinity all use `--bias-configs high` → \(\gamma=0\) is **not** clean well-spec (biased features + covariate shift).
2. DR has extra sklearn \(\hat q\) on `[x,a,x*a]` — “matched capacity” is **policy-head only**.
3. Val fixed at 20k for all \(N\) (at 6.25k, val ≫ train); seeds 300–309 reused across many roles.

### Narrative conflict to resolve
- Draft: SoftAND “null until γ=100”; report: “persistent gap at γ=2” — both true only if you specify **which \(N\)** (null @100k, OPC from 400k).
- Prefer **one** paper: scaling/phase-diagram spine; fixed-\(N\) DiD as a slice.

### Highest-leverage adds
1. Oracle lines \(V^\star\), \(V^\star_{\mathrm{class}}\), \(V_{\mathrm{KL}}\) (kills fake asymptotics).  
2. `bias=none` clean-feature controls.  
3. \(\hat q\) ablations: DM-only; DR with NLL-as-\(\hat q\); oracle selection.  
4. MLP ladders to ≥1.6M at γ=2.  
5. ~1 page ETO/IEO theory + Related Work (cite Elmachtoub, Hu–Kallus–Mao, etc. up front).

### Other cuts / reframes
Drop/move: Phase-0a machinery, γ=100 headline, CausE/BLOB level claims, M2 as main text, hybrid-pack max-over-variants.  
Hybrid ≫ OPC: treat as warm-start/optimization, not only statistics.  
Thumb rules: SoftThresh mild-γ mega-\(N\) clear OPC contradicts “mild→NLL” — frame as **second crossover** \(N^{\star\star}\).  
Noise ranking unstable across kept levels; claim “group largest” + inverted-U in severity.

## Grok 4.7 ([Grok review](bc-cbab9115-ac42-52cb-b903-5d18a9307723)) — done

**Score: 4/10** now; ~**6** if rewritten around DiD(\(N\)) + incomplete capacity.  
**Hardest claim discipline** of the four.

### Killer objections (Grok)
1. **Small-\(N\) OPC is the γ=0 curve.** SoftAND \(D(N)\) at γ=0 and γ=0.5 overlay through 100k; DiD\(D(0.5)-D(0)\approx 0\). Thumb rule “mild γ → crossover” is false — report dropped DiD and read raw \(D\). What grows with \(N\) is \(D(2)-D(0)\).
2. SoftAND/SoftThresh are **orthogonalized residual constructions** → linear gap under large γ is near-by-design stress test, weak industrial model. Ladder is **U-shaped**, not “persistent”; free SoftThresh mild-γ mega-\(N\) clear OPC contradicts mild→NLL rule.
3. External validity: known \(\pi_0\), oracle greedy CTR, frozen BPR — answers restricted-class value, not practitioner selection with estimated DR. Don’t export \(N^\star\).
4. SoftAND MLP slice: NLL leads **and hybrid loses** at 100k; mechanism unmeasured (φ-absorption vs DR-worse-in-larger-class). Unused **\(R^\star\) mlp256 through 400k** still non-negative — report overclaims SoftAND cell.
5. Hybrid = epoch warm-start, not new estimator; regret table in-sample + γ=100 dominated.
6. Novelty: DR consistency under misspec is known; **new piece is the dial + SoftAND null at moderate γ** (large proj gap, null learner DiD).

### Salvage (Grok)
Lead with: (i) γ∈{0,0.5} sign-flip in \(N\) with DiD≈0; (ii) γ=2 re-entrant \(D(2)-D(0)\) growth under free HPO. Demote SoftAND/ST to named stress tests; capacity incomplete; hybrid = linear-class schedule with negative MLP result. Title ideas: *Decision Regret of Logged Likelihood…* / *Oracle Phase Diagram for DR vs NLL*.

### Figure 1 (Grok)
Left: SoftAND bias=high, γ∈{0,0.5,2} \(D\) vs \(\log_2 N\) with free mega-\(N\) as disconnected markers — shows 0≈0.5 overlay + U-shape.  
Right: γ=2 linear + SoftAND MLP (stop@100k, shade beyond) + \(R^\star\) mlp256 to 400k.

---

## Consensus (4/4 models · all **4/10**)

| Theme | GPT | Gemini | Claude | Grok |
|---|---|---|---|---|
| Overclaim / U-shape | ✓ | ✓ | ✓ | ✓ |
| Small-\(N\) also at γ=0 | ✓ | | ✓ | ✓✓ DiD≈0 |
| Two drafts → one spine | ✓ | ✓ | ✓ | ✓ |
| Hybrid ≠ default estimator | ✓ | ✓ warm-start | ✓ | ✓ + MLP counterex. |
| Capacity incomplete | ✓ | ✓ | ✓ to 1.6M | ✓ + use \(R^\star\) MLP |
| Sim / known \(\pi_0\) | ✓ | ✓ | ✓ | ✓ |
| ETO/IEO / decision-aware cite | | | ✓✓ | ✓ |
| Clean bias + \(\hat q\) ablations | | | ✓✓ | |
| Oracle \(V^\star/V_{\mathrm{class}}/V_{\mathrm{KL}}\) | | | ✓✓ | |
| SoftAND null = insight | | | | ✓✓ |

**Venue consensus:** RecSys (Eval/Methods) or TMLR after rewrite; AISTATS only with DiD/phase-diagram + theory; ICML unlikely (novelty).

### One conference thesis (merge)
> In a restricted score class, logged NLL vs DR is a sample-size / capacity race. Report DiD(\(N,\gamma\)) (nets out γ=0), map the re-entrant linear gap under strong orthogonal residuals, show capacity can flip the SoftAND cell toward NLL, and treat NLL→DR warm-start as a linear-class schedule — not an asymptotic misspecification theorem.

### Immediate fix list
1. ~~Correct γ=2 “always \(D\ge 0\)”~~ → re-entrant (**done**).
2. Restore **DiD vs raw \(D\)** in report: show γ=0 overlay; attribute small-\(N\) OPC under bias=high, not mild γ.
3. One spine: \(R^\star\) confirmatory DiD + SoftAND null + scaling as qualification; phone report = lab note.
4. Downgrade asymptotics / thumb rules / hybrid-default / “persistent gap”.
5. Fig plan: Grok Fig.1 (γ∈{0,0.5,2} + capacity right panel); don’t join locked/free HPO; label bias kept.
6. Disclose: bias=high on all scaling; \(\hat q\) unmatched; val fixed 20k.
7. Queue experiments (priority order):  
   (a) `bias=none` SoftAND ladder;  
   (b) oracle \(V^\star,V^\star_{\mathrm{class}},V_{\mathrm{KL}}\);  
   (c) \(\hat q\) ablations (DM-only, NLL-as-\(\hat q\));  
   (d) SoftAND MLP+hybrid ≥400k–1.6M + plot existing \(R^\star\) mlp256;  
   (e) joint NLL+λ·DR / IPS-BCE matched budget.

---

# Round 2 (post bias=none / DM / mlp64 kills · 2026-12-08)

**Locked kills:** DiD(high−none)<0; DM≈OPC under bias=none γ=0; B(0)≈+0.16pt; mlp64 SoftAND γ=2 D→−4.2 @400k; SoftAND-geometry spine **NO-GO**.

## GPT 5.6 ([GPT r2](bc-65442d18-c683-5cb4-92b6-208f67895d00)) — done

**Venue:** Reject — workshop only after major rewrite.  
**Score: 3/10.** One credible \(R^\star\) DiD remains; new controls destroy SoftAND mechanism and expose estimator-stack + capacity confounds.

### Strengths
1. Pre-registered \(R^\star\) DiD clean (+1.53 pp, 10/10).
2. Protocol discipline (locked contrasts, CRN, CIs).
3. Reports nulls / reversals / HPO artifacts.
4. MLP negative: NLL lead grows to 4.2 pp @400k.
5. Correctly stopped failed SoftAND novelty chase.

### Rejection risks
1. Clean-feature experiment kills attribution (OPC +10.3 none vs +1.6 high).
2. DM≈OPC + B(0)≈0.16 fatal to small-N DR/misspec story.
3. Not estimator-matched (extra sklearn \(\hat q\)).
4. Capacity reverses SoftAND γ=2 toward NLL through 400k.
5. Sole positive rests on one handcrafted \(R^\star\) residual.
6. Novelty thin once SoftAND geometry dies.
7. Weak external validity (known π₀, oracle greedy, synthetic).
8. Hybrid / phase-diagram material distracting.

### Rewrite spine (GPT)
> Restricted score-class DR advantages can arise from reward-model assistance and insufficient NLL capacity; pre-registered \(R^\star\) gives a positive DiD, but clean SoftAND + MLP show raw small-N gaps / residual magnitude do not establish a general DR advantage.

Structure: (1) \(R^\star\) DiD sole positive; (2) SoftAND as falsification; (3) DM decomposition; (4) capacity reversal rule; (5) hybrid/mega-N/ESS → appendix or cut.

### Must-do
Replicate \(R^\star\) under clean features + true ortho/unit-SD; decompose NLL/DM/DR/matched-\(\hat q\)/oracle-\(\hat q\); powered linear/mlp \(R^\star\); equalize HPO/val/capacity; independent ds or logged-bandit.

### Agrees NO-GO?
**Yes** — opposite-signed high-vs-clean DiD + DM≈OPC with near-zero B(0) refute SoftAND residual-geometry; MLP NLL lead reinforces.

## Gemini 4 neon ([Gemini r2](bc-57d9e089-6694-50f2-94f1-ff16f61b36fa)) — done

**Venue:** Reject ICML/AISTATS/RecSys main; workshop near-term, or TMLR / RecSys Eval after rewrite.  
**Score: 3/10.** Kill tests demolished SoftAND-null novelty and linear OPC-vs-NLL stack credibility.

### Strengths
1. Honest self-killing ablations (bias=none, DM, mlp64→400k).
2. Clean pre-registered \(R^\star\) DiD (+1.53; Phase-2 CausE-mlp +2.32).
3. Decisive SoftAND capacity reversal (D→−4.24 @400k; NLL beats hybrids).
4. Eval hygiene (locked↔free HPO, nll_dr crash, ESS veto failure, DiD vs raw D).
5. Repro discipline + transparent negatives (kuai abort; OPC-mlp trails BLOB level).

### Rejection risks (new kills first)
1. Unmatched \(\hat q\)/DM stack: clean γ=0 gives OPC +10.3 vs NLL; DM≈OPC every N → unfair horse race.
2. DiD(high−none)<0 destroys prior “bias=high explains small-N OPC” story.
3. mlp64 D→−4.24 strawmans linear SoftAND narrative.
4. No novel principle left post-NO-GO (ETO/IEO / Lan et al. already cover).
5. Draft still sells SoftAND-null + v1/v2 loudness confound + stale “in flight” text.
6. Internally contradictory manuscript (Abstract vs late NO-GO bullet).
7. External validity / missing IPS-BCE & joint NLL+λDR.
8. Surviving \(R^\star\) capacity underpowered (mlp256 n=5).

### Rewrite spine (Gemini)
Tight **Eval/Methodology** paper: (1) stack-confound hygiene + DiD/CRN/DM kills; (2) confirmatory \(R^\star\) DiD; (3) capacity dominance → audit capacity before switching to DR; warm-start = linear heuristic only. Cut SoftAND-null, regret table, non-replicating U-shape claim, same-γ R*(v1) vs SoftAND(v2).

### Must-do
Deconfound bias=none γ=0 (+ matched \(\hat q\)/NLL) and prove \(R^\star\) survives; symmetrize \(R^\star\) mlp64/256 n=10 + MLP-\(\hat q\); \(R^\star\) under bias=none / rstar_v2; IPS-BCE + joint NLL+λDR on primary cell.

### Agrees NO-GO?
**Yes — unequivocally** (amplitude confound; DM≈OPC in clean world; mlp64 kills practical SoftAND stakes).

## Claude Opus 5.5 ([Claude r2](bc-f7e2f485-cbe3-590c-b180-99c830b11904)) — done

**Venue:** Workshop now (CONSEQUENCES/REVEAL); TMLR only if must-dos pass; reject AISTATS/ICML.  
**Score: 3/10** (down from 4). Main comparison is under-trained SGD-NLL vs arms on converged sklearn \(\hat q\), not ETO vs IEO.

### Strengths
1. Honest self-falsification (bias=none, DM, NO-GO).
2. \(R^\star\) DiD real at measured cell (+1.53); DR−DM residue ~+1.16 as only DR-specific hint.
3. Clean design (CRN, disjoint seeds, oracle CTR).
4. Strong-γ SoftAND holds across feature regimes (clean +3.07 @400k).
5. Capacity reversal clean (−2.8→−4.2); “try capacity first.”

### Rejection risks (new kills first)
1. NLL not valid ETO baseline: clean B(0)≈0.16 but DM−NLL ≈9.4 pp @6.25k — Adam epoch budget vs L-BFGS \(\hat q\).
2. DiD parallel trends violated: D(0) swings ~2.8 pp across bias; high−none DiD −7…−9 pp.
3. Almost nothing left DR-specific (DM≈OPC under clean).
4. Text still sells SoftAND-null / stale “in flight” / contradicted §3 takeaway.
5. “Re-entrant U-shape” over-read (one marginal 50k cell).
6. Capacity asymmetric (linear \(\hat q\) under MLP-DR).
7. Hybrid fails clean well-spec gate; both pure arms optimization-limited.
8. Fixed 20k val + known π₀ + geometry novelty dead → workshop-level.

### Rewrite spine (Claude)
**Audit thesis:** NLL vs DR dominated by nuisances (optimizer budget, \(\hat q\), bias, capacity, selection). Report four arms: SGD-NLL, converged ETO (greedy on MLE \(\hat q\)/DM), DR, hybrid. DiD over residual dial validated across nuisance configs. Title idea: *Is Your Likelihood Baseline Converged?*

### Must-do
Converged ETO + fixed-step/L-BFGS NLL; \(R^\star\) DiD under bias=none with DM + converged-ETO + CIs on DR−DM; val∝N; capacity with matched mlp \(\hat q\) / DM-mlp; multiplicity / drop “re-entrant” unless replicated.

### Agrees NO-GO?
**Yes, and it should go further** — SoftAND geometry dead; treat surviving \(R^\star\) as **conditional GO** pending must-dos 1–2 (else pure audit note).

## Grok 4.7 ([Grok r2](bc-1c3d7434-7895-5739-8f56-eebd69d7c783)) — done

**Venue:** Reject AISTATS/ICML/RecSys main **and** TMLR for this claim; workshop negative note after rewrite.  
**Score: 3/10.** \(R^\star\) measurement real; SoftAND hook dead; abstract still sells the dead hook.

### Strengths
1. Confirmatory \(R^\star\) DiD clean (+1.53, 10/10, NC1 +0.20).
2. Same cell not pure DM (OPC−DM ≈ +0.82 @ γ=0.5).
3. Protocol hygiene + actually ran kill tests.
4. SoftAND mlp64 monotone reversal to D=−4.24 @400k; hybrid loses to NLL.
5. §5.5 states NO-GO in plain language.

### Rejection risks
1. Small-N OPC is \(\hat q\) artifact (DM≈OPC; B(0)≈0.16 vs +10.3 finite gap).
2. DiD(high−none)<0 — confound story backwards; strike lab-note §3.
3. Mild γ still null under clean features; γ=0 never flips through 400k.
4. SoftAND-null novelty dead (loud-vs-quiet + DM kills).
5. Manuscript contradicts itself (Abstract still sells SoftAND-null).
6. Replacement “\(R^\star\)+capacity” spine is next overclaim (raw D(0.5) CI covers 0; unreplicated under bias=none).
7. Capacity qualification = expected ETO direction; linear \(\hat q\) under MLP-DR.
8. External validity / leftover phase-diagram not a paper.

### Rewrite spine (Grok)
**One negative claim:** finite-sample DR−NLL gap ≠ class misspec evidence; under clean features +10 pp @6.25k while B(0)=+0.16; DM matches/beats DR; mlp64 turns strong-residual gap into growing NLL lead (−4.2 @400k). Four blocks only: design; bias=none OPC/DM/NLL + B(0) line; mlp64 panel; scoped \(R^\star\) DiD paragraph (not title). Title idea: *A small-sample DR win that was the direct method*.

### Must-do (3 cells then write)
SoftAND γ=2 bias=none + DM @100k/400k; \(R^\star\) @100k γ∈{0,0.5} bias=none + DM (+ true v2); rewrite Abstract/§§1,3,11 to match §5.5. **Do not** reopen geometry ladders.

### Agrees NO-GO?
**Yes** on SoftAND geometry. **No** on “keep \(R^\star\) DiD + capacity as conference spine” — capacity is a negative control; \(R^\star\) unreplicated under the kill that killed SoftAND.

---

## Round-2 consensus (4/4 · all **3/10**)

| Theme | GPT | Gemini | Claude | Grok |
|---|---|---|---|---|
| SoftAND-geometry NO-GO | ✓✓ | ✓✓ | ✓✓ (+go further) | ✓✓ |
| DM≈OPC / \(\hat q\) artifact | ✓✓ | ✓✓ | ✓✓ (NLL not converged ETO) | ✓✓ |
| DiD(high−none)<0 kills bias story | ✓ | ✓✓ | ✓ (parallel trends) | ✓✓ |
| mlp64 D→−4.2 capacity kill | ✓ | ✓✓ | ✓ | ✓ |
| Agree SoftAND NO-GO | Yes | Yes | Yes | Yes |
| Keep \(R^\star\) as primary spine? | Conditional (must-dos) | Conditional (must-dos) | **Conditional GO** | **No** — scoped paragraph only |
| Venue | Reject / workshop | Reject main; TMLR after rewrite | Workshop; TMLR if must-dos | Workshop negative only (TMLR closed for this claim) |

**Score consensus:** **3/10** (was 4/10 in round 1).

**Venue consensus:** Not AISTATS/ICML/RecSys main. Workshop negative / eval note now. TMLR only if stack-deconfounded and \(R^\star\) survives bias=none + converged-ETO/DM (Grok says even that is too much for TMLR under current claim).

### One thesis after kills
> In this stack, finite-sample OPC−NLL gaps are dominated by nuisance asymmetry (converged sklearn \(\hat q\)/DM vs under-budgeted SGD-NLL), not SoftAND residual geometry. A pre-registered \(R^\star\) paired DiD remains a real but fragile positive cell; capacity can reverse strong-residual linear gaps toward NLL. Do not claim SoftAND-null geometry or “bias=high explains small-N OPC.”

### Immediate actions (consensus)
1. **Rewrite Abstract / Intro / Conclusion / lab-note §§1,3,11** to match the NO-GO (stop selling SoftAND-null).
2. **Lead with audit / \(\hat q\)-DM decomposition**, not SoftAND phase diagram.
3. **Strike** “small-N OPC is bias=high”; show DiD(high−none)<0.
4. **Must-do before any non-workshop submit:** matched/converged NLL vs DM vs DR on clean γ=0; \(R^\star\) under bias=none with DM (+ CI on DR−DM); val∝N on the small-N cell; fix stale “in flight” text.
5. **Optional only:** SoftAND γ=2 bias=none + DM; true rstar_v2; matched mlp \(\hat q\).
6. **Do not:** more SoftAND geometry ladders, mega-N, hybrid zoo, ESS, equal-γ v1-vs-v2 plots as novelty.

### Agent links
- [GPT r2](bc-65442d18-c683-5cb4-92b6-208f67895d00)
- [Claude r2](bc-f7e2f485-cbe3-590c-b180-99c830b11904)
- [Gemini r2](bc-57d9e089-6694-50f2-94f1-ff16f61b36fa)
- [Grok r2](bc-1c3d7434-7895-5739-8f56-eebd69d7c783)
