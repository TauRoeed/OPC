# NOTE — DM → DR → NLL: methods and locked results (full summary)

**Updated:** 2026-12-15 ~11:39 Asia/Jerusalem  
**Purpose:** Full scientific context without chat history — methods arc from Direct Method through Doubly Robust / OPC to structural NLL and hybrid NLL→DR, plus confirmatory numbers.  
**Writeup rules:** Wakefulness / likelihood-agent style (absolute greedy CTR %, paired DiD, 95% Student-$t$ CIs; clear-winner only when CI excludes 0; state what we do **not** claim). LOCKED protocol wins on conflict.  
**Source branches (read-only synthesis):**

| Branch | Tip sha (as of this note) | Role |
|---|---|---|
| `cursor/agent-handoff-2026-12-01` | `08f7187` | Handoff brief, `PROTOCOL_LOCKED`, Misspec-DR-v1 `REPORT`, scaling notes, Kuai P1 |
| `cursor/fair-linear-mlp64-efa2` | `683cbc4` | Hybrid-by-cell when-to-use + fair `linear+mlp@64` capacity π |
| `pdf` | (mirror) | Phone PDFs of companion notes |

**Lineage:** Wakefulness maintenance agent `bc-cbe8ff50-f8ed-4bcd-b39a-5ea61c92a4bb` (transcript not readable here; principles recovered from `handoff/AGENT_CONTINUATION_BRIEF.md`).  
**Phone PDF:** `NOTE_dm_dr_then_nll_full_summary.{tex,pdf}` (geometry `paperwidth=5.8in,paperheight=10in,margin=0.35in`). Mirror to branch `pdf` via worktree when convenient.

**Read companions:** `WALKTHROUGH.md` · `MISSPEC_FRAMING.md` · `PROTOCOL_LOCKED.md` · `REPORT.md` · `NOTE_scaling_conclusions.md` · `hybrid_by_cell/REPORT.md` · `capacity_fair_pi/REPORT.md` · `handoff/AGENT_CONTINUATION_BRIEF.md`

---

## 0. One-paragraph project state

We study **offline policy learning under controlled mean-function misspecification**. A residual dial $\gamma$ adds structured noise $\phi$ on top of a bilinear click truth; the logger temperature is frozen at $\gamma{=}0$; learners never see $\phi$ as a feature. Inside a locked score class $\mathcal{F}$ (identifying arm = linear `GlobalLinearCorrection`; fair production head = matched `linear+mlp` @ width 64), we train **DM**, **OPC/raw DR**, **NLL**, selection hybrids (`nll_dr`, `dm/dr`), and sequential **hybrid NLL→DR** (`hybrid_seq_f0.5`). Primary score = **exact-greedy CTR %** under true $q_\gamma$. The identifying contrast is how the method gap moves with $\gamma$ (DiD), not “is there confounding.” Catalog-geometry / mlsize paths are abandoned.

---

## 1. World (what the methods act on)

Truth logit (residual dial):

$$
\ell_\gamma(u,a)=\alpha\langle x_u,a_a\rangle+b'(\gamma)+\gamma\alpha\phi(u,a),\qquad
q_\gamma=\sigma(\ell_\gamma).
$$

- Clean BPR embeddings; optional representation bias → learner/logger vectors.  
- Logger $\pi_0$ sharpened and **frozen** at $\gamma=0$; propensity exact.  
- Clicks $r\sim\mathrm{Bernoulli}(q_\gamma)$; CRN across $\gamma$.  
- $\gamma=0$ is **not** fully well-specified for the learner (biased embeddings): prefer “baseline = representation mismatch only.”  
- Families (R*, SoftAND*, SoftThresh) change **geometry of $\phi$ only**. Nominal $\gamma$ is not comparable across families without $\Delta_{\mathrm{proj}}$ / realized-scale diagnostics.

**Locked Misspec-DR-v1 cell (ml confirmatory):** R*=rstar ($s{=}1,m{=}4,\psi{=}\tanh$), $\gamma^\*=0.5$, feature cell = combined-high, $n{=}100\mathrm{k}$, 20 Optuna trials, raw DR primary. Seeds: confirm 300–309.

Code hot path: `utils/representation_bias.py::build_world`, `utils/residual_env.py`.

---

## 2. Methods arc — DM → DR → NLL → hybrid

Same policy score class $\mathcal{F}$ within a cell. Separately, DR uses a cross-fitted reward model $\hat q$ as a **nuisance**.

### 2.1 DM — Direct Method

$$
\hat V_{\mathrm{DM}}(\pi)=\mathbb{E}_n\Big[\sum_a \hat q(u,a)\,\pi(a\mid u)\Big].
$$

**In words:** under the fitted reward model, what CTR would this policy earn? No IPS correction.  
**Phase-1 role:** ablation arm **DM / DR** = train with plug-in $\pi\cdot\hat q$, select by DR-LB. Kill criterion: if OPC’s win over NLL collapses to “just DM,” the DR story fails.

### 2.2 DR / OPC — Doubly Robust value surrogate

Importance weight $w=\pi_\theta(a_{\mathrm{logged}}\mid u)/\pi_0(a_{\mathrm{logged}}\mid u)$.

$$
\widehat V_{\mathrm{DR}}(u;\theta)
=
\underbrace{\sum_a \hat q(u,a)\,\pi_\theta(a\mid u)}_{\text{DM}}
+
\underbrace{w\big(r-\hat q(u,a_{\mathrm{logged}})\big)}_{\text{IPS correction}}.
$$

Train minimizes $-\widehat V$ (ascend estimated value). Study lock: **raw** train weights, direct gradients, select by **DR lower bound** with clipped weights (`clip:10`).

**In words:** DM estimate plus an importance-weighted residual. With simulator-true $\pi_0$, consistency holds if $\hat q$ is right *or* (already) propensities are right — double robustness. Primary story is still **DR vs NLL under class stress**, not “DR fixes confounding.”

Code: `models/custom_losses.py` (`DRPolicyLoss`, `dr_sndr_surrogate`). Grid: `--policy-losses dr --opc-gradient direct --train-weights none --select-weights clip:10`.

### 2.3 NLL — logged Bernoulli likelihood

$$
L_{\mathrm{NLL}}(\theta)=\mathrm{BCEWithLogits}\big(z_\theta(u,a_{\mathrm{logged}}),\,r\big).
$$

No importance weights, no $\hat q$. Select by **validation NLL**.  
Under class misspec, NLL’s population target is roughly a **KL / likelihood projection** of $q^\star$ onto $\mathcal{F}$ — not necessarily the best ranking for value.

Arm **NLL / DR** (`nll_dr`): NLL train + DR-LB select only (selection hybrid; kill: win vanishes under NLL→DR selection).

### 2.4 Hybrid sequential — NLL then DR

**Not** a mixed loss $\lambda L_{\mathrm{NLL}}+(1-\lambda)L_{\mathrm{DR}}$. Schedule with fraction $f$:

$$
E_{\mathrm{NLL}}=\mathrm{round}(f\cdot E),\qquad E_{\mathrm{DR}}=E-E_{\mathrm{NLL}}.
$$

1. Train NLL for $E_{\mathrm{NLL}}$ epochs (learn click bias).  
2. **Freeze** click bias.  
3. Continue with raw DR for $E_{\mathrm{DR}}$ epochs (same Adam).  
4. Select by DR-LB.

Locked working arm: **`hybrid_seq_f0.5`** (also `f0.25`, `f0.75`, `hybrid_seq_adapt`). Code: `training/training_utils.py::train_hybrid_seq`.

### 2.5 Phase-1 arm table (protocol)

| Arm | Train | Select |
|---|---|---|
| OPC / DR | raw DR, cross-fit $\hat q$ | DR-LB |
| NLL / NLL | logged logistic NLL | val NLL |
| NLL / DR | NLL | DR-LB |
| DM / DR | plug-in $\pi\cdot\hat q$ | DR-LB |

**Primary estimand:**

$$
D(\gamma)=V(\mathrm{OPC/DR})-V(\mathrm{NLL/NLL}),\qquad
\mathrm{DiD}=D(\gamma^\*)-D(0)
$$

(exact greedy CTR, paired over confirmatory seeds). SEOI = 0.5 CTR pt. Clear winner: 95% $t$ CI excludes 0.

### 2.6 Fair capacity head (post-identifying)

Identifying arm stays **linear**. Fair matched production head: **`linear+mlp` hidden 64** for NLL, OPC, and `hybrid_seq_f0.5` together. Width 256 is sensitivity only (γ=0 hybrid cost worsens). Do not use old `--policy-transform mlp` (LN+dropout) or mismatched capacity across methods. Source: `capacity_fair_pi/REPORT.md` on `cursor/fair-linear-mlp64-efa2`.

---

## 3. Scientific results (T0–T7 style)

All CTR numbers below are **exact-greedy %** unless noted. Contrasts in percentage points.

### T0 — lock

- Protocol: `misspec-DR-v1` (`PROTOCOL_LOCKED.md` §9).  
- Residual: rstar; $\gamma^\*=0.5$ (ml); feature cell combined-high; $n{=}100\mathrm{k}$; 20 trials; raw DR.  
- Confirmatory seeds 300–309 (ml).

### T1 — mechanism (qualitative)

Phase-0a targets widening $\Delta_{\mathrm{proj}}=$ value oracle − likelihood oracle (not “% of true_best−logger”). Residual helps absolute OPC: linear 16.99→18.42 (+1.43); mlp 17.54→19.55 (+2.01) as $\gamma$ rises in the locked cell — pattern matches rising $\Delta_{\mathrm{proj}}$.

### T2 / T4 — Misspec-DR-v1 primary go (ml, seeds 300–309)

Source: `REPORT.md`.

| Check | Result |
|---|---|
| Phase-1 DiD $D(\gamma^\*)-D(0)$, $D=\mathrm{OPC}-\mathrm{NLL}$ | **+1.53 pt**, CI [+0.97, +2.09], **10/10** |
| point ≥ 0.5 / CI LB > 0 / signs ≥7/10 | pass / pass / pass |
| NC1 DiD $\|·\|≤0.3$ | **+0.20**, CI [−0.08, +0.49] → pass |
| Kill: DR≈DM | **no** (OPC−DM DiD ≈ **+1.17**) |
| Kill: win vanishes under NLL→DR | **no** (OPC−NLL/DR ~ **+3 pt**) |

Phase-1 mean $D$: γ0 **−1.07**, γ0.25 **−0.70**, γ\* **+0.46**.

### T3 — arm means (Phase 1, greedy CTR %)

| γ | OPC | NLL | DM | NLL/DR |
|---|---:|---:|---:|---:|
| 0 | 16.99 | 18.06 | 17.34 | 14.10 |
| 0.25 | 17.26 | 17.96 | 17.56 | 13.96 |
| 0.5 | 18.42 | 17.96 | 17.61 | 14.57 |

**Reading:** At γ=0, NLL leads OPC (~1 pt). At γ\*=0.5, OPC overtakes NLL in level and clears DiD. DM sits between; NLL/DR selection collapses badly — selection-only hybrid is **not** a substitute for sequential DR training.

### T5 — weights / ESS (scaling companion)

Under strong misspec (linear γ=2 @400k), clipped ESS/$N$ ~0.3% while $D$ stays clearly positive — **ESS collapse does not track the sign of $D$**. Detail ladders: `NOTE_ess_opc_usability.*`.

### T6 — failures / collapses

- ITT = logger on trial failure; never silent drop (protocol).  
- Anime CausE Phase-0b collapse blocked anime from Misspec-DR-v1 primary scope.  
- Catalog amp / mlsize / damp / head-match: **abandoned** (`NOTE_mlsize_was_wrong_path.md`).

### T7 — Phase-2 mlp matched + refs

$D=$ OPC-mlp64 − CausE-cap-C-mlp64 (same `linear+mlp` / hidden 64):

| γ | Mean D |
|---|---:|
| 0 | −1.46 |
| 0.25 | −0.87 |
| 0.5 | **+0.87** |

**DiD = +2.32 pt**, CI [+1.11, +3.54], **9/10**.  
Absolutes at γ\*: OPC-mlp 19.55%, CausE-cap-C-mlp 18.68%, CausE-cap-C-linear 19.04%, BLOB-l10-nq **20.09%**.  
Refs DiD (OPC-mlp − ref): vs CausE-linear **+1.86** [+1.01,+2.71] 10/10; vs BLOB **+1.20** [+0.54,+1.85] 8/10 (OPC still trails BLOB in **level**).

Selection note: CausE NLL selection leaves ~1.3 pt on the table at γ\* vs OPC’s ~0.2 — the **level** flip is partly selection; the **DiD** is not. Best-of-20 Phase-2 DiD still +1.07 (≥ SEOI).

**Lean blob-class** (`policy_transform=blob`, not published ELBO), seeds 300–304:

| γ | OPC (blob) | NLL (blob) | D |
|---|---:|---:|---:|
| 0 | 16.14 | 17.11 | −0.97 |
| 0.5 | 17.40 | 17.06 | +0.34 |

DiD **+1.31** [+0.12,+2.49] 4/5 — pattern matches Phase-1 linear; published BLOB’s ~20% level is not “the class under DR/NLL.”

**Sensitivities:** harmonic:0.1 DiD +1.84 [+0.42,+3.25] 5/5; IPS ($\hat q{=}0$) loses; Phase-3 `logger_greedy_share=0.95` DiD **+2.45** [+1.86,+3.05] 10/10.

---

## 4. Hybrid / NLL — when to start, when to switch, when to use

### 4.1 Why start with likelihood?

At γ≈0 (bilinear / mild residual relative to $\mathcal{F}$), pure NLL wins or ties: likelihood matches the world; OPC/DR often trails ~0.5–1+ pt. NLL learns click bias; hybrid freezes that bias before DR. Framing: `MISSPEC_FRAMING.md` — **class / mean-function misspec vs locked $\mathcal{F}$**, not confounding; vocabulary: score-/policy-class misspec for $\mathcal{F}$, nuisance misspec for $\hat q$.

### 4.2 When to switch

Locked schedule: **`hybrid_seq_f0.5`** (half epochs NLL → half DR; select DR-LB). Also `hybrid_seq_adapt`. Do not invent a shared loss scale via SoftAND-style mixing as the primary path.

### 4.3 When to use (hybrid-by-cell)

Source: `hybrid_by_cell/REPORT.md` / `when_to_use.json` (fair-linear branch).

Prefer **`hybrid_seq_f0.5` as default vs pure NLL** when residual misspec strength is unknown. Always-NLL summed regret ≫ always-hybrid: γ=0 costs typically ≤0.5–0.8 pt, while mid/extreme φ yields +0.5 to +6 pt H−NLL with CI LB>0 on most R* and extreme SoftAND/SoftThresh cells. Use pure NLL only with a strong prior of bilinear well-specification when squeezing last γ=0 points (e.g. kuairand full-catalog γ=0). **OPC−NLL ≥ 0.5** is a conservative “misspec is loud” flag but a **poor gate** for leaving hybrid — it misses mid-γ hybrid wins where OPC still trails NLL.

**Best regret rule:** `hybrid_unless_OPC_NLL_le_-1.0`  
- Sign agreement with H−NLL: 41  
- Summed regret (pt): always-NLL **74.65**, always-hybrid **3.52**, best-rule **2.95**  
- Clear hybrid wins (CI LB>0) caught: **26/28**

| Regime | Mean H−NLL | Cells with CI LB>0 |
|---|---:|---:|
| extreme | **+4.97** pt (5 cells) | 5/5 |
| mid | **+1.64** pt (30 cells) | 23/30 |
| well_spec | **−0.23** pt (13 cells) | 0/13 |

Selected clear cells (examples): SoftThresh γ=100 H−NLL **+6.90** [+5.85,+7.95] 40/40; R* γ=0.5 (ml) **+0.94** [+0.53,+1.35] 31/40; ml R* γ=0 H−NLL **−0.17** [−0.40,+0.06] (not clear).

### 4.4 Fair capacity (matched mlp64)

R* H−NLL DiD does **not** vanish under residual MLP@64 (0→0.5: **+0.99** [+0.02,+1.96] 8/10; 0→2: **+3.22** [+1.99,+4.45] 10/10). SoftThresh mid-γ under mlp64 can null (class-relative absorption) — expected, not dial failure. Under SoftThresh+mlp64, OPC−NLL DiD 0→0.5 can be **negative** (−1.55): do **not** promote OPC−NLL alone under expanded $\mathcal{F}$; keep hybrid as primary contrast. SoftAND* mlp64 capacity was queued separately (`run_capacity_softand_mlp64.sh`).

---

## 5. Multi-dataset headlines

### Kuai full catalog (n=20, seeds 310–329) — 2026-11-05 Asia/Jerusalem

Methods: OPC, NLL, hybrid_seq_f0.5, CausE-cap(c), BLOB-L10-nq (+ nll_dr in tables). Source: `kuai_full_p1_results/report.txt`.

| Dataset | Contrast | DiD | 95% CI | signs |
|---|---|---:|---|---:|
| **kuairec** | OPC−NLL | **+1.56** | [+0.92,+2.20] | 19/20 |
| kuairec | H−NLL | **+1.30** | [+0.72,+1.88] | 18/20 |
| **kuairand** | OPC−NLL | +0.17 | [−0.28,+0.62] | 11/20 (null) |
| kuairand | H−NLL | **+0.61** | [+0.12,+1.11] | 16/20 |

BLOB still wins absolute level on both. Phase-0a was NO-GO on full emb; numbers are confirmatory anyway.

### Anime / myket (full emb, n=20)

OPC DiD weak/null; hybrid clears H−NLL (anime **+0.50**, myket **+0.69**). See `misspec_results_summary.pdf` on handoff/`pdf` branches.

---

## 6. Scaling — $N^\star(\gamma)$ and capacity×N

Source: `NOTE_scaling_conclusions.md` (2026-12-01 Asia/Jerusalem). Primary $D=V_{\mathrm{OPC}}-V_{\mathrm{NLL}}$; clear = CI excludes 0; Phase-1 linear seeds 100–104 unless noted.

**Absolute** $V_{\mathrm{OPC}}$ rises with $N$; what flips is $D$.

Linear γ=2 (means):

| $N$ | $V_{\mathrm{OPC}}$ | $V_{\mathrm{NLL}}$ | $D$ [95% CI] | clear |
|---:|---:|---:|---|---|
| 25k | 16.76 | 13.43 | +3.33 [+1.00,+5.66] | OPC |
| 100k | 19.61 | 14.83 | +4.78 [+1.52,+8.04] | OPC |
| 400k | 20.96 | 15.41 | +5.55 [+1.94,+9.16] | OPC |

| World | $N^\star$ band |
|---|---|
| linear γ=0 | **(25k, 50k]** |
| linear γ=0.5 | **(100k, 200k]** |
| linear γ=2 | **none ≤400k** |

Capacity at γ=0.5: $N^\star$ linear ≈200k → **mlp64 ≈100k** → **mlp256 ≈50k**. At γ=2, mlp256 **compresses** OPC edge (+0.9 vs +5.6 @400k) but does not erase misspec. G2 PASS (no >2 pp hurt at γ=0 / 25k).

Oracle pin A3-0: $V_{\mathrm{lin,lik}}\approx\mathbf{19.9}$ (old ~13 stale). Do not free-fit asymptotes after peeking.

Status at handoff: Phase 0+1+capacity×N **done**; Scaling Phase 2a (seeds 300–309, R*+SoftThresh) was **running**; 800k/1.6M not started.

---

## 7. Framing / claims hygiene

| Say | Do not say |
|---|---|
| Class / mean-function misspec of locked $\mathcal{F}$ | Residual confounding / DR fixes confounding |
| Score-/policy-class misspec vs nuisance $\hat q$ misspec | One vague “model misspec” |
| DiD = method × γ interaction by design | Classical parallel-trends DiD |
| Nominal γ + $\Delta_{\mathrm{proj}}$ / realized scale | Cross-family claims on nominal γ alone |
| Reasonable matched two-tower residual MLP @64 | “We only studied linear” as production claim |
| SoftThresh mid-γ MLP null = absorption | Dial broken |
| Exact-greedy primary | Stochastic `policy_rewards` as deployment primary |

---

## 8. What we do **not** claim + hard don’ts

**Not claimed (protocol / REPORT):**

- DR fixes confounding ($\pi_0$ simulator-true).  
- Generalization beyond locked datasets / residual families.  
- OPC-mlp vs CausE-linear as primary evidence.  
- BLOB beaten in absolute level.  
- Realism of the residual (existence / mechanism result).  
- Universal $N^\star$ outside ML + frozen BPR $d{=}32$ + `clip:10`.  
- SoftAND mid-γ as Phase-1 scaling primary.

**Hard don’ts (handoff §8):**

- Don’t use mlsize / catalog amp / damp / head-match as primary path.  
- Don’t free-fit asymptotes after peeking; pin $V_{\mathrm{lin,lik}}$ from A3-0.  
- Don’t run SoftAND mid-γ “scaling laws” as Phase-1 primary.  
- Don’t treat stochastic `policy_rewards` as deployment primary.  
- Don’t splice legacy `nlres_grid_*` into nested scaling curves.

---

## 9. Artifact map

| Claim / table | Artifact |
|---|---|
| Protocol + arms + T0 lock | `PROTOCOL_LOCKED.md` |
| Misspec-DR-v1 T2–T7 | `REPORT.md` |
| Methods math + code | `WALKTHROUGH.md`; losses in `models/custom_losses.py` |
| Framing vocabulary | `MISSPEC_FRAMING.md` |
| Hybrid when-to-use | `hybrid_by_cell/REPORT.md`, `when_to_use.json`, `hybrid_results_by_setup.pdf` |
| Fair π capacity | `capacity_fair_pi/REPORT.md`, `did_summary.json` |
| Scaling $N^\star$ | `NOTE_scaling_conclusions.md`, `NOTE_ess_opc_usability.md` |
| Kuai full P1 | `kuai_full_p1_results/report.txt`, `handoff/kuai_full_p1_report.txt` |
| Continuation / ops | `handoff/AGENT_CONTINUATION_BRIEF.md`, `ARTIFACT_CATALOG.md` |
| Run folders (often gitignored) | `artifacts/full_study/run_<tag>/…/summary_metrics.csv` |
| Metric column | `policy_rewards_greedy` (fraction) ×100 → CTR % |
| DiD scripts | `analyze_phase1_did.py`, `analyze_kuai_full_p1.py`, `analyze_hybrid_by_cell.py` |

**Metric rule:** clear-winner only if 95% $t$ CI excludes 0. Prefer absolute $V$ + $D$ + CI together.

---

## 10. Program snapshot (as of handoff 2026-12-01; not re-queried live)

| Track | Status |
|---|---|
| Misspec Phase-0/1 confirmatory (R*, ml) | done |
| Phase-2 CausE/BLOB + blobcls | done (ml); kuai includes cause/blob |
| Hybrid multi-ds grid | ~178/192 at handoff (reclaim in progress then) |
| Scaling Phase 0–1 + capacity×N | done |
| Scaling Phase 2a | was running |
| Scaling 2b+ / Phase 3–5 | not started |
| Catalog geometry / mlsize | abandoned |

---

*End of note. If anything conflicts with a LOCKED protocol file, the LOCKED file wins.*
