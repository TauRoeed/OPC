# Paper outline — misspecification & DR vs NLL (working notes)

**Status:** superseded by working draft `paper/PAPER_DRAFT.md` (2026-10-28). Empirical spine: R* DiD GO; SoftAND/SoftThresh null at γ≤0.75, GO at γ=100; hybrid NLL→DR f*=0.5.

Audience: OPL / bandit / recommender causal ML (ICML/NeurIPS/AISTATS or RecSys research track).

---

## One-sentence claim

When the true click model leaves the **learner’s bilinear score class** in a controlled way, **matched-capacity doubly robust policy optimization** widens its advantage over **matched-capacity logged NLL**, relative to a well-specified (γ=0) baseline — a difference-in-differences, not a raw horse race.

---

## Why this paper (gap)

1. Offline RL / OPL theory says DR is robust to q̂ misspecification under correct π₀; practice often compares DR vs NLL under **unknown** misspec, so wins are ambiguous (capacity, HPO, selection).
2. Logged NLL is still the default industrial objective; “just use IPS/DR” needs a **mechanism** story with an identifying contrast.
3. Prior sim studies often change many knobs at once (bias + model class + objective). We isolate **truth-class misspecification** with CRN and a frozen logger.

---

## Core design (methods section skeleton)

### Setup
- Synthetic bandit from BPR factors (ml-1m); optional representation bias cell.
- Logger: frozen temperature from γ=0 (CRN actions + uniforms).
- Truth: \(\ell^*_\gamma = \alpha(\tilde z_1 + \gamma\,\phi) + b'(\gamma)\) with \(\mathrm{sd}(\phi)=1\).

### Residual family (primary: R*)
- Second random projection index; **even** maps ψ on coordinates; double-center; unit-sd.
- Evenness ⇒ approximately orthogonal to linear score (sign-flip symmetry argument).
- Foils: PL (bilinear placebo), NC1 (feature-free noise), R-square (ψ on z₁).

### Estimand
\[
D(\gamma)=V(\pi^{\mathrm{OPC/DR}}_\gamma)-V(\pi^{\mathrm{NLL}}_\gamma),\qquad
\mathrm{DiD}=D(\gamma^*)-D(0).
\]
Phase-1 identifying arms: **linear** raw-DR vs NLL-affine (same capacity). mlp / CausE / BLOB = Phase-2 references, not the claim.

### Gates (pre-registered)
Oracle-only Phase-0a: flip rate, Δ_proj widening, headroom, logger stability, NC1 null, (latent-alt) PL separation + class residualization.

---

## Results to lead with (R* / blobcls — fill exact numbers from artifacts)

| Block | Message |
|---|---|
| Phase-0a | γ* locks; Δ_proj widens; NC1 flat |
| Phase-1 DiD | Point DiD, paired CI, seed signs (ml) |
| Kill switches | DM≈? ; NLL-selected DR; ESS / weight diagnostics |
| Phase-2 | mlp matched slice; CausE/BLOB refs (secondary) |
| Sensitivities | harmonic weights, oracle-q̂, IPS, logger greediness |

**BLOB-class lean DiD** can be a short related experiment or appendix: same DiD under a richer but still misspecified score class — shows the phenomenon is not an artifact of pure affine learners only.

---

## SoftAND* / SoftThresh (conditional second act)

Include **only if** confirmatory DiD on seeds 310–319 goes:
- Motivation: R* is “even nonlinearity on a second bilinear index”; SoftAND* is residual **thresholded concordance** after explicit ⊥ from the clean affine-bilinear span — closer to “interaction that linear/BLOB may still struggle to absorb at Phase-1 capacity.”
- Same DiD, same go rule; one primary locked by lex Phase-0a.
- Honest limit (from R2 OPL review): SoftAND* remains low-rank separable after DC; do **not** claim escape from arbitrary bilinear/Blob capacity. Claim = linear matched-capacity DR vs NLL under controlled misspec.

If SoftAND* fails gates or DiD is null: report as negative / inconclusive replication in appendix; R* paper still stands.

---

## Suggested structure (8–9 pages + appendix)

1. **Intro** — question, DiD punchline, contribution list (3 bullets).
2. **Related** — OPL/DR (Dudík et al.), logged bandits, CausE/BLOB, simulators vs observational IR.
3. **Problem & estimand** — worlds, γ dial, D(γ), DiD; what we do *not* claim.
4. **Residual construction** — R* math + evenness; foils; (optional subsection) SoftAND* ⊥ pipeline.
5. **Protocol** — seeds, CRN, freeze T_log, Phase-0a gates, analysis freeze.
6. **Experiments** — ml-1m; tables/figures for DiD vs γ / vs Δ_proj; ablations.
7. **Discussion** — mechanism (projection gap → DR selection); limits (simulator π₀, one residual family, Blob absorbability); practice takeaway.
8. **Checklist / Reproducibility** — protocol hash, seed ledger, code.

### Figures (priority)
1. Schematic: bias fixed, residual dials truth; learners see biased features.
2. Oracle: Δ_proj(γ), flip, foils.
3. Primary: D(γ) and DiD forest / seed dots.
4. Mechanism: DiD vs measured Δ_proj (pilot prediction overlay).

---

## Writing order (practical)

1. Freeze R* numbers + kill-switch table from existing `phase1_*` / `blobcls_did` artifacts.
2. Methods from `PROTOCOL_LOCKED.md` + slides (`misspec_dr_slides.tex`) — already define-before-use.
3. SoftAND* section only after Phase-0a lock (§9) and Phase-1 go/no-go.
4. Related work pass last.

### Title candidates
- *When Misspecification Favors Doubly Robust Offline Learning: A Difference-in-Differences Study*
- *Logged NLL vs DR under Controlled Click-Model Misspecification*
- *Difference-in-Differences for Offline Policy Learning under Class Misspecification*

### Venue fit
- **AISTATS / ICML** if DiD + gates + theory-flavored discussion of projection gap.
- **RecSys** if framed as recommender logging + CausE/BLOB baselines foregrounded.

---

## Open writing risks

- Overclaiming “DR fixes confounding” — π₀ is simulator-true; say so.
- Selling SoftAND* as escaping Blob before Phase-2 evidence.
- Multiple residual families without lex lock → forking-paths critique (already mitigated in protocol).
"""
