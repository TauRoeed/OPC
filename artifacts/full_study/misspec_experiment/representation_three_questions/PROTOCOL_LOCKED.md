# Protocol — better representations, deployment, and estimation

**Status:** LOCKED.  
**Date:** 2026-12-22 (Asia/Jerusalem)  
**Replaces:** the first `run_trial.py` grid, which the review found unable to answer the three questions.  
**Scope:** \(\gamma = 0\). Click truth is the calibrated bilinear score of the clean factors.

This protocol separates three things the first trial mixed: the vectors a learner can actually fit, the policy those vectors are used to deploy, and the off-policy estimate of that policy.

---

## 0. The three questions

1. When does a representation learned from logs improve an outcome, and which outcome moves?
2. Given a bank of vectors, which score and which policy should be deployed?
3. How does the bank change off-policy estimation, and does estimation error stay flat above some noise level?

A result counts only if it is paired against the biased bank on the same seed, reported per dataset and per distortion family, with a seed-level 95% interval.

---

## 1. Objects

| Symbol | Meaning | Who may use it |
|---|---|---|
| \(x^\star, a^\star\) | Clean taste factors | Truth and oracle ceilings only |
| \(\tilde x, \tilde a\) | Biased factors used by the logger | Logs, learned restore, deployable models |
| \(\pi_0(a\mid u)=\mathrm{softmax}_a(\tilde x_u\cdot\tilde a_a / T_{\log})\) | Logging policy | Known |
| \(x', a'\) | Logged affine restore of the biased factors | Learner, after the fit |
| \(q^\star(u,a)\) | True click probability | Evaluation only |
| \(T_\star = 1.5\, T_{\log}^{\mathrm{none}}\) | Common softmax temperature | Every deployed softmax, every dataset seed |

**In words.** The logger always acts on the biased vectors. A learned representation may use the logs and those biased vectors. The clean vectors are the ceiling, and they are not a training input.

---

## 2. Banks

Each cell builds five banks.

| Bank | How it is made | Role |
|---|---|---|
| `biased` | \(\tilde x, \tilde a\) | What the logger and the uncorrected learner have |
| `logged` | Identity-started affine maps, fit by logged click NLL with `fit_logged_restore` | The learned representation |
| `oracle_affine` | Least squares from biased factors onto clean factors | Supervised ceiling. On warp this recovers the clean bank, and it is reported as that ceiling |
| `clean` | \(x^\star, a^\star\) | Oracle ceiling |
| `random` | Gaussian vectors with the clean bank's standard deviation | No-geometry floor |

The logged bank is the only bank that answers question 1. The oracle banks say how much of the gap a perfect restore could close. Geometry metrics G1–G4 are computed after the fit. Clean factors are evaluation-only for the logged bank.

The logged restore is kept only when it improves holdout click NLL against the identity map. Otherwise the logged bank stays equal to the biased bank. Each score source is softmaxed at a temperature that matches its score spread to the biased-bank dot scores of that cell, anchored so those biased dots use \(T_\star\). Greedy values do not use this temperature.

**Training check.** On the `none` cell, `logged`, `oracle_affine`, and `clean` must match `biased` within seed noise. A restore that moves the none cell is a failed fit.

---

## 3. Score sources and deployed policies

Question 2 compares score sources under the same two policy classes.

| Score source | Score | Fit |
|---|---|---|
| `dot` | \(x_u \cdot a_a\) | None |
| `interaction` | Interaction logistic \(\hat q(u,a)\) | Logged clicks, same bank |
| `bilinear` | \(x_u^\top M a_a + c\) | Logged clicks, start at \(M=I\) |

For every bank and every score source, record both:

- greedy click-through: each user gets the top-scoring item, valued with \(q^\star\)
- softmax value at the common temperature \(T_\star\)

Concat features are a diagnostic only. They cannot form the bilinear click score, so they are not a deployment candidate.

**Bilinear gate.** The fit keeps the checkpoint with the best holdout click NLL, and step 0 is eligible. On the `none` cell, clean-bank bilinear greedy must stay within 0.005 of clean-bank dot greedy. If that gate fails, the bilinear arm is dropped from questions 1 and 2. Identical banks share one fit seed.

**In words.** Softmax-on-embeddings is compared with softmax of a model. Greedy embeddings are compared with greedy of a model. A model that ranks worse than the dots it started from is a failed model, and it is not evidence against models.

---

## 4. Question 1 — when a learned representation helps

Primary outcomes, each compared with the same outcome on the `biased` bank:

- G1 of the bank
- dot greedy and dot softmax at \(T_\star\)
- interaction greedy and interaction softmax at \(T_\star\)
- interaction catalog MAE against \(q^\star\)

Logger true value is reported separately. It measures the logger, because the logger stays on the biased vectors.

A learned representation helps an outcome when the paired difference `logged − biased` has a 95% seed interval entirely above zero. The same rule is applied to `oracle_affine − biased` and `clean − biased`, labeled as ceilings.

The ladder is read inside each family. Warp, cluster, vector, and combined noise are not averaged into one curve.

---

## 5. Question 2 — what to deploy

The deployment table is the cross of bank and score source, with greedy and softmax side by side.

The recommended deployable policy is the pair, among banks a learner can build (`biased`, `logged`) and score sources that pass their gates, with the highest true greedy click-through. Softmax value is reported for that same pair. Oracle banks are shown beside the recommendation and are not deployable.

A second column records the choice a practitioner could make without \(q^\star\): the pair with the lowest holdout click NLL. Agreement between that choice and the true-greedy choice is part of the result.

---

## 6. Question 3 — estimation and a noise threshold

Off-policy evaluation uses the same 20k rows for every estimator. Every SNIPS and DR row carries mean ESS and minimum ESS.

### Policies scored

| Policy | Scores | Temperature | What it tests |
|---|---|---|---|
| `logger` | biased dots | \(T_{\log}\) of that world | Logging-value estimation |
| `near` | biased dots | \(1.5\, T_{\log}\) of that world | A nearby policy in the logger's own geometry |
| `deployed_logged` | dot and interaction softmax on the logged bank | \(T_\star\) | Estimation of the policies a learned bank can ship |
| `deployed_biased` | dot and interaction softmax on the biased bank | \(T_\star\) | Estimation of the uncorrected policies |

The question-2 winner is chosen later from true greedy values. Off-policy evaluation therefore scores both deployable score sources, so the evaluated policy is not selected with the truth.
| `clean_eval` | clean dots | \(T_\star\) | A fixed target whose distance from the logger grows with the noise |

### Reward-model banks

DM and DR are computed twice for each policy: \(\hat q\) fit on the biased bank, and \(\hat q\) fit on the logged bank. SNIPS does not use \(\hat q\), so a SNIPS change is a policy-overlap change.

### Two contrasts

1. **Feature contrast.** Hold the logs and the target policy fixed. Change only the bank used to fit \(\hat q\). This is the representation effect on the reward model.
2. **Overlap contrast.** Hold \(\hat q\) fixed. Compare `logger`, `near`, and `clean_eval`, and report ESS. This is the policy-distance effect.

A claim that better embeddings improve SNIPS or DR is allowed only when ESS is in the same range. Otherwise the error is attributed to overlap, and the reward-model claim is taken from catalog MAE and from the feature contrast.

### Threshold rule, fixed before looking at the ladder

For each dataset, family, policy, and estimator:

- excess error at a rung = absolute error at that rung minus absolute error on the `none` cell of the same seed
- a rung is outside the none-cell band when the 95% seed interval of that excess lies entirely above zero
- a threshold is reported only when every lower kept level is also outside that band
- if no rung meets the rule, the writeup says no threshold was detected

The rule is applied separately to logger DM, interaction catalog MAE, near-policy SNIPS, and clean-eval SNIPS. Those four curves are not required to share one cutoff. Families are not pooled. The `random` bank is the floor, below the kept ladder.

Five seeds cannot support a 0.002 flatness claim for SNIPS once ESS is small. The locked grid therefore uses seeds 100–109 on the two mlsize datasets.

---

## 7. Grid

| Factor | Levels |
|---|---|
| Datasets | `ml`, `kuairand`, both from `BPR/embeddings_mlsize` |
| Seeds | 100–109 |
| Families | warp, cluster, vector, combined, plus `none` |
| Kept targets | 0.95, 0.90, 0.85, 0.75, 0.65, 0.50 |
| Logs | 100k train, 20k evaluation, disjoint |
| Click residual | \(\gamma = 0\) |

These two datasets share the mlsize catalog, 6038 users by 3533 items. They replicate the factorization. They do not test catalog size.

**Catalog arm, separate from the main claim.** KuaiRec from `BPR/embeddings`, 7175 users by 10611 items, seeds 100–104, kept targets 0.90, 0.75, 0.50, plus `none`. Exact values use the environment reward where the dense catalog exceeds the cache. This arm can change a catalog-size claim. It does not add seeds to the mlsize grid.

---

## 8. What this design still does not claim

- Behavior under click-residual misspecification, \(\gamma > 0\).
- Small-log behavior below 100k training rows.
- That an oracle affine restore is a deployable learner.
- That MovieLens and KuaiRand mlsize results transfer to a larger catalog, unless the KuaiRec arm is run.

---

## 9. Readout order

1. Training checks: none-cell banks match, and the bilinear gate passes or the bilinear arm is dropped.
2. Question 1 curves: logged bank versus biased bank, then the oracle ceilings.
3. Question 2 table: greedy and softmax for each deployable bank and score source.
4. Question 3 curves: feature contrast, then overlap contrast with ESS, then the pre-registered threshold rule.

The first trial's partial CSV stays a ceiling contrast. It is not an input to these conclusions.
