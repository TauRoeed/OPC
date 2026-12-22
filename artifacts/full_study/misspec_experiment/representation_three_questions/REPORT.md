# Results, written by comparison

**Updated:** 2026-12-22 15:03 Asia/Jerusalem  
**Locked grid:** MovieLens is finished, 250 of 250 cells, seeds 100–109. KuaiRand has started. KuaiRand has one finished cell, so every locked-grid number below is MovieLens only.  
**How to read a number:** each claim names the baseline. A method can beat raw doubly robust estimation and still lose to a clip or an activation.

Primary ranking metric on the representation trials: exact greedy click-through. Off-policy errors are absolute errors against the true value of the scored policy, except where a table says mean squared error.

---

## What each trial asked

| Trial | Question | Comparison that answers it |
|---|---|---|
| Locked representation grid | When does a logged restore raise greedy reward, what score should be deployed, and how does estimation move with noise? | Logged bank against biased bank; interaction score against biased dots; logger error against clean-policy error |
| Earlier distortion controls | Is the large off-policy error from policy distance or from the vector bank? | Same policies with a swapped reward-model bank; same reward model with a changed logger |
| Policy-convolution learning trial | Does a neighbor-smoothed training loss raise greedy reward above DR? | PC greedy against DR greedy |
| Same learning trial, value estimation | On one learned policy, does convolution estimate that policy's value more accurately than ordinary DR? | OPE-PC MSE against OPE-DR MSE on the same row |
| Noisy-graph check | Does a clean neighbor graph beat the noisy graph? | Clean-graph error against noisy-graph error, on the logger and on a nearby policy |
| Training caps | Which fixed training cap raises greedy click-through? | Cap against raw training, separately at \(\gamma=0\) and \(\gamma=100\) |
| Evaluation quantile clips | Which clip lowers error of a fixed nearby policy? | Clip error against raw DR and SNIPS |
| Cross-validated maps | Among clip, activation, and convolution, which selected rule has the lowest estimation error? | CV quantile, CV activation, and PC on the same 72 rows |
| Activation maps | Which weight maps lower SNDR error, and what do those maps do to SNIPS? | Each map against raw SNDR, then against raw SNIPS |

---

## Is convolution better?

The answer depends on the baseline.

**Learning.** On the policy-convolution trial, training uses 5,000 logged rows and seeds 0, 1, 2. MovieLens greedy reward is 0.2493 for DR and 0.2496 for PC with k=16 on the logger graph. KuaiRec greedy reward is 0.2675 for DR and 0.2689 for PC k=16. Both learned values sit below the logger, 0.2999 on MovieLens and 0.2954 on KuaiRec. The convolution training loss leaves greedy reward at the DR level. These greedy numbers use a smaller log than the representation trials, whose undistorted greedy value is about 0.300.

**Estimating one learned policy.** Each row of `artifacts/policy_convolution/RESULTS.md` is one learned policy. OPE-DR MSE is ordinary DR error against that policy's true softmax value. OPE-PC MSE is convolution-smoothed DR error against the same softmax value.

On the MovieLens DR-trained policy, DR MSE is \(4.22\cdot10^{-4}\) and convolution MSE is \(3.78\cdot10^{-5}\). On the MovieLens PC k=16 policy, DR MSE is \(5.50\cdot10^{-4}\) and convolution MSE is \(6.22\cdot10^{-5}\). On each of those policies, the convolution estimator has the smaller error. The pair \(4.2\cdot10^{-4}\) and \(6.2\cdot10^{-5}\) mixes the DR estimator on the DR policy with the convolution estimator on the PC policy.

**Noisy graph against a clean graph.** File: `embedding_restore_pc_noise_random/pc_noise_all.csv`. MovieLens seed 100, 100,000 training logs and 20,000 evaluation logs. Policies are built from the noisy scores.

On the logger, DR and convolution with the noisy, clean, random, and shuffled graphs all average 0.0012. The scored policy is the logger, so the importance weights sit near 1 and the effective sample size is 20,000. Graph choice barely moves an on-policy average.

On the nearby 1.5-temperature policy, mean absolute error over the eight stored rows is 0.0034 for DR and 0.0017 for the noisy graph. The clean graph averages 0.0025. Clean-graph error is higher than noisy-graph error on 7 of those 8 rows. The shuffled graph averages 0.0016. A cleaner neighbor graph does not improve this nearby-policy check.

**Convolution against clipping.** The same eight nearby-policy rows also appear in `wi_quantile_smooth.csv`. Grouped by the six bias settings, mean absolute error is 0.0033 for raw DR, 0.0016 for convolution on the noisy graph, 0.0015 for quantile clip 0.90, 0.0018 for quantile clip 0.95, and 0.0009 for direct method. Convolution beats raw DR on all six settings and beats quantile clip 0.90 on two of the six.

**The head-to-head selection grid.** File: `iw_activation_vs_pc_cv/iw_activation_vs_pc_cv.csv`. The 72 rows are 36 worlds times two reward models. Gammas are 0.5 and 1.0. Mean absolute SNDR error:

| rule | mean abs error |
|---|---:|
| CV quantile clip | 0.0112 |
| CV activation | 0.0116 |
| CV over all maps | 0.0118 |
| fixed PC, k=16 | 0.0128 |
| CV convolution | 0.0130 |
| raw weights | 0.0157 |
| fixed quantile 0.95 | 0.0162 |
| fixed PC, k=64 | 0.0202 |
| DM | 0.0230 |

On this grid, fixed PC k=16 beats raw weights. CV quantile clip and CV activation beat fixed PC k=16. PC k=16 does win some slices: on high vector noise its mean error is 0.0111, against 0.0149 for CV quantile clip. On the undistorted cells, PC k=16 is 0.0148 and raw weights are 0.0085.

The pooled fixed-clip ranking depends on the reward model. On the interaction half, fixed quantile 0.95 has error 0.0033 and raw weights have 0.0143. On the concat half, fixed quantile 0.95 has error 0.0291 and raw weights have 0.0170. The pooled 0.0162 mixes those two halves.

Earlier trials already had this split. Convolution often improves on raw DR. Across the mixed selection grid, clipping or a chosen activation has the lower mean error. Nothing in the locked representation run changes those tables.

---

## Locked representation grid, MovieLens complete

These are 10-seed MovieLens means. KuaiRand is unfinished. No noise threshold is declared.

### When a logged restore raises greedy reward

Dot greedy click-through:

| family | kept | biased | logged restore | oracle affine | clean |
|---|---:|---:|---:|---:|---:|
| none | 1.00 | 0.300 | 0.300 | 0.300 | 0.300 |
| warp | 0.95 | 0.270 | 0.271 | 0.300 | 0.300 |
| warp | 0.75 | 0.178 | 0.261 | 0.300 | 0.300 |
| warp | 0.50 | 0.111 | 0.247 | 0.300 | 0.300 |
| cluster | 0.75 | 0.201 | 0.215 | 0.233 | 0.300 |
| cluster | 0.50 | 0.137 | 0.170 | 0.199 | 0.300 |
| vector | 0.75 | 0.184 | 0.189 | 0.208 | 0.300 |
| vector | 0.50 | 0.114 | 0.139 | 0.159 | 0.300 |
| combined | 0.75 | 0.183 | 0.208 | 0.230 | 0.300 |
| combined | 0.50 | 0.113 | 0.162 | 0.190 | 0.300 |

The restore was kept on every warp cell, 85% of cluster cells, 85% of combined cells, 52% of vector cells, and no undistorted cell. The largest logged gain is on warp. Vector noise is the case the logged affine restore recovers least. The oracle affine and clean banks are ceilings. They are evaluation banks.

### What to deploy on the available bank

On the undistorted cell, biased-dot greedy is 0.300 and interaction greedy is 0.299. Softmax values are 0.189 and 0.189. The bilinear fit reaches 0.189 greedy on clean vectors, so it fails the ranking gate against dot greedy 0.300.

On a distorted bank, interaction greedy on the biased vectors is above biased-dot greedy. At kept 0.75 it is 0.232 on warp, 0.227 on cluster, 0.211 on vector, and 0.221 on combined. Clean-bank interaction greedy stays near 0.298.

Catalog mean absolute error of the interaction model is 0.002 on the clean bank, 0.007 at kept 0.95, and 0.015 at kept 0.50.

At warp kept 0.75, softmax of the logged dots is 0.124, against 0.099 for the biased dots. At vector kept 0.75, logged-dot softmax is 0.101 and biased-dot softmax is 0.106.

### How estimation moves with noise

Logger direct-method error averages 0.0010. Individual cells run from near zero to 0.0036. Logger effective sample size is 20,000 at every noise level.

A policy built from the same biased dots stays close to the logger. Mean biased-dot SNIPS error stays about 0.003–0.004 across the kept levels.

The fixed clean-dot policy is the hard target. Reward model fit on the biased bank:

| family | kept | DM error | SNIPS error | DR error | ESS |
|---|---:|---:|---:|---:|---:|
| none | 1.00 | 0.0010 | 0.0030 | 0.0029 | 6882 |
| warp | 0.95 | 0.0167 | 0.0062 | 0.0046 | 2427 |
| warp | 0.75 | 0.0586 | 0.0296 | 0.0299 | 277 |
| warp | 0.50 | 0.0868 | 0.0460 | 0.0517 | 91 |
| vector | 0.75 | 0.0859 | 0.0265 | 0.0286 | 299 |
| cluster | 0.75 | 0.0746 | 0.0304 | 0.0256 | 286 |
| combined | 0.75 | 0.0763 | 0.0209 | 0.0217 | 303 |

Direct-method error of the clean policy is already higher at kept 0.95. SNIPS and DR error rise as effective sample size falls. The MovieLens means show that rise at every rung. The threshold rule stays open until KuaiRand and the seed intervals are in.

Estimating the restored policy is harder than estimating the biased-bank policy, because the restored policy moves away from the logger. At warp kept 0.75, logged-dot SNIPS error is 0.020 with effective sample size 163. Biased-dot SNIPS error is 0.004 with effective sample size 3125.

---

## Earlier representation controls

MovieLens, seeds 100–102, \(\gamma=0\), 100,000 training logs and 20,000 evaluation logs.

**Distortion and the scored policy.** `distortion_rank_ope/distortion_rank_ope_SUMMARY.csv`. Biased-dot greedy falls from 0.303 to about 0.18–0.20 at 75% signal kept. The policy built from those same biased scores stays easy to evaluate: DR error about 0.002, effective sample size about 7,200–7,800. A fixed clean-score policy on the same distorted logs is harder. At kept 0.75, clean-policy effective sample size falls to 49 for cluster and 284 for warp, and warp DR error rises to 0.035.

**Policy distance against the vector bank.** `distortion_rank_ope/distance_control_SUMMARY.csv`. Hold the logs and both policies clean, and swap only the reward-model bank from clean vectors to biased vectors. SNIPS stays 0.0033. DR error stays near 0.0026–0.0031. Direct-method error rises from 0.0011 to about 0.021–0.024 at kept 0.75. Hold the reward model on clean vectors and change only the logger. SNIPS and DR error rise as effective sample size falls. At kept 0.75, clean-feature DR error is 0.020–0.027 and effective sample size is 244–358.

**Three vector banks, one reward model.** `distortion_rank_ope/dm_vector_banks_SUMMARY.csv`. Logging-reward direct-method error stays about 0.0006–0.0017 on clean, biased, and random banks. At kept 0.75, catalog mean absolute error is about 0.002 on clean vectors, 0.012–0.014 on biased vectors, and 0.11–0.12 on random vectors. Clean-policy direct-method error is about 0.001 on clean vectors, 0.064–0.088 on biased vectors, and 0.034–0.053 on random vectors.

**First representation grid.** `representation_three_questions/trial.csv`. Stopped and replaced. It is a ceiling contrast only.

---

## Clips: training caps and evaluation clips

These are separate operations.

**Training caps.** `artifacts/ocv_clip_holdout/RESULTS.md`. The policy is trained under a weight cap. The score is greedy click-through in percentage points.

At \(\gamma=0\), DR cap 1 reaches 29.47 and DR raw reaches 26.91. IPS cap 1 reaches 30.18.  
At \(\gamma=100\), DR raw reaches 26.68 and DR cap 1 reaches 19.01. IPS cap 1 reaches 9.84. Holdout DR value selection reaches 21.33, below DR raw.

**Evaluation quantile clips.** `embedding_restore_pc_noise_random/wi_quantile_smooth.csv`. The policy is already fixed. The upper tail of the evaluation weights is clipped, and the score is mean absolute error. These eight rows are nearby \(\gamma=0\) policies, MovieLens seed 100.

| estimator | mean abs error |
|---|---:|
| DM | 0.00082 |
| quantile clip 0.90 | 0.00140 |
| quantile clip 0.95 | 0.00176 |
| harmonic 0.1 | 0.00196 |
| fixed clip 5 | 0.00223 |
| raw DR | 0.00337 |
| SNIPS | 0.00341 |

On this near-logger file, quantile clip 0.90 has lower error than raw DR and SNIPS. Direct method is lower still. This file has no convolution column. The convolution comparison on the same worlds is in the convolution section above.

**Cross-validated clip selection.** The 0.0112 figure is CV-selected quantile clip on the harder 72-row SNDR grid. Fixed quantile 0.95 on that same grid is 0.0162. The wi table and the CV table are different experiments.

---

## Activation maps

Files: `iw_activation_ope/iw_activation_ope.csv` and the CV grid above.

An importance weight is the target policy's probability of the logged action divided by the logger's probability. SNIPS is the self-normalized weighted average of the logged rewards. SNDR starts from a reward-model value and adds a self-normalized weighted correction from reward minus the model's prediction.

On the activation OPE grid, several maps lower SNDR error relative to raw SNDR 0.0157. Log-upper with \(\tau=5\) reaches 0.0130. Deadzone `deadzone_band2_0.2_1.0` reaches 0.0135. The same maps raise SNIPS error relative to raw SNIPS 0.0173. Every mapped SNIPS mean on that file is above 0.0173, including log-upper \(\tau=5\) at 0.0226 and quantile clip 0.95 at 0.0300. SNDR can use a smaller residual correction. SNIPS has only the weighted reward average, and on this grid that average moved farther from the true value.

On the CV grid, selected activation error is 0.0116. That beats raw weights at 0.0157. CV quantile clip remains at 0.0112. CV most often kept the identity two-slope map, 24 of 72 cells.

---

## The affine restore and its logged loss

The locked grid uses `AffineRestore` in `training/embedding_restore_logged.py`. The soft-prototype restore is a separate model, reported after this section. Each side has its own map, \(f(z)=(I+D)z+b\), started at the identity. The output is a new embedding table. Clean factors are evaluation-only.

The training loss is logged click NLL. On a logged triple \((u,a,r)\), the score is the restored dot product, the logit is \(\mathrm{scale}\cdot x'_u\cdot a'_a+\mathrm{offset}\), and the loss is binary cross-entropy against the logged click. A small penalty keeps \(D\) and \(b\) near zero. An IPW version of the same loss was tried earlier and did not beat plain NLL. Separate DM and DR restore objectives also exist in the phase 3 probe.

The locked grid fits this model on 80% of the training logs and keeps the restored bank only when holdout click NLL beats the identity map. Otherwise the logged bank stays equal to the biased bank.

### Earlier restore trials

Oracle affine ceiling, MovieLens seed 100, score correlation G1 with clean scores, `embedding_restore_phase1/oracle_restore_ceilings_SUMMARY.csv`:

| bias | biased G1 | oracle affine G1 |
|---|---:|---:|
| warp medium | 0.931 | 1.000 |
| warp high | 0.857 | 1.000 |
| cluster medium | 0.931 | 0.959 |
| vector medium | 0.931 | 0.945 |
| vector high | 0.856 | 0.899 |
| combined medium | 0.750 | 0.894 |

A global affine map can undo warp. It recovers only part of cluster, vector, and combined distortion.

Logged NLL restore, same seed, 100,000 logs, `embedding_restore_phase2/logged_restore_SUMMARY.csv`: warp-high G1 rises from 0.857 to 0.947, warp-medium from 0.931 to 0.947, combined medium from 0.750 to 0.762. At 25,000 logs, G1 falls below the biased bank. IPW is not better than NLL.

Phase 3, seed 100, greedy value of the restored bank, `embedding_restore_phase3/phase3_dmdr_SUMMARY.csv`: warp-medium biased 0.260, NLL restore 0.278, oracle 0.303. Warp-high biased 0.220, NLL restore 0.273, oracle 0.303. Combined medium biased 0.177, NLL restore 0.211, DM restore 0.217, oracle 0.225. On that taste-only world, logger DR error stayed near 0.001–0.003 for every bank, including the oracle bank.

### Locked MovieLens grid, the same NLL restore

Score correlation G1, mean over seeds 100–109:

| family | kept | biased | logged restore | oracle affine |
|---|---:|---:|---:|---:|
| warp | 0.75 | 0.751 | 0.934 | 1.000 |
| warp | 0.50 | 0.500 | 0.910 | 1.000 |
| cluster | 0.75 | 0.751 | 0.738 | 0.894 |
| vector | 0.75 | 0.751 | 0.711 | 0.844 |
| combined | 0.75 | 0.750 | 0.769 | 0.890 |
| combined | 0.50 | 0.500 | 0.629 | 0.801 |

The restore was kept on every warp cell, on every cluster and combined cell at kept 0.90 and below, on every vector cell at kept 0.75 and below, and on no undistorted cell. At kept 0.95 it was kept on 1 of 10 cluster seeds, 1 of 10 combined seeds, and no vector seed.

Warp is the case this affine NLL restore repairs: G1 and greedy reward both rise, and greedy stays short of the oracle ceiling 0.300. On cluster and vector at kept 0.75, the restore can be kept by the holdout NLL gate while G1 falls, from 0.751 to 0.738 on cluster and from 0.751 to 0.711 on vector. Greedy reward still rises a little on those cells, from 0.201 to 0.215 on cluster and from 0.184 to 0.189 on vector. Holdout click NLL and clean-score correlation are different checks. The affine class is the limit on cluster, vector, and combined noise. The oracle affine G1 on those families stays well below 1.

---

## Soft-prototype restore

This model keeps the affine map and adds a soft mixture of prototype offsets. For one biased row \(z_i\),

\[
p_i=\mathrm{softmax}(z_i Q/\tau),\qquad
z_i'=z_i A+b+p_i C+e_i.
\]

\(Q\) scores the prototypes, \(C\) holds their offsets, \(\tau\) is the assignment temperature, and \(e_i\) is a per-row residual. The world's group count, \(\mathrm{clip}(\mathrm{round}(\sqrt{n}),8,64)\), is a calibration choice built from the clean vectors. On the mlsize catalog that rule gives 64 user groups and 59 item groups. The restore uses a capacity \(K_{\max}\) and does not read the clean group ids.

The sanity tables are in `artifacts/full_study/misspec_experiment/soft_restore_sanity/`, written 2026-12-20. The runner that produced them is not in the current `training/` directory. The locked representation grid does not use this model.

### Oracle fit, clean vectors as the target

MovieLens seed 100. G1 is score correlation with the clean scores.

| bias | biased | affine | hard, K=64 | soft, K=64 | soft, K=128 |
|---|---:|---:|---:|---:|---:|
| none | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| warp medium | 0.931 | 1.000 | 1.000 | 1.000 | 1.000 |
| cluster medium | 0.931 | 0.959 | 0.983 | 0.998 | 1.000 |
| vector medium | 0.931 | 0.945 | 0.946 | 0.953 | 0.957 |
| combined medium | 0.750 | 0.894 | 0.915 | 0.939 | 0.946 |

With clean targets, soft prototypes recover cluster medium almost completely once \(K_{\max}\) is at least the world's group count. At K=16, cluster soft G1 is 0.973, below the K=64 value 0.998. Soft assignment beats hard assignment at the same K on cluster and combined. Vector medium stays near 0.95 even at K=128. On the undistorted cell, the soft oracle fit stays within 0.00003 of G1 1.

### Logged click NLL

Same seed, 100,000 logs, K=64, unconstrained soft NLL against the affine NLL restore:

| bias | biased G1 | affine NLL | soft NLL |
|---|---:|---:|---:|
| warp medium | 0.931 | 0.956 | 0.540 |
| cluster medium | 0.931 | 0.875 | 0.523 |
| vector medium | 0.931 | 0.879 | 0.482 |
| combined medium | 0.750 | 0.786 | 0.508 |

The unconstrained logged soft fit moves G1 below the biased bank on every stored cell, including warp, where the affine NLL restore raises G1.

A constrained logged fit, with prototypes frozen and penalty 0.1, gives warp medium 0.959, cluster medium 0.900, and combined medium 0.793. Warp and combined rise above the biased bank. Cluster stays below its biased G1 0.931. With penalty 0.01, all three constrained fits fall below the biased bank: 0.886, 0.814, and 0.712.

The gradient check on that implementation left the prototype centers and \(\log\tau\) with zero gradient. The assignment map and the offsets did receive gradient. A logged soft restore that cannot move its centers or temperature is not yet the joint model in the design above.

The locked grid's cluster gap is the gap this soft model was meant to close. The oracle tables show the class can close it when the target is the clean vector. The logged NLL sanity runs have not yet produced that recovery.

---

## What the finished evidence supports

- Distorted embeddings lower greedy reward. On MovieLens, a logged affine restore recovers a large part of that drop on warp and a smaller part on cluster, vector, and combined noise.
- Interaction ranking on the available vectors beats raw biased dots. The bilinear arm fails the clean-bank ranking gate.
- Logger estimation stays near 0.001 across the MovieLens noise ladder. Clean-policy error rises as effective sample size falls.
- Training caps and evaluation clips are different tools. At \(\gamma=0\), a tight training cap raises greedy click-through. At \(\gamma=100\), the raw training arm has the higher greedy click-through. On the near-logger \(\gamma=0\) file, quantile clip 0.90 lowers evaluation error relative to raw DR.
- Convolution leaves learned greedy reward at the DR level. As an estimator, convolution lowers error relative to ordinary DR on the learning-trial policies and on the nearby noisy-score policy. On the CV selection grid, CV quantile clip and CV activation have lower mean error than PC k=16.
- A clean neighbor graph does not beat the noisy graph on the nearby-policy check.

## Still open

- KuaiRand, now running.
- Seed intervals and the pre-registered threshold rule.
- The KuaiRec catalog arm.
- Whether the logged restore still helps on KuaiRand.

Source tables: `locked_trial.csv`, `PROTOCOL_LOCKED.md`, `distortion_rank_ope/`, `iw_activation_ope/`, `iw_activation_vs_pc_cv/`, `embedding_restore_pc_noise_random/pc_noise_all.csv`, `embedding_restore_pc_noise_random/wi_quantile_smooth.csv`, `artifacts/policy_convolution/RESULTS.md`, `artifacts/ocv_clip_holdout/RESULTS.md`.
