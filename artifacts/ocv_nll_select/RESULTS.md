# NLL policies scored by a bias-bound clip

Policy class: linear+mlp. It starts at the embedding policy, so init is that policy with no step taken.
The other rows train by logged likelihood. Each policy is scored on the holdout by the clip
whose bias bound squared plus variance is smallest. The unclipped score has bias bound 0.
Selection keeps the policy with the highest chosen score.
Oracle numbers are greedy CTR, percentage points. Score is the chosen doubly robust average.

## gamma = 0

| model | greedy | chosen score | error | usual clip | ess |
|---|---:|---:|---:|---|---:|
| init | 29.99 [29.77, 30.22] | 23.93 [23.64, 24.23] | -6.06 [-6.25, -5.87] | m1 10 | 1.000 |
| nll_lr1e-4_e10 | 7.20 [6.85, 7.54] | 4.32 [-10.04, 18.69] | -2.87 [-17.30, 11.55] | raw 10 | 0.001 |
| nll_lr1e-3_e1 | 13.08 [12.61, 13.54] | 10.00 [-2.55, 22.56] | -3.07 [-15.44, 9.30] | raw 10 | 0.002 |
| nll_lr1e-3_e10 | 21.53 [20.64, 22.42] | 8.17 [4.60, 11.74] | -13.37 [-16.62, -10.11] | raw 10 | 0.001 |
| nll_lr1e-2_e10 | 20.13 [19.21, 21.06] | 25.53 [-17.64, 68.71] | 5.40 [-38.02, 48.83] | raw 10 | 0.002 |

True-best model picked, out of 10 seeds, and mean regret in CTR points:

| scorer | hits | regret |
|---|---:|---:|
| rule | 9 | 1.11 |
| m1 | 10 | 0.00 |
| m10 | 10 | 0.00 |
| m100 | 10 | 0.00 |
| raw | 9 | 1.11 |

Mean absolute error of each fixed clip against the true greedy value, percentage points:

| clip | init | trained |
|---|---:|---:|
| m1 | 6.06 | 8.29 |
| m10 | 6.06 | 8.39 |
| m100 | 6.06 | 8.56 |
| raw | 6.06 | 16.61 |

## gamma = 100

| model | greedy | chosen score | error | usual clip | ess |
|---|---:|---:|---:|---|---:|
| init | 7.93 [6.38, 9.47] | 7.48 [6.27, 8.69] | -0.45 [-0.93, 0.04] | m1 10 | 1.000 |
| nll_lr1e-4_e10 | 5.99 [4.47, 7.51] | 3.77 [2.74, 4.79] | -2.22 [-3.66, -0.79] | raw 10 | 0.000 |
| nll_lr1e-3_e1 | 7.11 [6.29, 7.93] | 5.26 [4.33, 6.20] | -1.84 [-2.35, -1.34] | raw 10 | 0.003 |
| nll_lr1e-3_e10 | 22.34 [20.07, 24.60] | 14.57 [7.73, 21.42] | -7.76 [-13.71, -1.82] | raw 10 | 0.001 |
| nll_lr1e-2_e10 | 42.71 [38.12, 47.30] | 20.37 [8.30, 32.43] | -22.35 [-34.68, -10.01] | raw 10 | 0.000 |

True-best model picked, out of 10 seeds, and mean regret in CTR points:

| scorer | hits | regret |
|---|---:|---:|
| rule | 9 | 2.03 |
| m1 | 1 | 21.58 |
| m10 | 1 | 20.34 |
| m100 | 4 | 10.19 |
| raw | 9 | 2.03 |

Mean absolute error of each fixed clip against the true greedy value, percentage points:

| clip | init | trained |
|---|---:|---:|
| m1 | 0.68 | 13.24 |
| m10 | 0.68 | 12.59 |
| m100 | 0.68 | 11.58 |
| raw | 0.68 | 10.50 |

