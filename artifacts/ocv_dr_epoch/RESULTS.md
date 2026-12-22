# Per-epoch DR clip selection

10 trials. Each epoch tries caps 100, 10, and 1 from the same weights
and keeps the step with the highest unclipped DR value on the holdout.
The fixed rows train with one cap for every epoch.

Oracle greedy CTR, percentage points. The interval is a two-sided 95% t interval across trials.

## gamma = 0

| method | mean [95% CI] |
|---|---:|
| select | 28.97 [28.72, 29.23] |
| m100 | 26.97 [26.70, 27.23] |
| m10 | 28.25 [28.00, 28.49] |
| m1 | 28.95 [28.69, 29.20] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | 2.01 [1.77, 2.24] |
| select - m10 | 0.73 [0.59, 0.87] |
| select - m1 | 0.03 [-0.01, 0.07] |

## gamma = 1

| method | mean [95% CI] |
|---|---:|
| select | 28.32 [27.53, 29.11] |
| m100 | 28.16 [27.43, 28.89] |
| m10 | 28.60 [28.03, 29.16] |
| m1 | 26.81 [26.19, 27.43] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | 0.15 [-0.12, 0.43] |
| select - m10 | -0.28 [-0.60, 0.05] |
| select - m1 | 1.51 [1.01, 2.01] |

## gamma = 10

| method | mean [95% CI] |
|---|---:|
| select | 27.28 [23.56, 30.99] |
| m100 | 27.02 [24.26, 29.77] |
| m10 | 25.99 [23.02, 28.96] |
| m1 | 22.20 [20.64, 23.75] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | 0.26 [-1.22, 1.74] |
| select - m10 | 1.28 [-0.40, 2.97] |
| select - m1 | 5.08 [1.84, 8.32] |

## gamma = 100

| method | mean [95% CI] |
|---|---:|
| select | 21.95 [19.30, 24.59] |
| m100 | 23.73 [20.95, 26.51] |
| m10 | 21.54 [19.01, 24.08] |
| m1 | 15.49 [12.55, 18.42] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | -1.79 [-3.32, -0.25] |
| select - m10 | 0.40 [-1.23, 2.04] |
| select - m1 | 6.46 [1.98, 10.94] |

