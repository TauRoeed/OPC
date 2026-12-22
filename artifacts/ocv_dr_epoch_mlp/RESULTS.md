# Per-epoch DR clip selection

Policy class: mlp.
10 trials. Each epoch tries caps 100, 10, and 1 from the same weights
and keeps the step with the highest unclipped DR value on the holdout.
The fixed rows train with one cap for every epoch.

Oracle greedy CTR, percentage points. The interval is a two-sided 95% t interval across trials.

## gamma = 0

| method | mean [95% CI] |
|---|---:|
| select | 28.54 [27.82, 29.26] |
| m100 | 26.17 [25.88, 26.46] |
| m10 | 27.94 [27.72, 28.16] |
| m1 | 28.78 [28.51, 29.06] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | 2.37 [1.75, 2.99] |
| select - m10 | 0.60 [0.07, 1.14] |
| select - m1 | -0.24 [-0.81, 0.32] |

## gamma = 1

| method | mean [95% CI] |
|---|---:|
| select | 28.38 [27.79, 28.98] |
| m100 | 27.61 [26.50, 28.72] |
| m10 | 28.74 [28.09, 29.39] |
| m1 | 27.06 [26.36, 27.77] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | 0.77 [-0.04, 1.59] |
| select - m10 | -0.35 [-0.78, 0.07] |
| select - m1 | 1.32 [0.97, 1.67] |

## gamma = 10

| method | mean [95% CI] |
|---|---:|
| select | 26.76 [22.94, 30.58] |
| m100 | 28.44 [24.97, 31.91] |
| m10 | 26.15 [22.87, 29.42] |
| m1 | 21.81 [20.59, 23.04] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | -1.68 [-3.68, 0.32] |
| select - m10 | 0.62 [-0.65, 1.88] |
| select - m1 | 4.95 [1.30, 8.60] |

## gamma = 100

| method | mean [95% CI] |
|---|---:|
| select | 18.24 [14.49, 21.98] |
| m100 | 23.56 [19.12, 28.01] |
| m10 | 19.61 [15.04, 24.17] |
| m1 | 16.32 [13.73, 18.90] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | -5.32 [-8.37, -2.28] |
| select - m10 | -1.37 [-3.36, 0.62] |
| select - m1 | 1.92 [-0.96, 4.81] |

