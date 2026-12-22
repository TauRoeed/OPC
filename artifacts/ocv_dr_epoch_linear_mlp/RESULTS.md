# Per-epoch DR clip selection

Policy class: linear+mlp.
10 trials. Each epoch tries caps 100, 10, and 1 from the same weights
and keeps the step with the highest unclipped DR value on the holdout.
The fixed rows train with one cap for every epoch.

Oracle greedy CTR, percentage points. The interval is a two-sided 95% t interval across trials.

## gamma = 0

| method | mean [95% CI] |
|---|---:|
| select | 28.97 [28.72, 29.23] |
| m100 | 26.22 [25.98, 26.46] |
| m10 | 27.93 [27.63, 28.22] |
| m1 | 28.95 [28.71, 29.19] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | 2.75 [2.52, 2.99] |
| select - m10 | 1.05 [0.92, 1.17] |
| select - m1 | 0.02 [-0.04, 0.09] |

## gamma = 1

| method | mean [95% CI] |
|---|---:|
| select | 28.65 [28.05, 29.24] |
| m100 | 28.30 [27.35, 29.25] |
| m10 | 28.99 [28.33, 29.65] |
| m1 | 27.16 [26.50, 27.81] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | 0.35 [-0.23, 0.93] |
| select - m10 | -0.34 [-0.59, -0.09] |
| select - m1 | 1.49 [1.12, 1.86] |

## gamma = 10

| method | mean [95% CI] |
|---|---:|
| select | 28.02 [23.64, 32.39] |
| m100 | 29.14 [25.19, 33.08] |
| m10 | 26.47 [23.09, 29.86] |
| m1 | 21.97 [20.41, 23.54] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | -1.12 [-3.10, 0.86] |
| select - m10 | 1.54 [-0.12, 3.21] |
| select - m1 | 6.04 [1.86, 10.22] |

## gamma = 100

| method | mean [95% CI] |
|---|---:|
| select | 20.55 [16.39, 24.72] |
| m100 | 25.20 [22.23, 28.18] |
| m10 | 20.74 [17.81, 23.67] |
| m1 | 16.23 [13.97, 18.49] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | -4.65 [-9.44, 0.14] |
| select - m10 | -0.19 [-3.14, 2.76] |
| select - m1 | 4.32 [-0.34, 8.99] |

