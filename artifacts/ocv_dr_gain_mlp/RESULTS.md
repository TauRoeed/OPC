# Per-epoch DR clip selection

Policy class: mlp.
10 trials. Each epoch tries caps 100, 10, and 1 from the same weights.
The gain is the unclipped DR value of the step minus the value of the weights it left.
100 variance-proportional splits put the clipped gain on one side and the
unclipped gain on the other. The score is the lower t bound of the unclipped gain
on the complement (one-sided 95%). A non-positive bound keeps the previous weights.
ESS floor 0.01. The fixed rows train with one cap for every epoch.

Oracle greedy CTR, percentage points. The interval is a two-sided 95% t interval across trials.

## gamma = 0

| method | mean [95% CI] |
|---|---:|
| select | 28.72 [28.31, 29.13] |
| m100 | 26.17 [25.88, 26.46] |
| m10 | 27.94 [27.72, 28.16] |
| m1 | 28.78 [28.51, 29.06] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | 2.55 [2.22, 2.88] |
| select - m10 | 0.78 [0.56, 1.01] |
| select - m1 | -0.06 [-0.32, 0.20] |

## gamma = 1

| method | mean [95% CI] |
|---|---:|
| select | 27.97 [27.28, 28.66] |
| m100 | 27.61 [26.50, 28.72] |
| m10 | 28.74 [28.09, 29.39] |
| m1 | 27.06 [26.36, 27.77] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | 0.36 [-0.32, 1.04] |
| select - m10 | -0.76 [-1.13, -0.40] |
| select - m1 | 0.91 [0.48, 1.33] |

## gamma = 10

| method | mean [95% CI] |
|---|---:|
| select | 21.87 [16.44, 27.30] |
| m100 | 28.44 [24.97, 31.91] |
| m10 | 26.15 [22.87, 29.42] |
| m1 | 21.81 [20.59, 23.04] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | -6.57 [-10.68, -2.47] |
| select - m10 | -4.28 [-8.16, -0.40] |
| select - m1 | 0.05 [-5.33, 5.44] |

## gamma = 100

| method | mean [95% CI] |
|---|---:|
| select | 20.13 [16.82, 23.44] |
| m100 | 23.56 [19.12, 28.01] |
| m10 | 19.61 [15.04, 24.17] |
| m1 | 16.32 [13.73, 18.90] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | -3.43 [-7.46, 0.59] |
| select - m10 | 0.52 [-3.19, 4.23] |
| select - m1 | 3.81 [0.83, 6.80] |

