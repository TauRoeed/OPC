# Per-epoch DR clip selection

Policy class: linear+mlp.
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
| select | 28.94 [28.69, 29.18] |
| m100 | 26.22 [25.98, 26.46] |
| m10 | 27.93 [27.63, 28.22] |
| m1 | 28.95 [28.71, 29.19] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | 2.71 [2.49, 2.94] |
| select - m10 | 1.01 [0.86, 1.16] |
| select - m1 | -0.01 [-0.10, 0.08] |

## gamma = 1

| method | mean [95% CI] |
|---|---:|
| select | 28.31 [27.82, 28.80] |
| m100 | 28.30 [27.35, 29.25] |
| m10 | 28.99 [28.33, 29.65] |
| m1 | 27.16 [26.50, 27.81] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | 0.01 [-0.80, 0.82] |
| select - m10 | -0.68 [-1.14, -0.23] |
| select - m1 | 1.15 [0.72, 1.59] |

## gamma = 10

| method | mean [95% CI] |
|---|---:|
| select | 22.04 [18.21, 25.87] |
| m100 | 29.14 [25.19, 33.08] |
| m10 | 26.47 [23.09, 29.86] |
| m1 | 21.97 [20.41, 23.54] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | -7.10 [-12.49, -1.71] |
| select - m10 | -4.43 [-9.24, 0.37] |
| select - m1 | 0.07 [-4.32, 4.46] |

## gamma = 100

| method | mean [95% CI] |
|---|---:|
| select | 21.15 [19.38, 22.92] |
| m100 | 25.20 [22.23, 28.18] |
| m10 | 20.74 [17.81, 23.67] |
| m1 | 16.23 [13.97, 18.49] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | -4.05 [-6.50, -1.60] |
| select - m10 | 0.41 [-2.84, 3.66] |
| select - m1 | 4.92 [2.16, 7.69] |

