# Per-epoch DR clip selection

Policy class: linear.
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
| select | 28.99 [28.73, 29.25] |
| m100 | 26.97 [26.70, 27.23] |
| m10 | 28.25 [28.00, 28.49] |
| m1 | 28.95 [28.69, 29.20] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | 2.02 [1.79, 2.26] |
| select - m10 | 0.74 [0.60, 0.89] |
| select - m1 | 0.04 [-0.00, 0.09] |

## gamma = 1

| method | mean [95% CI] |
|---|---:|
| select | 28.26 [27.45, 29.07] |
| m100 | 28.16 [27.43, 28.89] |
| m10 | 28.60 [28.03, 29.16] |
| m1 | 26.81 [26.19, 27.43] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | 0.10 [-0.29, 0.48] |
| select - m10 | -0.33 [-0.74, 0.07] |
| select - m1 | 1.45 [0.88, 2.02] |

## gamma = 10

| method | mean [95% CI] |
|---|---:|
| select | 22.43 [20.17, 24.70] |
| m100 | 27.02 [24.26, 29.77] |
| m10 | 25.99 [23.02, 28.96] |
| m1 | 22.20 [20.64, 23.75] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | -4.58 [-7.50, -1.66] |
| select - m10 | -3.56 [-6.55, -0.57] |
| select - m1 | 0.24 [-2.43, 2.90] |

## gamma = 100

| method | mean [95% CI] |
|---|---:|
| select | 21.28 [19.34, 23.23] |
| m100 | 23.73 [20.95, 26.51] |
| m10 | 21.54 [19.01, 24.08] |
| m1 | 15.49 [12.55, 18.42] |

Paired difference, selection minus the fixed cap, same trials.

| contrast | mean [95% CI] |
|---|---:|
| select - m100 | -2.45 [-4.31, -0.59] |
| select - m10 | -0.26 [-1.91, 1.38] |
| select - m1 | 5.79 [1.97, 9.61] |

