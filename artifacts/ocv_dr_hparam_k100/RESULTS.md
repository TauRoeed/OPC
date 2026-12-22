# DR clip as a hyperparameter

The logged sample is split once into equal learning and holdout halves.
Caps 100, 10, and 1 are trained on the learning rows. No uncapped policy is trained.
Each finished policy is scored by its DR value on 100 holdout folds.
The chosen cap has the largest lower one-sided 95% t bound.
With 100 folds the critical value is 1.660 on 99 degrees of freedom.

Oracle greedy CTR, percentage points, mean over seeds.

## gamma = 0

| cap | greedy | selected |
|---|---:|---:|
| m100 | 26.83 | 0/3 |
| m10 | 28.30 | 0/3 |
| m1 | 29.17 | 3/3 |

Selected greedy by seed: 100 m1 29.40, 101 m1 29.04, 102 m1 29.07.

## gamma = 1

| cap | greedy | selected |
|---|---:|---:|
| m100 | 29.23 | 0/3 |
| m10 | 29.25 | 2/3 |
| m1 | 27.20 | 1/3 |

Selected greedy by seed: 100 m10 29.53, 101 m10 28.77, 102 m1 27.16.

## gamma = 10

| cap | greedy | selected |
|---|---:|---:|
| m100 | 27.27 | 2/3 |
| m10 | 23.79 | 0/3 |
| m1 | 20.80 | 1/3 |

Selected greedy by seed: 100 m100 29.21, 101 m1 21.88, 102 m100 28.49.

## gamma = 100

| cap | greedy | selected |
|---|---:|---:|
| m100 | 26.11 | 2/3 |
| m10 | 23.44 | 1/3 |
| m1 | 19.71 | 0/3 |

Selected greedy by seed: 100 m100 26.28, 101 m10 24.90, 102 m100 26.16.

