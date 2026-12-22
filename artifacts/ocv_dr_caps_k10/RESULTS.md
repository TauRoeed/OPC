# DR clip tuning, half holdout, lower t bound

The logged sample is split once into equal learning and holdout halves.
Every gradient step uses only the learning rows.
Each epoch scores caps 100, 10, and 1 on the holdout with 10 rounds.
Raw DR is the validator and a trained control. It is not a candidate.
The chosen clip maximizes the lower one-sided 95% t bound
on the negative squared loss. With 10 rounds the critical value is 1.833
on 9 degrees of freedom.

Greedy CTR, percentage points, mean over seeds.

## gamma = 0

| arm | greedy |
|---|---:|
| dr_value | 29.12 |
| dr_raw | 26.18 |
| dr_m100 | 26.97 |
| dr_m10 | 28.32 |
| dr_m1 | 29.17 |

dr_value: resolved 30/30; trained m1 93%, m10 3%, m100 3%.

## gamma = 1

| arm | greedy |
|---|---:|
| dr_value | 29.28 |
| dr_raw | 28.48 |
| dr_m100 | 29.20 |
| dr_m10 | 29.16 |
| dr_m1 | 27.19 |

dr_value: resolved 30/30; trained m100 43%, m10 30%, m1 27%.

## gamma = 10

| arm | greedy |
|---|---:|
| dr_value | 24.17 |
| dr_raw | 25.70 |
| dr_m100 | 27.07 |
| dr_m10 | 23.91 |
| dr_m1 | 20.75 |

dr_value: resolved 17/30; trained m100 71%, m10 18%, m1 12%.

## gamma = 100

| arm | greedy |
|---|---:|
| dr_value | 24.13 |
| dr_raw | 26.64 |
| dr_m100 | 26.13 |
| dr_m10 | 23.25 |
| dr_m1 | 19.64 |

dr_value: resolved 21/30; trained m100 62%, m10 19%, m1 19%.

