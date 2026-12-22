# DR clip tuning, half holdout, lower t bound

The logged sample is split once into equal learning and holdout halves.
Every gradient step uses only the learning rows.
Each epoch scores caps 100, 10, and 1 on the holdout with 100 rounds.
Raw DR is the validator and a trained control. It is not a candidate.
The chosen clip maximizes the lower one-sided 95% t bound
on the negative squared loss. With 100 rounds the critical value is 1.660
on 99 degrees of freedom.

Greedy CTR, percentage points, mean over seeds.

## gamma = 0

| arm | greedy |
|---|---:|
| dr_value | 29.18 |
| dr_raw | 26.18 |
| dr_m100 | 26.97 |
| dr_m10 | 28.32 |
| dr_m1 | 29.17 |

dr_value: resolved 30/30; trained m1 93%, m100 3%, m10 3%.

## gamma = 100

| arm | greedy |
|---|---:|
| dr_value | 23.99 |
| dr_raw | 26.64 |
| dr_m100 | 26.13 |
| dr_m10 | 23.25 |
| dr_m1 | 19.64 |

dr_value: resolved 22/30; trained m100 73%, m1 23%, m10 5%.

