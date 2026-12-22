# IPS clip tuning, half holdout, lower t bound

The logged sample is split once into equal learning and holdout halves.
Every gradient step uses only the learning rows.
Each epoch scores caps 100, 10, and 1 on the holdout with 100 rounds.
Raw IPS is the validator and a trained control. It is not a candidate.
The chosen clip maximizes the lower one-sided 95% t bound
on the negative squared loss. With 100 rounds the critical value is 1.660
on 99 degrees of freedom.

Greedy CTR, percentage points, mean over seeds.

## gamma = 0

| arm | greedy |
|---|---:|
| ips_value | 27.54 |
| ips_raw | 26.59 |
| ips_m100 | 27.39 |
| ips_m10 | 28.74 |
| ips_m1 | 30.18 |

ips_value: resolved 30/30; trained m100 73%, m10 20%, m1 7%.

## gamma = 100

| arm | greedy |
|---|---:|
| ips_value | 25.13 |
| ips_raw | 25.05 |
| ips_m100 | 25.20 |
| ips_m10 | 21.77 |
| ips_m1 | 9.85 |

ips_value: resolved 23/30; trained m100 96%, m1 4%.

