# IPS clip tuning, half holdout, lower t bound

The logged sample is split once into equal learning and holdout halves.
Every gradient step uses only the learning rows.
Each epoch scores the clips on the holdout with 100 rounds.
The chosen clip maximizes the lower one-sided 95% t bound
on the negative squared loss. With 100 rounds the critical value is 1.660
on 99 degrees of freedom.

Greedy CTR, percentage points, mean over seeds.

## gamma = 0

| arm | greedy |
|---|---:|
| ips_value | 26.82 |
| ips_raw | 26.59 |
| ips_m100 | 27.39 |
| ips_m10 | 28.74 |
| ips_m1 | 30.18 |

ips_value: resolved 30/30; trained raw 77%, m10 13%, m1 7%, m100 3%.

## gamma = 100

| arm | greedy |
|---|---:|
| ips_value | 25.34 |
| ips_raw | 25.05 |
| ips_m100 | 25.20 |
| ips_m10 | 21.77 |
| ips_m1 | 9.85 |

ips_value: resolved 23/30; trained m100 52%, raw 43%, m1 4%.

