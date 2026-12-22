# IPS clip tuning, half holdout, lower t bound

The logged sample is split once into equal learning and holdout halves.
Every gradient step uses only the learning rows.
Each epoch scores the clips on the holdout with 10 rounds.
The chosen clip maximizes the lower one-sided 95% t bound
on the negative squared loss. With 10 rounds the critical value is 1.833
on 9 degrees of freedom.

Greedy CTR, percentage points, mean over seeds.

## gamma = 0

| arm | greedy |
|---|---:|
| ips_value | 27.42 |
| ips_raw | 26.59 |
| ips_m100 | 27.39 |
| ips_m10 | 28.74 |
| ips_m1 | 30.18 |

ips_value: resolved 30/30; trained raw 63%, m10 17%, m1 13%, m100 7%.

## gamma = 100

| arm | greedy |
|---|---:|
| ips_value | 25.18 |
| ips_raw | 25.05 |
| ips_m100 | 25.20 |
| ips_m10 | 21.77 |
| ips_m1 | 9.85 |

ips_value: resolved 24/30; trained raw 50%, m100 42%, m1 8%.

