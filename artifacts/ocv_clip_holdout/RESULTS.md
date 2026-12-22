# Within-family clip tuning on a holdout

The logged sample is split once into 80% learning rows and 20% holdout.
The reward model and every gradient step use only the learning rows.
Clip and penalty choices are scored only on the holdout.

Greedy CTR, percentage points, mean over seeds.

## gamma = 0

| arm | greedy |
|---|---:|
| dr_value | 29.32 |
| ips_value | 28.13 |
| wide_value | 29.49 |
| dr_raw | 26.91 |
| dr_m100 | 27.42 |
| dr_m10 | 28.74 |
| dr_m1 | 29.47 |
| ips_raw | 26.66 |
| ips_m100 | 27.39 |
| ips_m10 | 28.87 |
| ips_m1 | 30.18 |
| dm_c1 | 29.65 |

dr_value: resolved 30/30; trained m1 70%, raw 17%, m10 13%.
ips_value: resolved 30/30; trained raw 53%, m10 43%, m1 3%.
wide_value: resolved 30/30; trained m1 33%, c0.1 27%, c1 20%, m10 10%, c10 7%, raw 3%.

## gamma = 100

| arm | greedy |
|---|---:|
| dr_value | 21.33 |
| ips_value | 25.82 |
| wide_value | 19.21 |
| dr_raw | 26.68 |
| dr_m100 | 26.69 |
| dr_m10 | 23.29 |
| dr_m1 | 19.01 |
| ips_raw | 25.57 |
| ips_m100 | 25.83 |
| ips_m10 | 23.23 |
| ips_m1 | 9.84 |
| dm_c1 | 18.64 |

dr_value: resolved 9/30; trained m100 56%, m1 33%, raw 11%.
ips_value: resolved 30/30; trained m100 53%, raw 40%, m1 7%.
wide_value: resolved 8/30; trained c10 25%, c0.1 25%, m1 25%, m100 12%, m10 12%.

