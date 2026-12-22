# Within-family clip tuning

Greedy CTR, percentage points, mean over seeds.

## gamma = 0

| arm | greedy |
|---|---:|
| dr_value | 27.89 |
| ips_value | 27.36 |
| wide_value | 29.69 |
| dr_raw | 27.08 |
| dr_m100 | 27.55 |
| dr_m10 | 28.74 |
| dr_m1 | 29.48 |
| ips_raw | 27.03 |
| ips_m100 | 27.43 |
| ips_m10 | 28.97 |
| ips_m1 | 30.18 |
| dm_c1 | 29.70 |

dr_value: resolved 30/30; trained raw 33%, m100 30%, m10 23%, m1 13%.
ips_value: resolved 30/30; trained m100 50%, raw 47%, m1 3%.
wide_value: resolved 30/30; trained c10 40%, c0.1 33%, c1 23%, m1 3%.

## gamma = 100

| arm | greedy |
|---|---:|
| dr_value | 23.57 |
| ips_value | 26.58 |
| wide_value | 18.46 |
| dr_raw | 27.61 |
| dr_m100 | 27.98 |
| dr_m10 | 22.19 |
| dr_m1 | 18.85 |
| ips_raw | 26.91 |
| ips_m100 | 26.47 |
| ips_m10 | 23.57 |
| ips_m1 | 9.82 |
| dm_c1 | 18.66 |

dr_value: resolved 5/30; trained raw 40%, m1 40%, m10 20%.
ips_value: resolved 8/30; trained raw 75%, m1 25%.
wide_value: resolved 3/30; trained c0.1 67%, c10 33%.

