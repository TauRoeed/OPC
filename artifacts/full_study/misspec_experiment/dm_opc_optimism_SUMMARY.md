# DM–OPC optimism correction — robust results

n=120 runs. Regret = vs best of `{opc,dm}` (reg2). Primary protocol: LOO-cell tune + seed-stratified bootstrap CI.

## In-sample (all 120) — fixed rules

| rule | hit2% | mean reg2 pp | o→d | d→o | DM% | F reg | N reg |
|---|---:|---:|---:|---:|---:|---:|---:|
| hyb_opt01 | 75.0 | +0.116 | 20 | 10 | 52 | +0.075 | +0.174 |
| hyb002 | 74.2 | +0.117 | 21 | 10 | 52 | +0.075 | +0.177 |
| hyb_opt00 | 74.2 | +0.117 | 21 | 10 | 52 | +0.075 | +0.177 |
| hyb_opt025 | 75.0 | +0.122 | 17 | 13 | 47 | +0.075 | +0.187 |
| boot_lcb00 | 74.2 | +0.123 | 21 | 10 | 52 | +0.086 | +0.174 |
| boot_lcb05 | 73.3 | +0.142 | 17 | 15 | 45 | +0.103 | +0.197 |
| hyb_opt05 | 72.5 | +0.161 | 12 | 21 | 36 | +0.075 | +0.282 |
| boot_lcb10 | 65.8 | +0.185 | 14 | 27 | 32 | +0.152 | +0.232 |
| hyb_opt10 | 70.0 | +0.203 | 8 | 28 | 27 | +0.075 | +0.383 |
| soft | 66.7 | +0.206 | 28 | 12 | 57 | +0.227 | +0.177 |
| soft_lcb00_opt00 | 66.7 | +0.206 | 28 | 12 | 57 | +0.227 | +0.177 |
| boot_p10 | 63.3 | +0.213 | 13 | 31 | 28 | +0.152 | +0.297 |
| soft_lcb05_opt00 | 65.0 | +0.218 | 26 | 16 | 52 | +0.245 | +0.181 |
| soft_lcb1645_opt00 | 61.7 | +0.227 | 18 | 28 | 35 | +0.213 | +0.247 |
| soft_lcb10_opt00 | 64.2 | +0.233 | 23 | 20 | 46 | +0.253 | +0.207 |
| soft_lcb196_opt00 | 59.2 | +0.234 | 17 | 32 | 31 | +0.213 | +0.264 |
| boot_lcb1645 | 59.2 | +0.242 | 12 | 37 | 22 | +0.170 | +0.342 |
| boot_lcb196 | 58.3 | +0.251 | 11 | 39 | 20 | +0.170 | +0.365 |
| soft_lcb05_opt10 | 59.2 | +0.271 | 8 | 41 | 16 | +0.186 | +0.390 |
| soft_lcb1645_opt10 | 58.3 | +0.274 | 5 | 45 | 10 | +0.184 | +0.401 |
| soft_lcb00_opt10 | 60.8 | +0.277 | 11 | 36 | 22 | +0.202 | +0.383 |
| soft_lcb10_opt10 | 58.3 | +0.280 | 7 | 43 | 13 | +0.201 | +0.391 |
| soft_lcb196_opt10 | 56.7 | +0.280 | 4 | 48 | 7 | +0.195 | +0.399 |

## Leave-one-cell-out tuned

| family | OOS hit2% | OOS reg2 | o→d | d→o | chosen hps |
|---|---:|---:|---:|---:|---|
| hyb_dm_opt | 74.2 | +0.125 | 20 | 11 | {'01': 11, '025': 1} |
| boot_lcb | 74.2 | +0.123 | 21 | 10 | {'00': 12} |
| soft_lcb1+opt | 60.8 | +0.282 | 21 | 26 | {'00': 11, '10': 1} |
| soft_lcb0.5+opt | 65.0 | +0.218 | 26 | 16 | {'00': 12} |
| soft_lcb0+opt | 66.7 | +0.206 | 28 | 12 | {'00': 12} |
| soft_lcb1.645+opt | 61.7 | +0.227 | 18 | 28 | {'00': 12} |

## Bootstrap CI on mean reg2 (cell-stratified, B=2000)

| rule | mean | 95% CI | o→d |
|---|---:|---|---:|
| hyb002 | +0.117 | [+0.076, +0.161] | 21 |
| soft | +0.206 | [+0.150, +0.262] | 28 |
| boot_p10 | +0.213 | [+0.158, +0.272] | 13 |
| boot_lcb10 | +0.186 | [+0.137, +0.238] | 14 |
| boot_lcb1645 | +0.242 | [+0.189, +0.301] | 12 |
| hyb_opt01 | +0.115 | [+0.075, +0.159] | 20 |
| hyb_opt025 | +0.122 | [+0.078, +0.171] | 17 |

## Verdict

- Control `hyb002`: hit2=74.2%, reg2=+0.117, OPC→DM=21.
- Best LOO family by regret: **boot_lcb** → always picks `c=0` (≡ hyb); OOS reg2=+0.123, OPC→DM=21.
- Mild `hyb_opt λ=0.1`: in-sample wash (reg2 +0.116, o→d 20); LOO mostly picks λ=0.1 but OOS reg2=+0.125 (not better).
- Aggressive bootstrap LCB / soft+opt: fewer OPC→DM but **more** DM→OPC and **worse** regret.
- Protocol pass (reg ≤ hyb+0.05 **and** fewer OPC→DM): **NO** — **keep `hyb002`**.
- DM soft optimism is real; correcting it with these OPE-only knobs does not improve deploy regret under LOO.

