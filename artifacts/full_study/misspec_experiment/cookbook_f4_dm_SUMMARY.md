# Cookbook F4 — SoftAND γ=2 with real DM arm

Tags: `cookbook_f4_softand_g2_lin`, `cookbook_f4_softand_g2_mlp64`.
bias=high, SoftAND γ=2, N=100k, seeds 300–309, methods `{nll,opc,dm}`.

## Acceptance

| bar | result |
|---|---|
| mlp-DM > lin-OPC ≥7/10 | FAIL (2/10) |
| mlp-NLL > lin-OPC ≥7/10 | PASS (10/10) |
| mlp best-ETO > lin-OPC ≥7/10 | PASS (10/10) |
| mlp menu DM-win (vs OPC) ≥70% | FAIL (0%) |

## Mean greedy CTR

| rung | NLL | OPC | DM |
|---|---:|---:|---:|
| linear | 18.58% | 18.56% | 16.55% |
| mlp64 | 21.85% | 19.83% | 16.58% |

## Gaps (pp)

- mean OPC−NLL: lin -0.02, mlp -2.02
- mean OPC−DM:  lin +2.01, mlp +3.25
- mean DM lift lin→mlp: +0.03 pp; NLL lift: +3.27 pp
- mean mlp-DM − lin-OPC: -1.98 pp

## Menu {DM,OPC} picks

- linear: DM 2/10, OPC 8/10
- mlp64:  DM 0/10, OPC 10/10
- flip OPC→DM after widen: 0/10

## Per seed

| seed | lin NLL/OPC/DM | mlp NLL/OPC/DM | lin menu | mlp menu | mlpDM>linOPC |
|---:|---|---|---|---|---:|
| 300 | 18.3/18.5/17.5 | 19.8/19.3/17.4 | opc | opc | 0 |
| 301 | 19.0/17.6/17.7 | 20.6/18.1/18.1 | dm | opc | 1 |
| 302 | 22.5/21.8/19.4 | 23.5/22.9/19.2 | opc | opc | 0 |
| 303 | 17.0/18.4/13.1 | 22.4/18.5/13.4 | opc | opc | 0 |
| 304 | 18.5/18.0/14.1 | 21.6/19.8/14.0 | opc | opc | 0 |
| 305 | 17.0/18.7/17.2 | 23.0/20.3/17.5 | opc | opc | 0 |
| 306 | 17.6/17.6/16.4 | 19.8/19.0/16.3 | opc | opc | 0 |
| 307 | 16.2/15.9/13.7 | 19.0/18.0/14.0 | opc | opc | 0 |
| 308 | 19.3/18.1/18.4 | 21.4/19.1/18.5 | dm | opc | 1 |
| 309 | 20.2/20.9/18.0 | 27.5/23.1/17.5 | opc | opc | 0 |

## Verdict

**PARTIAL/FAIL** — see bars above.

Note: at linear @100k SoftAND γ=2 is often already ETO (DM/NLL); F4 still validates *widen helps vs lin OPC*.

