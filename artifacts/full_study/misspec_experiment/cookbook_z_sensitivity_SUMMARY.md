# Stage-1 z sensitivity (MVP n=120 rescore)

ABSTAIN' = (|Δ| ≤ z·se) ∨ confirm_flip. Downstream ship rule unchanged in this table
(counts only how Stage-1 gate membership changes).

| z | n_abstain | ABSTAIN rate | overlap w/ locked z=1 | new ABSTAIN | lost ABSTAIN |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 35 | 29.2% | 35 | 0 | 27 |
| 0.75 | 45 | 37.5% | 45 | 0 | 17 |
| 1 | 62 | 51.7% | 62 | 0 | 0 |
| 1.28 | 71 | 59.2% | 62 | 9 | 0 |
| 1.5 | 81 | 67.5% | 62 | 19 | 0 |
| 2 | 90 | 75.0% | 62 | 28 | 0 |

## W0_smallN note
At locked z=1 many W0_smallN rows ABSTAIN then keep-DM; lowering z may convert some
to DR/OPC when point-pick is OPC. This file only reports gate membership — ship-regret
rescore needs full doctrine recompute (deferred).

- z=0.5: W0_smallN ABSTAIN=12/10; non-ABSTAIN point-OPC ships eligible=15
- z=1: W0_smallN ABSTAIN=23/10; non-ABSTAIN point-OPC ships eligible=7
- z=1.5: W0_smallN ABSTAIN=28/10; non-ABSTAIN point-OPC ships eligible=2
