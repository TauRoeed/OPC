# Live status snapshot

**Timestamp:** 2026-12-01 13:05 Asia/Jerusalem  
**Host:** tzag  

## GPU assignment
| GPU | Job |
|---|---|
| 0 | Hybrid reclaim — `nlres_grid_kuairec_full_softand_g0.75` (started 12:01) |
| 1 | Phase2a R\* — `scale_p2_rstar_g2` (started 12:13) |
| 2 | Phase2a SoftThresh — `scale_p2_st15_g2` (started 12:13) |
| 3 | idle |

## Hybrid incomplete at reclaim start (refresh by recount)
See `hybrid_still_need_20261201.txt`. Inventory scan at handoff: **178/192** hybrid tags at ≥40 seeds; **14** still short.

## Scaling Phase2 progress (early)
`run_tag_inventory.json` showed `scale_p2_rstar_g2` and `scale_p2_st15_g2` already creating seed dirs shortly after launch.

## Monitor
```bash
cat /tmp/gpu-cpu-monitor/status.txt
cat artifacts/full_study/misspec_experiment/logs/scaling_phase2_rstar.status
cat artifacts/full_study/misspec_experiment/logs/scaling_phase2_softthresh.status
cat artifacts/full_study/misspec_experiment/logs/full_hybrid_grid.status
```
