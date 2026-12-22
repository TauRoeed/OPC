# Artifact catalog — paths another agent must know

**Host paths are absolute under** `/home/roee/git-repos/OPC/`  
**Generated:** 2026-12-01 Asia/Jerusalem  

Run directories are large and usually **not** in git. They live on the machine under `artifacts/full_study/run_*`.

---

## A. Handoff package (this folder)

| File | Purpose |
|---|---|
| `AGENT_CONTINUATION_BRIEF.md` | **Start here** — full operational context |
| `ARTIFACT_CATALOG.md` | This file |
| `run_tag_inventory.json` | Machine scan of run tags + seed completion |
| `kuai_full_p1_report.txt` | Kuai absolute CTR + DiDs |
| `hybrid_still_need_20261201.txt` | Incomplete hybrid tags at launch of reclaim |
| `incomplete_tags_to_reclaim.txt` | Earlier reclaim list (may be stale; prefer recount) |
| `LIVE_STATUS_SNAPSHOT.md` | GPU/job snapshot at handoff |

---

## B. Explanation / protocol / results docs

All under `artifacts/full_study/misspec_experiment/` unless noted.

### Must-read
- `NOTE_scaling_conclusions.{md,tex,pdf}`
- `NOTE_ess_opc_usability.{md,tex,pdf}`
- `PROTOCOL_LOCKED_scaling_phase2.md`
- `PROTOCOL_LOCKED_capacity_x_N.md`
- `SCALING_LAWS_RUN_PLAN.md`
- `PROTOCOL_DRAFT_scaling_laws.md`
- `WALKTHROUGH.md`
- `MISSPEC_FRAMING.md`
- `MISSPEC_FULL_REPORT.{md,pdf}`
- `PLANE_TRIP_REPORT.{md,pdf}`
- `FULL_HYBRID_GRID.md`
- `FAMILIES_EXPLAINED.md`
- `SOFTAND_SOFTTHRESH_EXPLAINED.md` (+ pdf)
- `misspec_results_summary.{tex,pdf}`
- `NOTE_mlsize_was_wrong_path.md`

### Drivers (shell)
- `run_scaling_phase1.sh`, `run_scaling_phase1_fill.sh`
- `run_scaling_capacity_x_N.sh`, `_tier2.sh`, `_tier3.sh`
- `run_scaling_phase2.sh`, `run_scaling_phase2_fill.sh`
- `run_full_hybrid_grid.sh`
- `run_capacity_confirm.sh`, `run_capacity_trial.sh`
- `analyze_phase1_did.py`, `analyze_kuai_full_p1.py`, `analyze_hybrid_by_cell.py`
- `build_hybrid_results_pdf.py`

### Results caches
- `kuai_full_p1_results/` — report.txt, summary.json, arm_values.csv
- `logs/results_watch_baseline.json` — hybrid completion snapshot (2026-11-30)
- `logs/*.status` — live job status

### Git branch `pdf`
Phone PDFs mirrored for reading: misspec summaries, ESS note, scaling conclusions, walkthrough, etc.

---

## C. Run-tag taxonomy

Pattern: `artifacts/full_study/run_<tag>/`

### Scaling (nested prefixes)
| Tag | Seeds | N ladder | Status |
|---|---|---|---|
| `scale_p1_rstar_g0` | 100–104 | ≤400k densified | done |
| `scale_p1_rstar_g0.5` | 100–104 | ≤400k densified | done |
| `scale_p1_rstar_g2` | 100–104 | ≤400k densified | done |
| `scale_p1_wellspec` | 100–104 | ≤400k densified | done |
| `scale_cap_rstar_g0.5_mlp256` | 100–104 | capacity | done |
| `scale_cap_rstar_g2_mlp256` | 100–104 | capacity | done |
| `scale_cap_rstar_g0_mlp256` | 100–104 | capacity | done |
| `scale_cap_rstar_g0.5_mlp64` | 100–104 | capacity | done |
| `scale_p2_rstar_g{0,0.5,2}` | 300–309 | Phase2a | **in flight** |
| `scale_p2_st15_g{0,0.5,2}` | 300–309 | Phase2a SoftThresh | **in flight** |
| `scale_a4_rstar_g2` | 100–102 | HPO evidence only | done (do not splice) |
| `scale_a3a_g0` | partial | aborted huge-N | ignore |

### Capacity confirm (fixed N=100k, n=40)
`nlres_cap_{rstar,softand,st15}_g{0,0.5,1,2,10}_mlp{64,256}` — 30 tags done.

### Hybrid grid
`nlres_grid_<dskey>_<rstar|softand|softthresh>_g<γ>`  
dskey ∈ {anime, myket?, kuairand_full, kuairand_ml, kuairec_full, …}  
Seeds 300–339 target; methods include hybrid_seq_f{0.25,0.5,0.75,adapt}.

### Kuai full Phase-1
`nlres_p1_kuairand_full_rstar_g{0,0.5}`  
`nlres_p1_kuairec_full_rstar_g{0,0.5}`  
Methods: opc, nll, nll_dr, hybrid_seq_f0.5, cause, blob.

### Other confirmatory
`nlres_p1_*`, `nlres_h1_rstar_f05*` — see inventory JSON.

---

## D. Embeddings / data

- Full catalogs: `BPR/embeddings` (never prefer `embeddings_mlsize` for primary claims)
- Datasets: ml, anime, myket, kuairand, kuairec (and `_ml` / `_full` variants in tags)

---

## E. What is intentionally absent from git

- Full `run_*` trees (GB–TB scale) — on host disk only  
- Raw Optuna trial dumps inside seed dirs  
- Docker image layers (`opc:gpu`)  

Successor agents on the same host can read them directly via paths above.
