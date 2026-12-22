# Full hybrid_seq grid (in flight)

**Methods:** `opc`, `nll`, `hybrid_seq_f0.25`, `hybrid_seq_f0.5`, `hybrid_seq_f0.75`, `hybrid_seq_adapt`  
(adapt = val-NLL plateau, patience=2, f∈[0.25,0.75])

**Misspec:** R*, SoftAND*, SoftThresh τ=1.5  

**γ:** 0, 0.25, 0.5, 0.75, 1, 2, 4, 10, 100 (+ anime 0.6)

**Datasets:** ml; anime; myket; kuairand/kuairec full (`BPR/embeddings`); kuairand/kuairec mlsize (`embeddings_mlsize`, kuairec amp=0.75)

**Seeds:** 300–339 (n=40) · **192 cells** · tags `nlres_grid_{dskey}_{kind}_g{γ}`

**Workers:**
- GPU 2–3 + CPU: full grid (`run_full_hybrid_grid.sh`)
- GPU 0–1: SoftAND n40 catchup (g4→g10→g100); CPU SoftAND g2
- Supervisor restarts grid workers with `SKIP_BUILD_QUEUE=1` after first-cell jobs so truncated-queue EOF cannot drop remaining cells

Analyze discovers `nlres_grid_*` via `analyze_hybrid_by_cell.py`.
