# Agent continuation brief — OPC misspec / scaling / hybrid

**Generated:** 2026-12-01 ~13:05 Asia/Jerusalem  
**Host:** `tzag` (48 cores, 4× RTX PRO 6000 ~96GiB)  
**Repo:** `https://github.com/TauRoeed/OPC`  
**Purpose:** Give a successor LLM full operational context without prior chat history.

**Read order:** this file → `ARTIFACT_CATALOG.md` → `NOTE_scaling_conclusions.md` → `NOTE_ess_opc_usability.md` → `WALKTHROUGH.md` → locked protocols as needed.

---

## 0. One-paragraph project state

We study **offline policy learning under controlled mean-function misspecification**: residual dial \(\gamma\) adds structured noise \(\phi\) on top of a bilinear truth; logger is frozen at \(\gamma{=}0\); learners are NLL, OPC/DR, and hybrid NLL→DR inside a locked class \(\mathcal{F}\) (usually linear). Primary score = **exact-greedy CTR %**. Scaling work maps crossover \(N^\star(\gamma)=\) first \(N\) where \(D=V_{\mathrm{OPC}}-V_{\mathrm{NLL}}\) crosses ≤0. Phase 0+1+capacity×N **done**. Phase 2a identifying ladders (seeds 300–309) **running**. Hybrid multi-ds grid ~178/192 with a light reclaim on GPU0. Kuai full-catalog Phase-1 (opc/nll/hybrid/cause/blob, n=20) **done**. Do **not** reopen catalog-geometry / mlsize paths.

---

## 1. Live machine / jobs (as of generation)

| GPU | Job | Notes |
|---|---|---|
| 0 | Hybrid reclaim `run_full_hybrid_grid.sh` WORKER_ID=reclaim0 | `GPU_MAX_WORKERS=2`; status `logs/full_hybrid_grid.status` |
| 1 | Scaling Phase2a R\* | `FAMILY=rstar`; tag `scale_p2_rstar_g*` |
| 2 | Scaling Phase2a SoftThresh | `FAMILY=softthresh`; tag `scale_p2_st15_g*` |
| 3 | free | keep free unless load is low |

Monitor: `/tmp/gpu-cpu-monitor/status.txt` (daemon `gpu-cpu-monitor.sh`).

Status files:
- `artifacts/full_study/misspec_experiment/logs/scaling_phase2_rstar.status`
- `artifacts/full_study/misspec_experiment/logs/scaling_phase2_softthresh.status`
- `artifacts/full_study/misspec_experiment/logs/full_hybrid_grid.status`

**Load rule:** prefer 1 worker/GPU for scaling; never steal all 4 GPUs; hybrid + 2 scaling streams is the current budget.

---

## 2. Scientific conclusions (locked numbers)

Full phone note: `NOTE_scaling_conclusions.{md,tex,pdf}` and `NOTE_ess_opc_usability.{md,tex,pdf}`.

### Scaling Phase 1 (linear, seeds 100–104, nested, n_trials=60)
- **Absolute** \(V_{\mathrm{OPC}}\) rises with \(N\); what flips is \(D\).
- \(N^\star\): γ=0 ∈(25k,50k]; γ=0.5 ∈(100k,200k]; γ=2 **none ≤400k** (D≈+5.55 @400k, CI LB>0).
- Wellspec: \(D\to0\) at large \(N\) (D(400k)=+0.26, not clear).
- A3-0: strong lik pin \(V_{\mathrm{lin,lik}}\approx\mathbf{19.9}\) (old ~13 stale); huge-N A3 **not** needed for F2.

### Capacity × N (Tiers 1–3 done)
- At γ=0.5, \(N^\star\): linear≈200k → mlp64≈100k → mlp256≈50k.
- At γ=2, mlp256 **compresses** OPC edge (+0.9 vs +5.6 @400k) but does not erase misspec.
- G1_NO_STOP; G2 PASS (no >2pp hurt at γ=0 / 25k).

### Hybrid / likelihood framing
- Start with NLL at γ≈0; switch via locked `hybrid_seq_f0.5` (also `hybrid_seq_adapt`).
- Best early hybrid case: R\* @ γ=0.5.
- Framing: class/mean-function misspec vs locked \(\mathcal{F}\), **not** confounding (`MISSPEC_FRAMING.md`).

### Kuai full catalog (n=20, seeds 310–329) — done 2026-11-05
Report: `handoff/kuai_full_p1_report.txt` / `kuai_full_p1_results/`.
- **kuairec:** OPC−NLL DiD **+1.56** [+0.92,+2.20] (19/20); H−NLL +1.30; BLOB still wins absolute level.
- **kuairand:** OPC−NLL DiD null (+0.17); H−NLL **+0.61** [+0.12,+1.11] (16/20).
- Phase-0a was NO-GO on full emb; these are confirmatory anyway.

### Multi-ds anime/myket (full emb, n=20)
- OPC DiD weak/null; hybrid clears H−NLL (anime +0.50, myket +0.69). See `misspec_results_summary.pdf`.

---

## 3. Program map — done vs open

| Track | Status | Entry docs / drivers |
|---|---|---|
| Misspec Phase-0/1 confirmatory (R\*) | done (ML etc.) | `PROTOCOL_LOCKED.md`, `misspec_results_summary.pdf` |
| Latent SoftAND/ST | ML Phase-1 done (null at γ\*); multi-ds latent not required | `SOFTAND_SOFTTHRESH_EXPLAINED.md` |
| Hybrid grid multi-ds | ~178/192; 14 tags reclaiming | `FULL_HYBRID_GRID.md`, `run_full_hybrid_grid.sh` |
| CausE/BLOB Phase-2 refs | ML done; kuai full includes cause/blob | `PROTOCOL_DRAFT_phase2b.md` |
| Scaling Phase 0 | done | `SCALING_LAWS_RUN_PLAN.md` |
| Scaling Phase 1 + fill | done | `run_scaling_phase1*.sh`, tags `scale_p1_*` |
| Capacity×N Tiers 1–3 | done | `PROTOCOL_LOCKED_capacity_x_N.md`, tags `scale_cap_*` |
| **Scaling Phase 2a** | **running** | `PROTOCOL_LOCKED_scaling_phase2.md`, `run_scaling_phase2.sh` |
| Scaling 2b (800k/1.6M) | not started | new tags required (new N_max pool) |
| Scaling Phase 3–5 | not started | draft in `PROTOCOL_DRAFT_scaling_laws.md` |
| Catalog geometry / mlsize | **abandoned** | `NOTE_mlsize_was_wrong_path.md` — do not resume |

---

## 4. Data locations (on disk; mostly gitignored)

Root: `artifacts/full_study/`.

| Kind | Path pattern | Notes |
|---|---|---|
| Any run | `artifacts/full_study/run_<tag>/dataset=.../` | `summary_metrics.csv`, `*_runs_long.csv` |
| Scaling P1 | `run_scale_p1_rstar_g{0,0.5,2}`, `run_scale_p1_wellspec` | seeds 100–104, N≤400k |
| Scaling capacity | `run_scale_cap_rstar_g*_mlp{64,256}` | seeds 100–104 |
| Scaling P2 (live) | `run_scale_p2_rstar_g*`, `run_scale_p2_st15_g*` | seeds 300–309 |
| Capacity confirm n=40 | `run_nlres_cap_*` | 30 tags @40 |
| Hybrid grid | `run_nlres_grid_<dskey>_<family>_g<γ>` | target 40 seeds 300–339 |
| Kuai full P1 | `run_nlres_p1_{kuairand,kuairec}_full_rstar_g{0,0.5}` | 20 seeds 310–329 |
| Logs / status | `artifacts/full_study/misspec_experiment/logs/` | `*.status`, `*.log`, `*.nohup` |
| Machine inventory JSON | `handoff/run_tag_inventory.json` | regenerate with script below |

**Metric column:** `policy_rewards_greedy` (fraction) → ×100 for CTR %.  
DiD analysis pattern: `analyze_phase1_did.py`, `analyze_kuai_full_p1.py`, `analyze_hybrid_by_cell.py`.

Nested scaling invariant: pool = shared_reg(50k) + N_max + val(20k); train@N = prefix. **Changing N_max requires new tags** (cannot splice 800k into a 400k pool).

---

## 5. How to operate (commands)

### Scaling Phase 2
```bash
# already launched; to resume a family:
FAMILY=rstar GPU_IDS=1 bash artifacts/full_study/misspec_experiment/run_scaling_phase2.sh
FAMILY=softthresh GPU_IDS=2 bash artifacts/full_study/misspec_experiment/run_scaling_phase2.sh
# densify only:
FAMILY=rstar GPU_IDS=1 bash artifacts/full_study/misspec_experiment/run_scaling_phase2_fill.sh
```

### Hybrid reclaim (incomplete tags)
Unclaim stuck tags from `logs/full_hybrid_grid_progress_*.txt`, then:
```bash
GRID_DEVICE=gpu WORKER_ID=reclaim0 GPU_IDS=0 GPU_MAX_WORKERS=2 SKIP_BUILD_QUEUE=1 \
  bash artifacts/full_study/misspec_experiment/run_full_hybrid_grid.sh
```
List: `handoff/hybrid_still_need_20261201.txt` (refresh by counting `summary_metrics.csv` <40).

### Docker
Image `opc:gpu`. Entrypoint is often `python` — use `--entrypoint python` for ad-hoc scripts. Mount repo at `/app`.

### File / PDF conventions (likelihood-agent style)
- Phone PDF: `\usepackage[paperwidth=5.8in,paperheight=10in,margin=0.35in]{geometry}`
- Absolute greedy CTR + 95% \(t\) CI; clear-winner when CI excludes 0
- Date with timezone (Asia/Jerusalem or Europe/Rome)
- Push deliverable PDFs to git branch **`pdf`** via worktree if working tree dirty
- Prefer `NOTE_*.{md,tex,pdf}` under `misspec_experiment/`

### Regenerate inventory
```python
# see handoff/run_tag_inventory.json generation in agent history;
# scan artifacts/full_study/run_* for summary_metrics.csv counts
```

---

## 6. Key documents index

| Doc | Role |
|---|---|
| `WALKTHROUGH.md` | End-to-end narrative + code pointers |
| `MISSPEC_FRAMING.md` | What “misspec” means here |
| `MISSPEC_FULL_REPORT.{md,pdf}` | Long phone report |
| `PLANE_TRIP_REPORT.{md,pdf}` | Compact plane-trip briefing |
| `MATH_AND_RESULTS_RUNDOWN.{tex,pdf}` | Math + results |
| `FAMILIES_EXPLAINED.md` / SoftAND–ST explained | Residual families |
| `PROTOCOL_DRAFT_scaling_laws.md` | Full Phases 0–5 vision |
| `SCALING_LAWS_RUN_PLAN.md` | Locked Phase 0–1 execution |
| `PROTOCOL_LOCKED_capacity_x_N.md` | Capacity×N tiers + numbers |
| `PROTOCOL_LOCKED_scaling_phase2.md` | Phase 2a lock |
| `NOTE_ess_opc_usability.*` | All ladder tables with CIs |
| `NOTE_scaling_conclusions.*` | Current conclusions + numbers |
| `FULL_HYBRID_GRID.md` | Hybrid grid design |
| `NOTE_mlsize_was_wrong_path.md` | Do not resume mlsize |
| `misspec_results_summary.*` | Full-catalog confirmatory summary (pre-kuai PDF; kuai in kuai report) |

Also on branch **`pdf`**: many of the same PDFs for phone reading.

---

## 7. Successor priorities (suggested)

1. **Monitor** Phase2a + hybrid reclaim; do not overload GPU3.
2. When Phase2a+fill done: analyze \(N^\star\) on seeds 300–309 (R\* vs SoftThresh); update `NOTE_scaling_conclusions`.
3. Only then design **2b** N_max∈{800k,1.6M} sparse ladder (new tags).
4. Finish hybrid → 192/192; refresh `analyze_hybrid_by_cell.py` / PDF.
5. Phase 3–5 only after Phase 2 identifying forms pass leave-largest-N-out.
6. Never splice legacy `nlres_grid_*` into nested scaling curves (A5 demoted).

---

## 8. Hard don’ts

- Don’t use mlsize / catalog amp / damp / head-match as primary path.
- Don’t claim universal \(N^\star\) outside ML + frozen BPR d=32 + clip:10.
- Don’t free-fit asymptotes after peeking; pin \(V_{\mathrm{lin,lik}}\) from A3-0.
- Don’t run SoftAND mid-γ for “scaling laws” as Phase-1 primary (Phase 2 SoftThresh is the planned family check).
- Don’t treat stochastic `policy_rewards` as deployment primary (NLL softness / sharpness artifact).

---

## 9. Cloud-agent lineage (optional context)

- This chat / wakefulness agent: `bc-cbe8ff50-f8ed-4bcd-b39a-5ea61c92a4bb`
- Likelihood method questions (ERROR after long status loop; science intact): `bc-1ba1270a-6683-4617-8846-232767ffd94b` on branch `cursor/cause-blob-phase2b-f403`
- Many review subagents synthesized into `PROTOCOL_DRAFT_scaling_laws.md` / run plan

---

*End of brief. If anything conflicts with a LOCKED protocol file, the LOCKED file wins.*
