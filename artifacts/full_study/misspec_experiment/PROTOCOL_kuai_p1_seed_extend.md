# Kuai Phase-1 + hybrid CI seed extend

**Started:** 2026-11-03 ~00:37 Asia/Jerusalem  
**No CausE/BLOB.** Methods: `opc`, `nll`, `nll_dr`, `hybrid_seq_f0.5`.

| arm | emb | amp | γ* | seeds | tag prefix |
|---|---|---|---|---|---|
| kuairand | `embeddings_mlsize` | 1.0 | 0.5 | 310–329 | `nlres_p1_kuairand_rstar_g*` |
| kuairec | `embeddings_mlsize` | 0.75 | 0.5 | 310–329 | `nlres_p1_kuairec_rstar_g*` |
| anime | full | 1.0 | 0.6 | 310–329 | `nlres_p1_anime_rstar_g*` |
| myket | full | 1.0 | 0.5 | 310–329 | `nlres_p1_myket_rstar_g*` |
| ml hybrid | full | 1.0 | 0.5 | 300–319 | `nlres_h1_rstar_f05_g*` |

GPUs: 0,1 only. Log: `logs/kuai_p1_seed_extend.log`. Status: `logs/kuai_p1_seed_extend.status`.
