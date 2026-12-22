# L1 hard-null FAIL

| null_k | ml ddp@0.25 | ml ddp@0.5 |
|---:|---:|---:|
| 200 | ~0 | −0.17 |
| 20 | 0.11 | (stopped; same mode) |

Zeroing logger top-K removes the residual from the competitive set → ΔΔ_proj dies. Abandon hard-null.
Next: **topk mean-center** — φ'(u,a)=φ(u,a)−mean_{topK}φ(u,·) (removes mean logger shift, keeps within-support variation).
