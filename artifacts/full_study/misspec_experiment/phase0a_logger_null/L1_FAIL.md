# L1 logger-null / center — FAIL

| mode | ml ddp@0.5 | drift | note |
|---|---:|---:|---|
| hard-null k=200 | −0.17 | 0.26 | gap dead |
| hard-null k=20 | ~0 @0.25 | ~0 | stopped |
| **topk-center k=200** | **1.38** | 0.10 | gap mostly dead; drift fixed |

Removing/centering logger-support mean **is** the projectable gap. G2/G4 not separable this way. Abandon L1.
