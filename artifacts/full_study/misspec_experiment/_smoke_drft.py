"""Minimal CausE-cap + DRFT smoke via the study runner (1 seed, 2 trials)."""
from __future__ import annotations

import os
import traceback

os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")

from training.run_full_study_parallel import main


if __name__ == "__main__":
    import sys

    sys.argv = [
        "smoke",
        "--datasets", "ml",
        "--seeds", "300",
        "--train-sizes", "100000",
        "--val-size", "20000",
        "--n-trials", "2",
        "--policy-losses", "dr",
        "--opc-gradient", "direct",
        "--train-weights", "none",
        "--select-weights", "clip:10",
        "--learn-logit-scale",
        "--sampler", "random",
        "--bias-configs", "high",
        "--num-gpus", "1",
        "--max-workers", "1",
        "--min-workers", "1",
        "--skip-completed",
        "--stage", "confirmatory",
        "--slim",
        "--require-cuda",
        "--emb-dir", "BPR/embeddings",
        "--out-dir", "artifacts/full_study",
        "--residual-kind", "rstar",
        "--residual-spec", "s=1,m=4,psi=tanh",
        "--residual-gamma", "0",
        "--run-tag", "nlres_p2b_drft_smoke",
        "--methods", "cause",
        "--policy-transform", "linear",
        "--cause-family", "cap",
        "--cause-rhos", "0",
        "--cause-lr-range", "3e-4", "3e-2",
        "--cause-epochs", "30",
        "--cause-l2", "0",
        "--cause-cf", "0",
        "--cause-tie", "symmetric",
        "--cause-bias-inits", "base_rate",
        "--cause-dr-finetune",
        "--cause-dr-finetune-frac", "0.5",
        "--cause-trials", "2",
    ]
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
