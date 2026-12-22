"""ESS of each greedy policy under high vector noise.

    python -m training.run_nll_ess --seeds 100 101 102 --gammas 0 1 10 100
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from training.run_clip_mse import _build
from training.run_nll_grid import GAMMAS, SPECS, TRIALS, _nll_state, _train_nll
from training.run_nll_ranker import _greedy_rows
from training.run_nll_select import _ess
from training.run_nll_vector import _world
from training.run_ocv_clip import _crossfit_q, _split_logged
from training.run_ocv_learning import GPUS, _device, _log, _values

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "ocv_nll_vector_ess"


def run_seed(seed, gammas, train_n) -> None:
    device = _device()
    rows = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for gamma in gammas:
        print(f"[seed {seed}] building vector-high SoftAND gamma={gamma:g}", flush=True)
        dataset = _world(seed, gamma)
        logged = _log(dataset, seed, gamma, train_n)
        learn, hold = _split_logged(logged, seed, gamma)
        q = _crossfit_q(dataset, learn, device, seed)
        trained = {}
        for name, transform, lr, epochs, wd in SPECS:
            if lr is None:
                model = _build(dataset, device, transform, click_bias=True)
            else:
                key = (transform, float(lr), float(wd))
                have = trained.get(key)
                if have is None:
                    model = _build(dataset, device, transform, click_bias=True)
                    opt, tensors, loss_fn = _nll_state(model, learn, device, lr, wd)
                    done = 0
                else:
                    model, opt, tensors, loss_fn, done = have
                    if epochs < done:
                        raise RuntimeError(f"{name} asks for epoch {epochs} after {done}")
                if epochs > done:
                    _train_nll(model, opt, tensors, loss_fn, seed, gamma, lr, wd, done, epochs)
                trained[key] = (model, opt, tensors, loss_fn, epochs)
            _direct, weights = _greedy_rows(model, hold, q, device)
            greedy, _softmax = _values(dataset, model)
            ess = _ess(weights)
            rows.append({
                "seed": int(seed), "gamma": float(gamma), "model": name,
                "greedy": float(greedy), "ess": ess,
                "ess_n": ess * float(weights.shape[0]),
                "match": float((weights > 0).mean()),
            })
            print(
                f"[seed {seed}] g={gamma:g} {name} greedy={100 * greedy:.2f} "
                f"ess={ess:.4f} n_eff={ess * weights.shape[0]:.1f}",
                flush=True,
            )
        del trained, q
    pd.DataFrame(rows).to_csv(OUT_DIR / f"seed_{seed}.csv", index=False)


def _merge(seeds) -> None:
    frame = pd.concat([pd.read_csv(OUT_DIR / f"seed_{s}.csv") for s in seeds], ignore_index=True)
    frame.to_csv(OUT_DIR / "results.csv", index=False)
    lines = ["# ESS of the greedy policy, vector noise high", ""]
    lines.append("| γ | best model | greedy | ESS | effective rows | match |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for gamma, block in frame.groupby("gamma"):
        ess, n_eff, match, greedy, names = [], [], [], [], []
        for _seed, one in block.groupby("seed"):
            winner = one.loc[one["greedy"].idxmax()]
            ess.append(float(winner.ess))
            n_eff.append(float(winner.ess_n))
            match.append(float(winner.match))
            greedy.append(100.0 * float(winner.greedy))
            names.append(str(winner.model))
        counts = pd.Series(names).value_counts()
        who = ", ".join(f"{name} {int(c)}" for name, c in counts.items())
        lines.append(
            f"| {gamma:g} | {who} | {np.mean(greedy):.1f} | {np.mean(ess):.4f} | "
            f"{np.mean(n_eff):.0f} | {100 * np.mean(match):.2f}% |"
        )
    text = "\n".join(lines) + "\n"
    (OUT_DIR / "RESULTS.md").write_text(text)
    print(text, flush=True)


def _launch(args) -> None:
    seeds = tuple(args.seeds) if args.seeds else TRIALS
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pending = list(seeds)
    running, failed = [], []
    while pending or running:
        while pending and len(running) < len(GPUS):
            seed = pending.pop(0)
            used = {gpu for _seed, _gpu, _proc, _handle in running}
            gpu = next(gpu for gpu in GPUS if gpu not in used)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env.setdefault("OMP_NUM_THREADS", "8")
            log = OUT_DIR / f"seed_{seed}.log"
            handle = open(log, "w")
            cmd = [
                sys.executable, "-m", "training.run_nll_ess", "--seed", str(seed),
                "--train-n", str(args.train_n),
                "--gammas", *[f"{g:g}" for g in args.gammas],
            ]
            proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT)
            running.append((seed, gpu, proc, handle))
            print(f"seed {seed} on GPU {gpu} -> {log}", flush=True)
        if not running:
            break
        time.sleep(2)
        still = []
        for seed, gpu, proc, handle in running:
            code = proc.poll()
            if code is None:
                still.append((seed, gpu, proc, handle))
                continue
            handle.close()
            if code != 0:
                failed.append((seed, code))
                print(f"seed {seed} failed with code {code}", flush=True)
        running = still
    if failed:
        raise SystemExit(f"seeds failed: {failed}")
    _merge(seeds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--train-n", type=int, default=100_000)
    parser.add_argument("--gammas", type=float, nargs="+", default=list(GAMMAS))
    args = parser.parse_args()
    if args.seed is None:
        _launch(args)
    else:
        run_seed(int(args.seed), tuple(args.gammas), int(args.train_n))


if __name__ == "__main__":
    main()
