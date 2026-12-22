"""Compare two 95% intervals for the same unclipped DR estimate against the true policy value.

Inner: the usual standard error of the holdout mean, s/sqrt(n), df = n-1.
CV: one hundred equal holdout folds, then s_folds/sqrt(K), df = K-1.
Both intervals are centered on the full-holdout mean. The true value is the
softmax oracle, which is what this DR estimate targets.

    python -m training.compare_dr_intervals --seeds 100 101 102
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
import torch
from scipy.stats import t

from training.run_ocv_clip import (
    CANDIDATES,
    _dr_parts,
    _dr_value,
    _make_loss,
    _new_opt,
    _one_epoch,
    _split_logged,
)
from training.run_ocv_clip import _build_model, _crossfit_q, _learn_tensors
from training.run_ocv_learning import EPOCHS, GPUS, _device, _log, _values, _world
from utils.seeding import derive_seed

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "ocv_dr_intervals"
K_FOLDS = 100
TRIALS = tuple(range(100, 110))
GAMMAS = (0.0, 100.0)


def _two_sided(mean: float, se: float, df: int) -> tuple[float, float]:
    half = float(t.ppf(0.975, df) * se) if df >= 1 else 0.0
    return mean - half, mean + half


def _score(values: np.ndarray, rng: np.random.Generator) -> dict:
    values = np.asarray(values, dtype=np.float64)
    n = int(values.size)
    mean = float(values.mean())
    inner_se = float(values.std(ddof=1) / np.sqrt(n))
    folds = [idx for idx in np.array_split(rng.permutation(n), K_FOLDS) if len(idx)]
    fold_means = np.array([float(values[idx].mean()) for idx in folds], dtype=np.float64)
    cv_se = float(fold_means.std(ddof=1) / np.sqrt(fold_means.size))
    inner_lo, inner_hi = _two_sided(mean, inner_se, n - 1)
    cv_lo, cv_hi = _two_sided(mean, cv_se, fold_means.size - 1)
    return {
        "estimate": mean,
        "q05": float(np.quantile(fold_means, 0.05)),
        "inner_se": inner_se,
        "cv_se": cv_se,
        "inner_lo": inner_lo,
        "inner_hi": inner_hi,
        "cv_lo": cv_lo,
        "cv_hi": cv_hi,
    }


def run_seed(seed: int, gammas, epochs: int, train_n: int) -> None:
    device = _device()
    rows = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for gamma in gammas:
        print(f"[seed {seed}] building SoftAND gamma={gamma:g}", flush=True)
        dataset = _world(seed, gamma)
        logged = _log(dataset, seed, gamma, train_n)
        learn, hold = _split_logged(logged, seed, gamma)
        q = _crossfit_q(dataset, learn, device, seed)
        for setting in CANDIDATES:
            model = _build_model(dataset, device, "linear")
            opt = _new_opt(model)
            tensors = _learn_tensors(learn, device)
            temp = max(float(model.temperature), 1e-8)
            loss_fn = _make_loss(setting)
            generator = torch.Generator()
            for epoch in range(epochs):
                generator.manual_seed(
                    derive_seed(int(seed), "ocv-dr", f"g{gamma:g}", "batch", setting, epoch)
                )
                _one_epoch(model, opt, loss_fn, tensors, q, temp, generator)
                direct, weights, residual = _dr_parts(model, hold, q, device)
                values = _dr_value(direct, weights, residual, None)
                rng = np.random.default_rng(
                    derive_seed(int(seed), "ocv-dr", f"g{gamma:g}", "interval", setting, epoch)
                )
                scored = _score(values, rng)
                _greedy, softmax = _values(dataset, model)
                rows.append({
                    "seed": int(seed),
                    "gamma": float(gamma),
                    "cap": setting,
                    "epoch": int(epoch),
                    "true": float(softmax),
                    **scored,
                })
            print(
                f"[seed {seed}] g={gamma:g} {setting} true={100 * softmax:.2f} "
                f"est={100 * scored['estimate']:.2f}",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()
        del q
        torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT_DIR / f"seed_{seed}.csv", index=False)
    print(f"[seed {seed}] wrote {OUT_DIR / f'seed_{seed}.csv'}", flush=True)


def _covers(frame: pd.DataFrame, lo: str, hi: str) -> float:
    return float(((frame["true"] >= frame[lo]) & (frame["true"] <= frame[hi])).mean())


def _summarize(frame: pd.DataFrame) -> str:
    lines = [
        "# Inner standard error against cross-validation standard error",
        "",
        "Both intervals sit on the full-holdout unclipped DR mean.",
        "Inner uses s/sqrt(n) with df = n-1. CV uses one hundred equal folds and s/sqrt(K) with df = K-1.",
        "The true reward is the softmax oracle of that policy.",
        "Coverage is the fraction of policy-epochs whose interval contains that oracle.",
        "Width and error are in percentage points.",
        "",
    ]
    last = frame[frame["epoch"] == frame["epoch"].max()]
    for gamma, block in frame.groupby("gamma"):
        lines.append(f"## gamma = {gamma:g}, every epoch")
        lines.append("")
        err = 100 * (block["estimate"] - block["true"]).abs()
        lines.append(
            f"mean |estimate - true| = {err.mean():.2f}. "
            f"median inner width = {100 * (block['inner_hi'] - block['inner_lo']).median():.2f}. "
            f"median CV width = {100 * (block['cv_hi'] - block['cv_lo']).median():.2f}."
        )
        lines.append(
            f"coverage inner = {_covers(block, 'inner_lo', 'inner_hi'):.2f}, "
            f"CV = {_covers(block, 'cv_lo', 'cv_hi'):.2f}."
        )
        lines.append("")
    lines.append("## finished policies only")
    lines.append("")
    lines.append("| gamma | cap | |est-true| | inner width | CV width | inner cover | CV cover |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for (gamma, cap), block in last.groupby(["gamma", "cap"]):
        lines.append(
            f"| {gamma:g} | {cap} | {100 * (block['estimate'] - block['true']).abs().mean():.2f} | "
            f"{100 * (block['inner_hi'] - block['inner_lo']).mean():.2f} | "
            f"{100 * (block['cv_hi'] - block['cv_lo']).mean():.2f} | "
            f"{_covers(block, 'inner_lo', 'inner_hi'):.2f} | {_covers(block, 'cv_lo', 'cv_hi'):.2f} |"
        )
    lines.append("")
    lines.append("## selection at the last epoch")
    lines.append("")
    lines.append(
        "Three caps per trial. Mean is the full holdout mean. "
        "Lower CI is the bottom of the inner interval. "
        "q05 is the 0.05 quantile of the 100 fold means. "
        "Regret is the true softmax of the best cap minus the true softmax of the picked cap, in percentage points."
    )
    lines.append("")
    lines.append("| gamma | rule | correct | mean regret |")
    lines.append("|---:|---|---:|---:|")
    for gamma, block in last.groupby("gamma"):
        columns = {"mean": "estimate", "inner_lo": "inner_lo", "q05": "q05"}
        totals = {name: {"correct": 0, "regret": 0.0, "n": 0} for name in columns}
        for _seed, trial in block.groupby("seed"):
            best_true = float(trial["true"].max())
            true_cap = trial.loc[trial["true"].idxmax(), "cap"]
            for name, column in columns.items():
                picked = trial.loc[trial[column].idxmax()]
                totals[name]["n"] += 1
                totals[name]["correct"] += int(picked["cap"] == true_cap)
                totals[name]["regret"] += 100 * (best_true - float(picked["true"]))
        for name, item in totals.items():
            lines.append(
                f"| {gamma:g} | {name} | {item['correct']}/{item['n']} | "
                f"{item['regret'] / item['n']:.2f} |"
            )
    lines.append("")
    lines.append("Distance from the 0.05 quantile to the true softmax, finished policies, percentage points.")
    lines.append("")
    lines.append("| gamma | cap | true - q05 | true - mean |")
    lines.append("|---:|---|---:|---:|")
    for (gamma, cap), block in last.groupby(["gamma", "cap"]):
        lines.append(
            f"| {gamma:g} | {cap} | {100 * (block['true'] - block['q05']).mean():.2f} | "
            f"{100 * (block['true'] - block['estimate']).mean():.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _merge(seeds) -> None:
    frame = pd.concat([pd.read_csv(OUT_DIR / f"seed_{s}.csv") for s in seeds], ignore_index=True)
    frame.to_csv(OUT_DIR / "results.csv", index=False)
    text = _summarize(frame)
    (OUT_DIR / "RESULTS.md").write_text(text + "\n")
    print(text, flush=True)


def _launch(args) -> None:
    seeds = tuple(args.seeds) if args.seeds else TRIALS
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pending = list(seeds)
    running = []
    failed = []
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
                sys.executable, "-m", "training.compare_dr_intervals", "--seed", str(seed),
                "--epochs", str(args.epochs), "--train-n", str(args.train_n),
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
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--train-n", type=int, default=100_000)
    parser.add_argument("--gammas", type=float, nargs="+", default=list(GAMMAS))
    args = parser.parse_args()
    if args.seed is None:
        _launch(args)
    else:
        run_seed(int(args.seed), tuple(args.gammas), int(args.epochs), int(args.train_n))


if __name__ == "__main__":
    main()
