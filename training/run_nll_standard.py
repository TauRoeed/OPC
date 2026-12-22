"""Standard selectors for the likelihood grid. No clip menu.

Each rule scores the greedy policy on the holdout and keeps the highest score.
Likelihood keeps the lowest held-out log loss. The reported number is the true
greedy click rate of the policy that rule keeps.

    python -m training.run_nll_standard --seeds 100 101 102 --gammas 0 1 10 100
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

from training.run_nll_grid import GAMMAS, SPECS, TRIALS, _nll_state, _train_nll
from training.run_nll_ranker import _greedy_rows, _residual
from training.run_clip_mse import _build
from training.run_ocv_clip import _crossfit_q, _split_logged
from training.run_ocv_learning import BATCH, GPUS, _device, _log, _values, _world

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "ocv_nll_standard"
RULES = ("nll", "dm", "ips", "snips", "dr", "sndr", "ips_lo", "dr_lo")


def _sn_value(direct, weights, residual) -> tuple[float, float]:
    """Self-normalized value and the standard error of that value."""
    direct = np.asarray(direct, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    residual = np.asarray(residual, dtype=np.float64)
    n = int(direct.shape[0])
    mean_w = float(weights.mean())
    if not np.isfinite(mean_w) or mean_w <= 1e-30:
        value = float(direct.mean())
        se = float(direct.std(ddof=1) / np.sqrt(n))
        return value, se
    ratio = float((weights * residual).mean() / mean_w)
    phi = (direct - float(direct.mean())) + (weights * residual - ratio * weights) / mean_w
    return float(direct.mean() + ratio), float(phi.std(ddof=1) / np.sqrt(n))


def _mean_se(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    n = int(values.shape[0])
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(n))


@torch.no_grad()
def _holdout_nll(model, hold, device) -> float:
    model.eval()
    users = torch.as_tensor(np.asarray(hold["x_idx"], dtype=np.int64), device=device)
    actions = torch.as_tensor(np.asarray(hold["a"], dtype=np.int64), device=device)
    rewards = torch.as_tensor(np.asarray(hold["r"], dtype=np.float64), dtype=torch.float32, device=device)
    total = 0.0
    n = int(users.shape[0])
    for start in range(0, n, BATCH):
        end = min(start + BATCH, n)
        logits = model.click_logits(users[start:end])
        rows = torch.arange(end - start, device=device)
        z = logits[rows, actions[start:end]]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, rewards[start:end], reduction="sum")
        total += float(loss.detach().cpu())
    return total / float(n)


def _scores(direct, weights, residual, reward, nll) -> dict[str, float]:
    from scipy.stats import t
    n = int(direct.shape[0])
    z = float(t.ppf(0.95, n - 1))
    dm, dm_se = _mean_se(direct)
    ips_rows = weights * reward
    ips, ips_se = _mean_se(ips_rows)
    dr_rows = direct + weights * residual
    dr, dr_se = _mean_se(dr_rows)
    sn_w = float(weights.sum())
    snips = float((weights * reward).sum() / sn_w) if sn_w > 1e-30 else dm
    sndr, sndr_se = _sn_value(direct, weights, residual)
    return {
        "nll": float(nll),
        "dm": dm,
        "ips": ips,
        "snips": snips,
        "dr": dr,
        "sndr": sndr,
        "ips_lo": ips - z * ips_se,
        "dr_lo": dr - z * dr_se,
        "sndr_se": sndr_se,
        "dm_se": dm_se,
    }


def run_seed(seed, gammas, train_n) -> None:
    device = _device()
    rows = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for gamma in gammas:
        print(f"[seed {seed}] building SoftAND gamma={gamma:g}", flush=True)
        dataset = _world(seed, gamma)
        logged = _log(dataset, seed, gamma, train_n)
        learn, hold = _split_logged(logged, seed, gamma)
        q = _crossfit_q(dataset, learn, device, seed)
        reward, residual = _residual(hold, q, device)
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
            direct, weights = _greedy_rows(model, hold, q, device)
            greedy, softmax = _values(dataset, model)
            nll = _holdout_nll(model, hold, device)
            row = _scores(direct, weights, residual, reward, nll)
            row.update({
                "seed": int(seed), "gamma": float(gamma), "model": name,
                "greedy": float(greedy), "softmax": float(softmax),
            })
            rows.append(row)
            print(
                f"[seed {seed}] g={gamma:g} {name} greedy={100 * greedy:.2f} "
                f"nll={nll:.4f} dm={row['dm']:.3f} ips={row['ips']:.3f} dr={row['dr']:.3f}",
                flush=True,
            )
        del trained, q
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(OUT_DIR / f"seed_{seed}.csv", index=False)
    print(f"[seed {seed}] wrote {OUT_DIR / f'seed_{seed}.csv'}", flush=True)


def _picked(block: pd.DataFrame, column: str, lowest: bool) -> float:
    ctrs = []
    for _seed, one in block.groupby("seed"):
        choice = one[column].idxmin() if lowest else one[column].idxmax()
        ctrs.append(100.0 * float(one.loc[choice, "greedy"]))
    return float(np.mean(ctrs))


def _merge(seeds) -> None:
    frame = pd.concat([pd.read_csv(OUT_DIR / f"seed_{s}.csv") for s in seeds], ignore_index=True)
    frame.to_csv(OUT_DIR / "results.csv", index=False)
    lines = [
        "# Standard selectors",
        "",
        "Each cell is the true greedy click rate of the policy that rule keeps.",
        "Best is the highest true greedy click rate in the grid.",
        "Likelihood keeps the lowest held-out log loss. The others keep the highest score.",
        "Lower bounds are mean - 1.64 * standard error.",
        "Figures are means over seeds, in percentage points.",
        "",
        "| γ | best | likelihood | DM | IPS | SNIPS | DR | SNDR | IPS lower | DR lower |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = (
        ("nll", True), ("dm", False), ("ips", False), ("snips", False),
        ("dr", False), ("sndr", False), ("ips_lo", False), ("dr_lo", False),
    )
    for gamma, block in frame.groupby("gamma"):
        best = float(np.mean([
            100.0 * float(one["greedy"].max()) for _seed, one in block.groupby("seed")
        ]))
        cells = " | ".join(f"{_picked(block, column, low):.1f}" for column, low in labels)
        lines.append(f"| {gamma:g} | {best:.1f} | {cells} |")
    text = "\n".join(lines)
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
                sys.executable, "-m", "training.run_nll_standard", "--seed", str(seed),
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
