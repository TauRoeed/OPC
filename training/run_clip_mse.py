"""Pick a clipped DR score by a bias bound plus variance, and train an MLP by NLL.

Three linear policies train with doubly robust clips 100, 10, and 1. On the holdout,
each finished policy is rescored at those clips and at the unclipped estimator.
The clip with the smallest bias-bound squared plus variance becomes that policy's
score. The selected policy is the one with the highest chosen score. A separate
MLP trains by logged likelihood on the same learning rows.

    python -m training.run_clip_mse --seeds 100 101 102 --gammas 0 100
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

from models.custom_losses import LoggedNLLPolicyLoss
from models.models import CFModel, make_policy_transform
from training.run_ocv_clip import (
    CANDIDATES,
    CLIP_M,
    _crossfit_q,
    _dr_parts,
    _learn_tensors,
    _make_loss,
    _new_opt,
    _one_epoch,
    _split_logged,
)
from training.run_ocv_learning import BATCH, EPOCHS, GPUS, LR, _device, _log, _values, _world
from training.trainer_trials import _cf_model_inputs, _policy_temperature
from utils.seeding import derive_seed

ROOT = Path(__file__).resolve().parents[1]
def _out_dir(transform: str) -> Path:
    slug = str(transform).replace("+", "_")
    return ROOT / "artifacts" / f"ocv_dr_mse_{slug}"
TRIALS = tuple(range(100, 110))
GAMMAS = (0.0, 100.0)
EVAL_CAPS = (1.0, 10.0, 100.0, None)


def _build(dataset, device, transform: str, click_bias: bool) -> CFModel:
    our_x, our_a = dataset["our_x"], dataset["our_a"]
    x, a, pop = _cf_model_inputs(dataset, our_x, our_a)
    width = int(x.shape[1])
    model = CFModel(
        int(dataset["n_users"]),
        int(dataset["n_actions"]),
        width,
        initial_user_embeddings=torch.as_tensor(np.asarray(x, dtype=np.float32)),
        initial_actions_embeddings=torch.as_tensor(np.asarray(a, dtype=np.float32)),
        user_transform=make_policy_transform(transform, width),
        action_transform=make_policy_transform(transform, int(a.shape[1])),
        temperature=_policy_temperature(dataset),
        learn_logit_scale=False,
        learn_click_bias=click_bias,
        **pop,
    )
    return model.to(device)


def _one_epoch_nll(model, opt, loss_fn, tensors, generator):
    users, actions, rewards, pscore = tensors
    n = int(users.shape[0])
    model.train()
    order = torch.randperm(n, generator=generator)
    for start in range(0, n, BATCH):
        take = order[start : start + BATCH]
        u = users[take]
        clicks = model.click_logits(u)
        loss = loss_fn(pscore[take], clicks, clicks, rewards[take], actions[take], click_logits=clicks)
        got = int(take.shape[0])
        if got != BATCH:
            loss = loss * (got / float(BATCH))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()


def _mse_score(direct, weights, residual) -> tuple[float, float, str]:
    """Return (chosen value, mse, clip name). Unclipped bias bound is zero."""
    n = int(direct.shape[0])
    best = None
    for cap in EVAL_CAPS:
        if cap is None:
            terms = direct + weights * residual
            bias_ub = 0.0
            name = "raw"
        else:
            clipped = np.minimum(weights, float(cap))
            terms = direct + clipped * residual
            gap = (clipped - weights) * residual
            center = float(gap.mean())
            se = float(gap.std(ddof=1) / np.sqrt(n))
            bias_ub = abs(center) + 2.0 * se
            name = f"m{cap:g}"
        var = float(terms.var(ddof=1) / n)
        mse = bias_ub * bias_ub + var
        value = float(terms.mean())
        rank = (mse, -value)
        if best is None or rank < best[0]:
            best = (rank, value, mse, name)
    return best[1], best[2], best[3]


def _train_dr(dataset, learn, q, device, seed, gamma, setting, epochs, transform):
    model = _build(dataset, device, transform, click_bias=False)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    tensors = _learn_tensors(learn, device)
    temp = max(float(model.temperature), 1e-8)
    loss_fn = _make_loss(setting)
    generator = torch.Generator()
    for epoch in range(epochs):
        generator.manual_seed(derive_seed(int(seed), "ocv-dr", f"g{gamma:g}", "batch", setting, epoch))
        _one_epoch(model, opt, loss_fn, tensors, q, temp, generator)
    return model


def _train_nll(dataset, learn, device, seed, gamma, epochs):
    model = _build(dataset, device, "mlp", click_bias=True)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    tensors = _learn_tensors(learn, device)
    loss_fn = LoggedNLLPolicyLoss(use_log_trick=False)
    generator = torch.Generator()
    for epoch in range(epochs):
        generator.manual_seed(derive_seed(int(seed), "ocv-dr", f"g{gamma:g}", "batch", "nll", epoch))
        _one_epoch_nll(model, opt, loss_fn, tensors, generator)
    return model


def run_seed(seed, gammas, epochs, train_n, transform: str) -> None:
    device = _device()
    rows = []
    out_dir = _out_dir(transform)
    out_dir.mkdir(parents=True, exist_ok=True)
    for gamma in gammas:
        print(f"[seed {seed}] building SoftAND gamma={gamma:g}", flush=True)
        dataset = _world(seed, gamma)
        logged = _log(dataset, seed, gamma, train_n)
        learn, hold = _split_logged(logged, seed, gamma)
        q = _crossfit_q(dataset, learn, device, seed)
        scored = []
        for setting in CANDIDATES:
            model = _train_dr(dataset, learn, q, device, seed, gamma, setting, epochs, transform)
            direct, weights, residual = _dr_parts(model, hold, q, device)
            value, mse, clip = _mse_score(direct, weights, residual)
            greedy, softmax = _values(dataset, model)
            rows.append({
                "seed": int(seed), "gamma": float(gamma), "method": setting,
                "greedy": float(greedy), "softmax": float(softmax),
                "score": float(value), "mse": float(mse), "eval_clip": clip,
            })
            scored.append((value, setting, greedy, softmax))
            print(
                f"[seed {seed}] g={gamma:g} {setting} greedy={100 * greedy:.2f} "
                f"score={value:.3f} via {clip}",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()
        del q
        torch.cuda.empty_cache()
        winner = max(scored, key=lambda item: item[0])
        rows.append({
            "seed": int(seed), "gamma": float(gamma), "method": "select",
            "greedy": float(winner[2]), "softmax": float(winner[3]),
            "score": float(winner[0]), "mse": float("nan"), "eval_clip": winner[1],
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / f"seed_{seed}.csv", index=False)
    print(f"[seed {seed}] wrote {out_dir / f'seed_{seed}.csv'}", flush=True)


def _interval(values: np.ndarray) -> tuple[float, float, float]:
    from scipy.stats import t
    x = np.asarray(values, dtype=np.float64) * 100.0
    n = int(x.size)
    mean = float(x.mean())
    if n < 2:
        return mean, mean, mean
    half = float(t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n))
    return mean, mean - half, mean + half


def _fmt(triple) -> str:
    mean, lo, hi = triple
    return f"{mean:.2f} [{lo:.2f}, {hi:.2f}]"


def _merge(seeds, transform: str) -> None:
    out_dir = _out_dir(transform)
    frame = pd.concat([pd.read_csv(out_dir / f"seed_{s}.csv") for s in seeds], ignore_index=True)
    frame.to_csv(out_dir / "results.csv", index=False)
    methods = ("select", "m100", "m10", "m1")
    lines = [
        "# Clip chosen by bias bound plus variance",
        "",
        f"Policy class: {transform}. Doubly robust training at caps 100, 10, and 1.",
        "Each finished policy is scored on the holdout by the clip whose bias bound squared",
        "plus variance is smallest. The unclipped score has bias bound 0.",
        "select is the policy with the highest chosen score.",
        "Oracle greedy CTR, percentage points.",
        "",
    ]
    for gamma, block in frame.groupby("gamma"):
        lines.append(f"## gamma = {gamma:g}")
        lines.append("")
        lines.append("| method | greedy | softmax |")
        lines.append("|---|---:|---:|")
        wide_g = block.pivot(index="seed", columns="method", values="greedy")
        wide_s = block.pivot(index="seed", columns="method", values="softmax")
        for method in methods:
            lines.append(f"| {method} | {_fmt(_interval(wide_g[method].to_numpy()))} | {_fmt(_interval(wide_s[method].to_numpy()))} |")
        picks = block[block["method"] == "select"]["eval_clip"].value_counts()
        lines.append("")
        lines.append("Selected training cap: " + ", ".join(f"{name} {int(count)}" for name, count in picks.items()) + ".")
        lines.append("")
    text = "\n".join(lines)
    (out_dir / "RESULTS.md").write_text(text + "\n")
    print(text, flush=True)


def _launch(args) -> None:
    seeds = tuple(args.seeds) if args.seeds else TRIALS
    out_dir = _out_dir(args.policy_transform)
    out_dir.mkdir(parents=True, exist_ok=True)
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
            log = out_dir / f"seed_{seed}.log"
            handle = open(log, "w")
            cmd = [
                sys.executable, "-m", "training.run_clip_mse", "--seed", str(seed),
                "--epochs", str(args.epochs), "--train-n", str(args.train_n),
                "--policy-transform", str(args.policy_transform),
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
    _merge(seeds, str(args.policy_transform))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--train-n", type=int, default=100_000)
    parser.add_argument("--policy-transform", type=str, default="linear")
    parser.add_argument("--gammas", type=float, nargs="+", default=list(GAMMAS))
    args = parser.parse_args()
    if args.seed is None:
        _launch(args)
    else:
        run_seed(
            int(args.seed), tuple(args.gammas), int(args.epochs), int(args.train_n),
            str(args.policy_transform),
        )


if __name__ == "__main__":
    main()
