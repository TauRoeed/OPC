"""Pilot: choose the next epoch's loss by gradient distance to raw IPS.

Same worlds as the value-comparison pilot. On each shared half-split, the score
of a candidate is the squared distance between its mean training gradient and
the mean raw-IPS gradient on the complement. The epoch trains the candidate
with the smallest one-standard-error upper bound.

    python -m training.run_ocv_grad
    python -m training.run_ocv_grad --seed 100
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

from models.custom_losses import IPWPolicyLoss
from training.ocv_learning import ESS_FLOOR, INITIAL_SURROGATE, SURROGATES, choice_from_split_losses
from training.run_ocv_learning import (
    ARMS,
    BATCH,
    EPOCHS,
    GAMMAS,
    GPUS,
    K_SPLITS,
    LR,
    SEEDS,
    _device,
    _log,
    _loss,
    _new_model,
    _pct,
    _row_terms,
    _values,
    _values_at_policy,
    _world,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "ocv_grad"


def _ess_from_weights(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    n = int(w.shape[0])
    if n == 0:
        return 0.0
    return float((w.sum() ** 2) / ((w * w).sum() + 1e-30) / n)


def _mean_grad(model, loss_fn, index, users, actions, rewards, pscore, q_cf, temp) -> torch.Tensor:
    """Mean direct gradient of ``loss_fn`` on ``index``, flattened over trainable weights."""
    params = [p for p in model.parameters() if p.requires_grad]
    n = int(index.shape[0])
    acc = None
    model.train()
    for start in range(0, n, BATCH):
        take = index[start : start + BATCH]
        got = int(take.shape[0])
        u = users[take]
        logits = model._dot_scores(u) / temp
        log_z = torch.logsumexp(logits, dim=1, keepdim=True)
        pi = torch.exp(logits - log_z)
        loss = loss_fn(pscore[take], q_cf[u], pi, rewards[take], actions[take])
        loss = loss * (got / float(n))
        grads = torch.autograd.grad(loss, params)
        if acc is None:
            acc = [g.detach() for g in grads]
        else:
            for i, g in enumerate(grads):
                acc[i] = acc[i] + g.detach()
    return torch.cat([g.reshape(-1).double() for g in acc])


def _select_grad(model, train_tensors, q_cf, weights, k_splits, rng, temp):
    users, actions, rewards, pscore = train_tensors
    n = int(users.shape[0])
    n_cand = n // 2
    losses_mod = {name: _loss(name) for name in SURROGATES}
    ips = IPWPolicyLoss(use_log_trick=False, weights="none")
    split_losses = {name: np.empty(k_splits, dtype=np.float64) for name in SURROGATES}
    ess = np.empty(k_splits, dtype=np.float64)
    for i in range(k_splits):
        perm = torch.as_tensor(rng.permutation(n), dtype=torch.long, device=users.device)
        cand = perm[:n_cand]
        held = perm[n_cand:]
        g_ips = _mean_grad(model, ips, held, users, actions, rewards, pscore, q_cf, temp)
        ess[i] = _ess_from_weights(weights[held.detach().cpu().numpy()])
        for name, loss_fn in losses_mod.items():
            g = _mean_grad(model, loss_fn, cand, users, actions, rewards, pscore, q_cf, temp)
            split_losses[name][i] = float(torch.sum((g - g_ips) ** 2))
    ess_frac = float(ess.mean())
    return choice_from_split_losses(
        split_losses,
        {name: ess_frac for name in SURROGATES},
        ess_floor=ESS_FLOOR,
        n_candidate={name: n_cand for name in SURROGATES},
    )


def _fit_arm(dataset, train, q_cf, device, seed, gamma, arm, epochs, k_splits):
    model = _new_model(dataset, device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    losses = {name: _loss(name) for name in SURROGATES}
    reward = np.asarray(train["r"], dtype=np.float64)
    pscore = np.asarray(train["pscore"], dtype=np.float64)
    current = INITIAL_SURROGATE
    rows = []
    generator = torch.Generator()
    t0 = time.perf_counter()
    n = int(len(train["a"]))
    users = torch.as_tensor(np.asarray(train["x_idx"], dtype=np.int64), device=device)
    actions = torch.as_tensor(np.asarray(train["a"], dtype=np.int64), device=device)
    rewards_t = torch.as_tensor(reward, dtype=torch.float32, device=device)
    pscore_t = torch.as_tensor(pscore, dtype=torch.float32, device=device)
    temp = max(float(model.temperature), 1e-8)
    tensors = (users, actions, rewards_t, pscore_t)
    for epoch in range(epochs):
        if arm == "path":
            pi, direct, q_a = _row_terms(model, train, q_cf, device)
            _values, _validator, weights = _values_at_policy(pi, direct, q_a, reward, pscore)
            choice = _select_grad(
                model, tensors, q_cf, weights, k_splits,
                np.random.default_rng(derive_seed_local(seed, gamma, epoch)),
                temp,
            )
            used = current if choice.unresolved else choice.name
            if not choice.unresolved:
                current = choice.name
        else:
            choice = None
            used = arm
        loss_fn = losses[used]
        generator.manual_seed(derive_seed_local(seed, gamma, epoch, "batch"))
        model.train()
        order = torch.randperm(n, generator=generator)
        for start in range(0, n, BATCH):
            take = order[start : start + BATCH]
            u = users[take]
            logits = model._dot_scores(u) / temp
            log_z = torch.logsumexp(logits, dim=1, keepdim=True)
            pi_batch = torch.exp(logits - log_z)
            loss = loss_fn(pscore_t[take], q_cf[u], pi_batch, rewards_t[take], actions[take])
            got = int(take.shape[0])
            if got != BATCH:
                loss = loss * (got / float(BATCH))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        record = {
            "seed": int(seed),
            "gamma": float(gamma),
            "arm": arm,
            "epoch": int(epoch),
            "chosen": choice.name if choice is not None else arm,
            "used": used,
            "unresolved": bool(choice.unresolved) if choice is not None else False,
            "ess_frac": float(choice.ess_frac) if choice is not None else float("nan"),
        }
        for name in SURROGATES:
            record[f"upper_{name}"] = float(choice.upper[name]) if choice is not None else float("nan")
        rows.append(record)
        print(
            f"[seed {seed}] g={gamma:g} {arm} epoch {epoch} used={used} "
            f"pick={record['chosen']} unresolved={record['unresolved']} ess={record['ess_frac']:.4f}",
            flush=True,
        )
    return model, rows, time.perf_counter() - t0


def derive_seed_local(seed, gamma, epoch, *extra):
    from utils.seeding import derive_seed
    return derive_seed(int(seed), "ocv-grad", f"g{gamma:g}", epoch, *extra)


def run_seed(seed, gammas, epochs, train_n, k_splits) -> None:
    device = _device()
    summary = []
    paths = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for gamma in gammas:
        print(f"[seed {seed}] building SoftAND gamma={gamma:g}", flush=True)
        t0 = time.perf_counter()
        dataset = _world(seed, gamma)
        train = _log(dataset, seed, gamma, train_n)
        print(
            f"[seed {seed}] g={gamma:g} world+log {time.perf_counter() - t0:.1f}s "
            f"ctr={float(np.mean(train['r'])):.3f}",
            flush=True,
        )
        from training.run_policy_convolution import _crossfit_q
        q_cf, _full = _crossfit_q(dataset, train, device, seed)
        logger = _new_model(dataset, device)
        logger_greedy, logger_softmax = _values(dataset, logger)
        del logger
        for arm in ARMS:
            print(f"[seed {seed}] g={gamma:g} train {arm}", flush=True)
            model, epoch_rows, seconds = _fit_arm(
                dataset, train, q_cf, device, seed, gamma, arm, epochs, k_splits,
            )
            greedy, softmax = _values(dataset, model)
            summary.append({
                "seed": int(seed), "gamma": float(gamma), "arm": arm,
                "greedy": greedy, "softmax": softmax,
                "logger_greedy": logger_greedy, "logger_softmax": logger_softmax,
                "seconds": seconds, "train_n": int(train_n), "epochs": int(epochs),
            })
            paths.extend(epoch_rows)
            print(
                f"[seed {seed}] g={gamma:g} {arm} greedy={100 * greedy:.2f} {seconds:.1f}s",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()
        del q_cf
        torch.cuda.empty_cache()
    tag = f"seed_{seed}"
    pd.DataFrame(summary).to_csv(OUT_DIR / f"{tag}.csv", index=False)
    pd.DataFrame(paths).to_csv(OUT_DIR / f"{tag}_path.csv", index=False)
    print(f"[seed {seed}] wrote {OUT_DIR / tag}.csv", flush=True)


def _merge(seeds) -> None:
    frames = [pd.read_csv(OUT_DIR / f"seed_{seed}.csv") for seed in seeds]
    paths = [pd.read_csv(OUT_DIR / f"seed_{seed}_path.csv") for seed in seeds]
    all_rows = pd.concat(frames, ignore_index=True)
    all_paths = pd.concat(paths, ignore_index=True)
    all_rows.to_csv(OUT_DIR / "results.csv", index=False)
    all_paths.to_csv(OUT_DIR / "paths.csv", index=False)
    lines = [
        "# Gradient comparison to raw IPS",
        "",
        "Greedy CTR in percentage points, mean over seeds. "
        "The path chooses the loss whose gradient is closest to the raw IPS gradient.",
        "",
    ]
    path = all_paths[all_paths["arm"] == "path"]
    for gamma, block in all_rows.groupby("gamma"):
        lines.append(f"## gamma = {gamma:g}")
        lines.append("")
        lines.append("| arm | greedy | softmax |")
        lines.append("|---|---:|---:|")
        for arm in ARMS:
            sub = block[block["arm"] == arm]
            lines.append(f"| {arm} | {_pct(sub['greedy'].mean())} | {_pct(sub['softmax'].mean())} |")
        lines.append("")
        sub_path = path[np.isclose(path["gamma"], gamma)]
        resolved = sub_path[~sub_path["unresolved"].astype(bool)]
        lines.append(f"Resolved epochs: {len(resolved)} / {len(sub_path)}.")
        if len(resolved):
            counts = resolved["used"].value_counts(normalize=True)
            bits = ", ".join(f"{name} {100 * float(s):.0f}%" for name, s in counts.items())
            lines.append(f"Losses actually trained: {bits}.")
        lines.append("")
    text = "\n".join(lines)
    (OUT_DIR / "RESULTS.md").write_text(text + "\n")
    print(text, flush=True)


def _launch(args) -> None:
    procs = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for seed, gpu in zip(SEEDS, GPUS):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env.setdefault("OMP_NUM_THREADS", "8")
        log = OUT_DIR / f"seed_{seed}.log"
        handle = open(log, "w")
        cmd = [
            sys.executable, "-m", "training.run_ocv_grad",
            "--seed", str(seed), "--epochs", str(args.epochs),
            "--train-n", str(args.train_n), "--k-splits", str(args.k_splits),
            "--gammas", *[f"{g:g}" for g in args.gammas],
        ]
        procs.append((seed, subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT), handle))
        print(f"seed {seed} on GPU {gpu} -> {log}", flush=True)
    failed = []
    for seed, proc, handle in procs:
        code = proc.wait()
        handle.close()
        if code != 0:
            failed.append((seed, code))
    if failed:
        raise SystemExit(f"seeds failed: {failed}")
    _merge(SEEDS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--train-n", type=int, default=100_000)
    parser.add_argument("--k-splits", type=int, default=K_SPLITS)
    parser.add_argument("--gammas", type=float, nargs="+", default=list(GAMMAS))
    args = parser.parse_args()
    if args.seed is None:
        _launch(args)
    else:
        run_seed(int(args.seed), tuple(args.gammas), int(args.epochs), int(args.train_n), int(args.k_splits))


if __name__ == "__main__":
    main()
