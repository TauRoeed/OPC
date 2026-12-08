"""Pilot: path-wise off-policy cross-validation of the learning surrogate.

Each epoch scores the frozen policy and trains one epoch with the chosen loss.
Four controls train the same budget with the surrogate held fixed. MovieLens,
linear class, SoftAND at gamma 0 and 100, pilot seeds 100–102. No checkpoint
selection and no final refit.

    python -m training.run_ocv_learning
    python -m training.run_ocv_learning --seed 100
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

from models.custom_losses import DMPolicyLoss, DRPolicyLoss, IPWPolicyLoss
from training.ocv_learning import INITIAL_SURROGATE, SURROGATES, select_surrogate
from training.run_full_study import build_condition_world
from training.run_policy_convolution import _crossfit_q, _new_model, _values
from training.trainer_trials import _simulate_from_embedding_policy
from utils.residual_env import format_residual_spec
from utils.seeding import derive_seed, seed_everything
from utils.simulation_utils import get_train_data

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "BPR" / "embeddings"
OUT_DIR = ROOT / "artifacts" / "ocv_learning"

SEEDS = (100, 101, 102)
GPUS = (0, 3, 1)
GAMMAS = (0.0, 100.0)
ARMS = ("path",) + SURROGATES
TRAIN_N = 100_000
EPOCHS = 10
LR = 1e-3
BATCH = 2048
K_SPLITS = 10
CTR = 0.05
CLIP = 10.0


def _device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("this pilot trains on CUDA")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda:0")


def _loss(name: str):
    if name == "dm":
        return DMPolicyLoss(use_log_trick=False)
    if name == "ips_clip10":
        return IPWPolicyLoss(use_log_trick=False, weights="clip:10")
    if name == "dr_raw":
        return DRPolicyLoss(use_log_trick=False, weights="none")
    if name == "dr_clip10":
        return DRPolicyLoss(use_log_trick=False, weights="clip:10")
    raise KeyError(name)


def _world(seed: int, gamma: float):
    spec = format_residual_spec(
        {"m": 4, "proj_tag": "default", "norm": "v2", "nc1_amp": 0.5, "c": 1.0, "gate_s": 0.25},
        kind="softand",
    )
    opts = {
        "logger_greedy_share": 0.8,
        "residual_gamma": float(gamma),
        "residual_kind": "softand" if float(gamma) != 0.0 else "none",
        "residual_spec": spec,
    }
    world_seed = derive_seed(int(seed), "ocv", f"g{gamma:g}", "world")
    seed_everything(world_seed)
    dataset, _params, _levels, _label = build_condition_world(
        "ml", EMB_DIR, "none", CTR, world_seed, world_options=opts,
    )
    return dataset


def _log(dataset, seed: int, gamma: float, train_n: int):
    sim = _simulate_from_embedding_policy(
        dataset, dataset["our_x"], dataset["our_a"], train_n,
        derive_seed(int(seed), "ocv", f"g{gamma:g}", "log"),
    )
    return get_train_data(
        int(dataset["n_actions"]), train_n, sim, np.arange(train_n), dataset["our_x"],
    )


@torch.no_grad()
def _row_terms(model, train, q_cf: torch.Tensor, device: torch.device):
    """Per-row policy probability, direct-method value, and q at the logged action."""
    model.eval()
    n = int(len(train["a"]))
    users = torch.as_tensor(np.asarray(train["x_idx"], dtype=np.int64), device=device)
    actions = torch.as_tensor(np.asarray(train["a"], dtype=np.int64), device=device)
    pi = np.empty(n, dtype=np.float64)
    direct = np.empty(n, dtype=np.float64)
    q_a = np.empty(n, dtype=np.float64)
    temp = max(float(model.temperature), 1e-8)
    for start in range(0, n, BATCH):
        end = min(start + BATCH, n)
        u = users[start:end]
        a = actions[start:end]
        logits = model._dot_scores(u) / temp
        log_z = torch.logsumexp(logits, dim=1)
        rows = torch.arange(end - start, device=device)
        pi[start:end] = torch.exp(logits[rows, a] - log_z).double().cpu().numpy()
        q_rows = q_cf[u]
        q_a[start:end] = q_rows[rows, a].double().cpu().numpy()
        prob = torch.exp(logits - log_z[:, None])
        direct[start:end] = (prob * q_rows).sum(dim=1).double().cpu().numpy()
    return pi, direct, q_a


def _values_at_policy(pi, direct, q_a, reward, pscore) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    pscore = np.maximum(np.asarray(pscore, dtype=np.float64), 1e-12)
    reward = np.asarray(reward, dtype=np.float64)
    weights = pi / pscore
    clipped = np.minimum(weights, CLIP)
    residual = reward - q_a
    values = {
        "dm": direct,
        "ips_raw": weights * reward,
        "ips_clip10": clipped * reward,
        "dr_raw": direct + weights * residual,
        "dr_clip10": direct + clipped * residual,
    }
    return values, weights * reward, weights


def _fit_arm(dataset, train, q_cf, device, seed: int, gamma: float, arm: str,
             epochs: int, k_splits: int) -> tuple[torch.nn.Module, list[dict], float]:
    model = _new_model(dataset, device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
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
    for epoch in range(epochs):
        if arm == "path":
            pi, direct, q_a = _row_terms(model, train, q_cf, device)
            values, validator, weights = _values_at_policy(pi, direct, q_a, reward, pscore)
            choice = select_surrogate(
                values, validator, weights, k=k_splits,
                rng=np.random.default_rng(derive_seed(int(seed), "ocv", f"g{gamma:g}", arm, epoch)),
            )
            used = current if choice.unresolved else choice.name
            if not choice.unresolved:
                current = choice.name
        else:
            choice = None
            used = arm
        loss_fn = losses[used]
        generator.manual_seed(derive_seed(int(seed), "ocv", f"g{gamma:g}", "batch", epoch))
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
        for name in ("dm", "ips_raw", "ips_clip10", "dr_clip10", "dr_raw"):
            record[f"upper_{name}"] = float(choice.upper[name]) if choice is not None else float("nan")
        rows.append(record)
        print(
            f"[seed {seed}] g={gamma:g} {arm} epoch {epoch} used={used} "
            f"pick={record['chosen']} unresolved={record['unresolved']} ess={record['ess_frac']:.4f}",
            flush=True,
        )
    return model, rows, time.perf_counter() - t0


def run_seed(seed: int, gammas: tuple[float, ...], epochs: int, train_n: int, k_splits: int) -> None:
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
            f"ctr={float(np.mean(train['r'])):.3f} catalog={dataset['n_actions']}",
            flush=True,
        )
        t_q = time.perf_counter()
        q_cf, _q_full = _crossfit_q(dataset, train, device, seed)
        print(f"[seed {seed}] g={gamma:g} reward model {time.perf_counter() - t_q:.1f}s", flush=True)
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
                "seed": int(seed),
                "gamma": float(gamma),
                "arm": arm,
                "greedy": greedy,
                "softmax": softmax,
                "logger_greedy": logger_greedy,
                "logger_softmax": logger_softmax,
                "seconds": seconds,
                "train_n": int(train_n),
                "epochs": int(epochs),
                "k_splits": int(k_splits),
            })
            paths.extend(epoch_rows)
            print(
                f"[seed {seed}] g={gamma:g} {arm} greedy={100 * greedy:.2f} "
                f"softmax={100 * softmax:.2f} {seconds:.1f}s",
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


def _pct(x: float) -> str:
    return f"{100.0 * float(x):.2f}"


def _merge(seeds: tuple[int, ...]) -> None:
    frames = [pd.read_csv(OUT_DIR / f"seed_{seed}.csv") for seed in seeds]
    paths = [pd.read_csv(OUT_DIR / f"seed_{seed}_path.csv") for seed in seeds]
    all_rows = pd.concat(frames, ignore_index=True)
    all_paths = pd.concat(paths, ignore_index=True)
    all_rows.to_csv(OUT_DIR / "results.csv", index=False)
    all_paths.to_csv(OUT_DIR / "paths.csv", index=False)
    lines = [
        "# Off-policy cross-validation learning pilot",
        "",
        "Greedy and softmax are oracle CTR, mean over the seeds below, in percentage points.",
        "The path arm retunes the surrogate every epoch. A frozen arm trains with that surrogate only.",
        "A one-point gap is one CTR point.",
        "",
    ]
    path = all_paths[all_paths["arm"] == "path"]
    for gamma, block in all_rows.groupby("gamma"):
        lines.append(f"## gamma = {gamma:g}")
        lines.append("")
        lines.append("| arm | greedy | softmax | seconds |")
        lines.append("|---|---:|---:|---:|")
        for arm in ARMS:
            sub = block[block["arm"] == arm]
            lines.append(
                f"| {arm} | {_pct(sub['greedy'].mean())} | {_pct(sub['softmax'].mean())} | "
                f"{float(sub['seconds'].mean()):.0f} |"
            )
        lines.append("")
        sub_path = path[path["gamma"] == gamma]
        resolved = sub_path[~sub_path["unresolved"].astype(bool)]
        n_res = int(len(resolved))
        n_all = int(len(sub_path))
        lines.append(f"Resolved epochs: {n_res} / {n_all}.")
        if n_res:
            counts = resolved["chosen"].value_counts(normalize=True)
            mode = str(counts.index[0])
            share = float(counts.iloc[0])
            bits = ", ".join(f"{name} {100 * float(share_i):.0f}%" for name, share_i in counts.items())
            lines.append(f"Resolved mix: {bits}.")
            lines.append(
                f"Constant-path kill (>=90% one surrogate): "
                f"{'yes' if share >= 0.90 else 'no'} ({mode} at {100 * share:.0f}%)."
            )
        lines.append("")
    text = "\n".join(lines)
    (OUT_DIR / "RESULTS.md").write_text(text + "\n")
    print(text, flush=True)


def _launch(args) -> None:
    procs = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gammas = " ".join(f"{g:g}" for g in args.gammas)
    for seed, gpu in zip(SEEDS, GPUS):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env.setdefault("OMP_NUM_THREADS", "8")
        env.setdefault("MKL_NUM_THREADS", "8")
        env.setdefault("OPENBLAS_NUM_THREADS", "8")
        log = OUT_DIR / f"seed_{seed}.log"
        handle = open(log, "w")
        cmd = [
            sys.executable, "-m", "training.run_ocv_learning",
            "--seed", str(seed),
            "--epochs", str(args.epochs),
            "--train-n", str(args.train_n),
            "--k-splits", str(args.k_splits),
            "--gammas", *gammas.split(),
        ]
        procs.append((
            seed,
            subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT),
            handle,
        ))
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
    parser.add_argument("--train-n", type=int, default=TRAIN_N)
    parser.add_argument("--k-splits", type=int, default=K_SPLITS)
    parser.add_argument("--gammas", type=float, nargs="+", default=list(GAMMAS))
    args = parser.parse_args()
    if args.seed is None:
        _launch(args)
    else:
        run_seed(int(args.seed), tuple(args.gammas), int(args.epochs), int(args.train_n), int(args.k_splits))


if __name__ == "__main__":
    main()
