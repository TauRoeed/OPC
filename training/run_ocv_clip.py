"""Per-epoch DR clip selection by the cross-validated gain of the step.

The logged sample is split once into equal learning and holdout halves. The
reward model and every gradient step use only the learning rows. Each epoch
starts from the current weights and takes one step under caps 100, 10, and 1.
The gain of a step is its unclipped doubly robust value minus the value of the
weights it started from. K variance-proportional splits of the holdout put the
cap's own clipped gain on one side and that unclipped gain on the other. The
split's score is the unclipped gain on the complement, and the step's score is
the lower t bound of those scores. The epoch keeps the best step when that
bound is positive, and otherwise stays. A tie keeps the looser cap. Fixed caps
train for the whole run with one cap. Nothing is trained without a cap.

    python -m training.run_ocv_clip --seeds 100 101 102 --gammas 0 1 10 100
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
from sklearn.linear_model import LogisticRegression

from models.custom_losses import DRPolicyLoss
from models.models import CFModel, RegressionModel, make_policy_transform
from training.run_ocv_learning import (
    BATCH,
    EPOCHS,
    GAMMAS,
    GPUS,
    LR,
    _device,
    _log,
    _row_terms,
    _values,
    _world,
)
from training.ocv_learning import ESS_FLOOR, _ess_frac, _slice_sizes, _t_crit
from training.run_policy_convolution import FOLDS, _q_matrix
from training.trainer_trials import _cf_model_inputs, _policy_temperature, _reward_action_context
from utils.seeding import derive_seed

ROOT = Path(__file__).resolve().parents[1]


def _out_dir(transform: str) -> Path:
    slug = str(transform).replace("+", "_")
    return ROOT / "artifacts" / f"ocv_dr_gain_{slug}"


TRIALS = tuple(range(100, 110))

HOLD_FRAC = 0.5
K_SPLITS = 100
CONFIDENCE = 0.95
ROW_KEYS = ("x", "a", "r", "x_idx", "pscore")
# Looser cap wins a tie of the lower bounds.
CANDIDATES = ("m100", "m10", "m1")
CLIP_M = {"m100": 100.0, "m10": 10.0, "m1": 1.0}


def _split_logged(logged, seed: int, gamma: float):
    """One frozen split. Selection uses the holdout; learning never does."""
    n = int(len(logged["a"]))
    rng = np.random.default_rng(derive_seed(int(seed), "ocv-dr", f"g{gamma:g}", "holdout"))
    perm = rng.permutation(n)
    n_hold = int(round(HOLD_FRAC * n))
    if n_hold < 2 or n_hold > n - 2:
        raise ValueError(f"holdout size {n_hold} is unusable for n={n}")

    def take(idx):
        out = {key: np.asarray(logged[key])[idx] for key in ROW_KEYS}
        out["num_data"] = int(len(idx))
        out["num_actions"] = logged["num_actions"]
        return out

    return take(perm[n_hold:]), take(perm[:n_hold])


def _make_loss(setting: str) -> DRPolicyLoss:
    return DRPolicyLoss(use_log_trick=False, weights=f"clip:{CLIP_M[setting]:g}")


def _fit_q(dataset, rows, action_context) -> RegressionModel:
    model = RegressionModel(
        n_actions=int(dataset["n_actions"]),
        action_context=action_context,
        base_model=LogisticRegression(C=1.0, random_state=12345),
        features="interaction",
    )
    model.fit(rows["x"], rows["a"], rows["r"], pscore=rows["pscore"])
    return model


def _crossfit_q(dataset, learn, device, seed: int) -> torch.Tensor:
    """Reward model fit on the learning rows only. Holdout rows never enter it."""
    action_context = _reward_action_context(dataset, dataset["our_a"])
    our_x = np.asarray(dataset["our_x"], dtype=np.float32)
    users = np.asarray(learn["x_idx"], dtype=np.int64)
    unique = np.unique(users)
    rng = np.random.default_rng(derive_seed(int(seed), "ocv-dr", "q-folds"))
    order = unique.copy()
    rng.shuffle(order)
    user_fold = np.full(int(dataset["n_users"]), -1, dtype=np.int64)
    q = torch.empty(int(dataset["n_users"]), int(dataset["n_actions"]), device=device)
    for held in np.array_split(order, FOLDS):
        if len(held) == 0:
            continue
        user_fold[held] = 0
        mask = np.isin(users, held, invert=True)
        sub = {key: np.asarray(learn[key])[mask] for key in ("x", "a", "r", "pscore")}
        fitted = _fit_q(dataset, sub, action_context)
        ids = torch.as_tensor(held, dtype=torch.int64, device=device)
        q[ids] = _q_matrix(fitted, our_x[held], device)
    full = _fit_q(dataset, learn, action_context)
    q_full = _q_matrix(full, our_x, device)
    missing = torch.as_tensor(user_fold < 0, device=device)
    q[missing] = q_full[missing]
    return q


def _build_model(dataset, device, transform: str) -> CFModel:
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
        **pop,
    )
    return model.to(device)


def _learn_tensors(learn, device):
    return (
        torch.as_tensor(np.asarray(learn["x_idx"], dtype=np.int64), device=device),
        torch.as_tensor(np.asarray(learn["a"], dtype=np.int64), device=device),
        torch.as_tensor(np.asarray(learn["r"], dtype=np.float64), dtype=torch.float32, device=device),
        torch.as_tensor(np.asarray(learn["pscore"], dtype=np.float64), dtype=torch.float32, device=device),
    )


def _one_epoch(model, opt, loss_fn, tensors, q, temp, generator):
    users, actions, rewards, pscore = tensors
    n = int(users.shape[0])
    model.train()
    order = torch.randperm(n, generator=generator)
    for start in range(0, n, BATCH):
        take = order[start : start + BATCH]
        u = users[take]
        logits = model._dot_scores(u) / temp
        log_z = torch.logsumexp(logits, dim=1, keepdim=True)
        pi = torch.exp(logits - log_z)
        loss = loss_fn(pscore[take], q[u], pi, rewards[take], actions[take])
        got = int(take.shape[0])
        if got != BATCH:
            loss = loss * (got / float(BATCH))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()


def _snapshot(model, opt):
    return (
        {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        _clone_tree(opt.state_dict()),
    )


def _clone_tree(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _clone_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_clone_tree(v) for v in obj)
    return obj


def _restore(model, opt, snap) -> None:
    model.load_state_dict(snap[0])
    opt.load_state_dict(snap[1])


def _new_opt(model):
    return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)


def _train_policy(dataset, learn, q, device, seed, gamma, setting, epochs, transform):
    model = _build_model(dataset, device, transform)
    opt = _new_opt(model)
    tensors = _learn_tensors(learn, device)
    temp = max(float(model.temperature), 1e-8)
    loss_fn = _make_loss(setting)
    generator = torch.Generator()
    for epoch in range(epochs):
        generator.manual_seed(derive_seed(int(seed), "ocv-dr", f"g{gamma:g}", "batch", setting, epoch))
        _one_epoch(model, opt, loss_fn, tensors, q, temp, generator)
    return model


def _dr_parts(model, rows, q, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Direct term, propensity ratio, and reward residual on ``rows``."""
    pi, direct, q_a = _row_terms(model, rows, q, device)
    pscore = np.maximum(np.asarray(rows["pscore"], dtype=np.float64), 1e-12)
    reward = np.asarray(rows["r"], dtype=np.float64)
    return direct, pi / pscore, reward - q_a


def _dr_value(direct, weights, residual, cap: float | None) -> np.ndarray:
    used = weights if cap is None else np.minimum(weights, float(cap))
    return direct + used * residual


def _gain_bound(clipped_gain: np.ndarray, raw_gain: np.ndarray, perms: list[np.ndarray]) -> tuple[float, int]:
    """Lower t bound of the unclipped gain on the validator side of each split."""
    n_cand, _n_val = _slice_sizes(clipped_gain, raw_gain)
    means = np.array([float(raw_gain[perm[n_cand:]].mean()) for perm in perms], dtype=np.float64)
    se = float(means.std(ddof=1) / np.sqrt(means.size))
    bound = float(means.mean() - _t_crit(means.size, CONFIDENCE) * se)
    return bound, n_cand


def _fit_path(dataset, learn, hold, q, device, seed, gamma, epochs, transform, k_splits: int):
    """Each epoch tries every cap and keeps a step only when its validated gain clears zero."""
    model = _build_model(dataset, device, transform)
    opt = _new_opt(model)
    tensors = _learn_tensors(learn, device)
    temp = max(float(model.temperature), 1e-8)
    generator = torch.Generator()
    chosen = []
    n_hold = int(hold["num_data"])
    for epoch in range(epochs):
        base = _snapshot(model, opt)
        old_direct, old_weights, old_residual = _dr_parts(model, hold, q, device)
        rng = np.random.default_rng(derive_seed(int(seed), "ocv-dr", f"g{gamma:g}", "cv", epoch))
        perms = [rng.permutation(n_hold) for _ in range(int(k_splits))]
        best = None
        for index, setting in enumerate(CANDIDATES):
            _restore(model, opt, base)
            generator.manual_seed(derive_seed(int(seed), "ocv-dr", f"g{gamma:g}", "batch", epoch))
            _one_epoch(model, opt, _make_loss(setting), tensors, q, temp, generator)
            new_direct, new_weights, new_residual = _dr_parts(model, hold, q, device)
            ess = _ess_frac(new_weights)
            if ess < ESS_FLOOR:
                print(
                    f"[seed {seed}] g={gamma:g} epoch {epoch} {setting} skipped ess={ess:.4f}",
                    flush=True,
                )
                continue
            cap = CLIP_M[setting]
            raw_gain = _dr_value(new_direct, new_weights, new_residual, None) - _dr_value(
                old_direct, old_weights, old_residual, None,
            )
            clipped_gain = _dr_value(new_direct, new_weights, new_residual, cap) - _dr_value(
                old_direct, old_weights, old_residual, cap,
            )
            bound, n_cand = _gain_bound(clipped_gain, raw_gain, perms)
            if bound <= 0.0:
                print(
                    f"[seed {seed}] g={gamma:g} epoch {epoch} {setting} "
                    f"bound={bound:.4f} n_cand={n_cand} rejected",
                    flush=True,
                )
                continue
            # Higher lower bound wins. A tie keeps the looser cap.
            rank = (bound, -index)
            if best is None or rank > best[0]:
                best = (rank, setting, _snapshot(model, opt), n_cand)
        if best is None:
            _restore(model, opt, base)
            chosen.append("stay")
            print(f"[seed {seed}] g={gamma:g} epoch {epoch} kept stay", flush=True)
            continue
        _restore(model, opt, best[2])
        chosen.append(best[1])
        print(
            f"[seed {seed}] g={gamma:g} epoch {epoch} kept {best[1]} "
            f"bound={best[0][0]:.4f} n_cand={best[3]}",
            flush=True,
        )
    return model, chosen


def _record(rows, seed, gamma, method, greedy, softmax, seconds, path):
    rows.append({
        "seed": int(seed), "gamma": float(gamma), "method": method,
        "greedy": float(greedy), "softmax": float(softmax),
        "seconds": float(seconds), "path": "" if path is None else " ".join(path),
    })


def run_seed(seed, gammas, epochs, train_n, transform: str, k_splits: int) -> None:
    device = _device()
    rows = []
    out_dir = _out_dir(transform)
    out_dir.mkdir(parents=True, exist_ok=True)
    for gamma in gammas:
        print(f"[seed {seed}] building SoftAND gamma={gamma:g}", flush=True)
        dataset = _world(seed, gamma)
        logged = _log(dataset, seed, gamma, train_n)
        learn, hold = _split_logged(logged, seed, gamma)
        print(
            f"[seed {seed}] g={gamma:g} learn={learn['num_data']} holdout={hold['num_data']}",
            flush=True,
        )
        t_q = time.perf_counter()
        q = _crossfit_q(dataset, learn, device, seed)
        print(f"[seed {seed}] g={gamma:g} reward model {time.perf_counter() - t_q:.1f}s", flush=True)
        for setting in CANDIDATES:
            t0 = time.perf_counter()
            model = _train_policy(dataset, learn, q, device, seed, gamma, setting, epochs, transform)
            greedy, softmax = _values(dataset, model)
            seconds = time.perf_counter() - t0
            _record(rows, seed, gamma, setting, greedy, softmax, seconds, None)
            print(f"[seed {seed}] g={gamma:g} {setting} greedy={100 * greedy:.2f} {seconds:.1f}s", flush=True)
            del model
            torch.cuda.empty_cache()
        t0 = time.perf_counter()
        model, chosen = _fit_path(
            dataset, learn, hold, q, device, seed, gamma, epochs, transform, k_splits,
        )
        greedy, softmax = _values(dataset, model)
        seconds = time.perf_counter() - t0
        _record(rows, seed, gamma, "select", greedy, softmax, seconds, chosen)
        print(f"[seed {seed}] g={gamma:g} select greedy={100 * greedy:.2f} {seconds:.1f}s", flush=True)
        del model, q
        torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / f"seed_{seed}.csv", index=False)
    print(f"[seed {seed}] wrote {out_dir / f'seed_{seed}.csv'}", flush=True)


def _interval(values: np.ndarray) -> tuple[float, float, float]:
    """Mean and two-sided 95% t interval across trials, in percentage points."""
    from scipy.stats import t
    x = np.asarray(values, dtype=np.float64) * 100.0
    n = int(x.size)
    mean = float(x.mean())
    if n < 2:
        return mean, mean, mean
    half = float(t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n))
    return mean, mean - half, mean + half


def _fmt_ci(mean, lo, hi) -> str:
    return f"{mean:.2f} [{lo:.2f}, {hi:.2f}]"


def _merge(seeds, transform: str, k_splits: int) -> None:
    out_dir = _out_dir(transform)
    all_rows = pd.concat([pd.read_csv(out_dir / f"seed_{s}.csv") for s in seeds], ignore_index=True)
    all_rows.to_csv(out_dir / "results.csv", index=False)
    methods = ("select",) + CANDIDATES
    n = int(all_rows["seed"].nunique())
    lines = [
        "# Per-epoch DR clip selection",
        "",
        f"Policy class: {transform}.",
        f"{n} trials. Each epoch tries caps 100, 10, and 1 from the same weights.",
        "The gain is the unclipped DR value of the step minus the value of the weights it left.",
        f"{k_splits} variance-proportional splits put the clipped gain on one side and the",
        f"unclipped gain on the other. The score is the lower t bound of the unclipped gain",
        f"on the complement (one-sided {CONFIDENCE:.0%}). A non-positive bound keeps the previous weights.",
        f"ESS floor {ESS_FLOOR:g}. The fixed rows train with one cap for every epoch.",
        "",
        "Oracle greedy CTR, percentage points. The interval is a two-sided 95% t interval across trials.",
        "",
    ]
    for gamma, block in all_rows.groupby("gamma"):
        wide = block.pivot(index="seed", columns="method", values="greedy")
        lines += [f"## gamma = {gamma:g}", "", "| method | mean [95% CI] |", "|---|---:|"]
        stats = {}
        for method in methods:
            stats[method] = _interval(wide[method].to_numpy())
            lines.append(f"| {method} | {_fmt_ci(*stats[method])} |")
        lines.append("")
        lines.append("Paired difference, selection minus the fixed cap, same trials.")
        lines.append("")
        lines.append("| contrast | mean [95% CI] |")
        lines.append("|---|---:|")
        for method in CANDIDATES:
            diff = _interval((wide["select"] - wide[method]).to_numpy())
            # _interval multiplies by 100, and the difference of proportions is already the right scale
            # only if we pass the raw difference. wide is in fraction, so this is correct.
            lines.append(f"| select - {method} | {_fmt_ci(*diff)} |")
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
            used = {gpu for _seed, gpu, _proc, _handle in running}
            gpu = next(gpu for gpu in GPUS if gpu not in used)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env.setdefault("OMP_NUM_THREADS", "8")
            log = out_dir / f"seed_{seed}.log"
            handle = open(log, "w")
            cmd = [
                sys.executable, "-m", "training.run_ocv_clip", "--seed", str(seed),
                "--epochs", str(args.epochs), "--train-n", str(args.train_n),
                "--policy-transform", str(args.policy_transform),
                "--k", str(args.k),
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
    _merge(seeds, str(args.policy_transform), int(args.k))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--train-n", type=int, default=100_000)
    parser.add_argument("--policy-transform", type=str, default="linear")
    parser.add_argument("--k", type=int, default=K_SPLITS)
    parser.add_argument("--gammas", type=float, nargs="+", default=list(GAMMAS))
    args = parser.parse_args()
    if int(args.k) < 2:
        raise SystemExit(f"k must be at least 2, got {args.k}")
    if args.seed is None:
        _launch(args)
    else:
        run_seed(
            int(args.seed), tuple(args.gammas), int(args.epochs), int(args.train_n),
            str(args.policy_transform), int(args.k),
        )


if __name__ == "__main__":
    main()
