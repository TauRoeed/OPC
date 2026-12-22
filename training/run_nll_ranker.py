"""One self-normalized clip for every policy, chosen by split regret.

The logged rows are the greedy policy: weight 1/p when the logged item is the
greedy item, otherwise 0. Each ranker is self-normalized doubly robust at clip
1, 10, 100, or unclipped. On 100 variance-sized splits of one holdout half, a
ranker names a winner on its slice and inverse propensity names a winner on
the complement. The loss is the complement's value of its own winner minus
its value of the ranker's winner. The smallest mean loss plus one standard
error keeps one ranker. That ranker scores every policy on the other half.

    python -m training.run_nll_ranker --seeds 100 101 102 --gammas 0 1 10 100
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

from training.ocv_learning import _slice_sizes
from training.run_clip_mse import _build
from training.run_nll_grid import GAMMAS, SPECS, TRIALS, _nll_state, _train_nll
from training.run_ocv_clip import _crossfit_q, _split_logged
from training.run_ocv_learning import BATCH, GPUS, _device, _log, _values, _world
from utils.seeding import derive_seed

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "ocv_nll_ranker"
K_SPLITS = 100
RANKERS = (("m1", 1.0), ("m10", 10.0), ("m100", 100.0), ("raw", None))


def _used(weights: np.ndarray, cap) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    return weights if cap is None else np.minimum(weights, float(cap))


def _sn(direct, weights, residual, idx, cap) -> float:
    used = _used(weights, cap)[idx]
    total = float(used.sum())
    base = float(np.asarray(direct, dtype=np.float64)[idx].mean())
    if not np.isfinite(total) or total <= 1e-30:
        return base
    correction = float(np.dot(used, np.asarray(residual, dtype=np.float64)[idx]) / total)
    return base + correction


def _ips(weights, reward, idx) -> float:
    return float(np.mean(np.asarray(weights, dtype=np.float64)[idx] * np.asarray(reward, dtype=np.float64)[idx]))


@torch.no_grad()
def _residual(hold, q, device) -> tuple[np.ndarray, np.ndarray]:
    users = torch.as_tensor(np.asarray(hold["x_idx"], dtype=np.int64), device=device)
    actions = torch.as_tensor(np.asarray(hold["a"], dtype=np.int64), device=device)
    n = int(users.shape[0])
    q_a = np.empty(n, dtype=np.float64)
    for start in range(0, n, BATCH):
        end = min(start + BATCH, n)
        u = users[start:end]
        a = actions[start:end]
        rows = torch.arange(end - start, device=device)
        q_a[start:end] = q[u][rows, a].double().cpu().numpy()
    reward = np.asarray(hold["r"], dtype=np.float64)
    return reward, reward - q_a


@torch.no_grad()
def _greedy_rows(model, hold, q, device) -> tuple[np.ndarray, np.ndarray]:
    """q at the greedy item, and 1/p on rows whose logged item is that item."""
    model.eval()
    users = torch.as_tensor(np.asarray(hold["x_idx"], dtype=np.int64), device=device)
    actions = torch.as_tensor(np.asarray(hold["a"], dtype=np.int64), device=device)
    n = int(users.shape[0])
    direct = np.empty(n, dtype=np.float64)
    match = np.empty(n, dtype=bool)
    for start in range(0, n, BATCH):
        end = min(start + BATCH, n)
        u = users[start:end]
        a = actions[start:end]
        greedy = model._dot_scores(u).argmax(dim=1)
        rows = torch.arange(end - start, device=device)
        direct[start:end] = q[u][rows, greedy].double().cpu().numpy()
        match[start:end] = (greedy == a).detach().cpu().numpy()
    pscore = np.maximum(np.asarray(hold["pscore"], dtype=np.float64), 1e-12)
    return direct, np.where(match, 1.0 / pscore, 0.0)


def _n_cand(policies, residual, reward, cap) -> int:
    n_cand = 1
    for policy in policies:
        used = _used(policy["weights"], cap)
        mean_u = float(used.mean())
        if not np.isfinite(mean_u) or mean_u <= 1e-30:
            mean_u = 1e-30
        rows = policy["direct"] + used * residual / mean_u
        n_c, _n_val = _slice_sizes(rows, policy["weights"] * reward)
        n_cand = max(n_cand, int(n_c))
    return n_cand


def _choose_ranker(policies, residual, reward, rng) -> str:
    n = int(reward.shape[0])
    perms = [rng.permutation(n) for _ in range(K_SPLITS)]
    best = None
    for index, (name, cap) in enumerate(RANKERS):
        n_cand = _n_cand(policies, residual, reward, cap)
        losses = np.empty(K_SPLITS, dtype=np.float64)
        for i, perm in enumerate(perms):
            cand, held = perm[:n_cand], perm[n_cand:]
            scores = np.array([
                _sn(policy["direct"], policy["weights"], residual, cand, cap) for policy in policies
            ])
            vals = np.array([_ips(policy["weights"], reward, held) for policy in policies])
            losses[i] = float(vals.max() - vals[int(scores.argmax())])
        se = float(losses.std(ddof=1) / np.sqrt(K_SPLITS))
        upper = float(losses.mean() + se)
        rank = (upper, index)
        if best is None or rank < best[0]:
            best = (rank, name)
    return str(best[1])


def _take(policies, residual, reward, idx):
    subset = []
    for policy in policies:
        subset.append({
            "name": policy["name"],
            "direct": policy["direct"][idx],
            "weights": policy["weights"][idx],
            "greedy": policy["greedy"],
            "softmax": policy["softmax"],
        })
    return subset, residual[idx], reward[idx]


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
        n = int(reward.shape[0])
        rng = np.random.default_rng(derive_seed(int(seed), "nll-ranker", f"g{gamma:g}", "half"))
        perm = rng.permutation(n)
        cut = n // 2
        policies = []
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
            policies.append({
                "name": name, "direct": direct, "weights": weights,
                "greedy": float(greedy), "softmax": float(softmax),
            })
            print(
                f"[seed {seed}] g={gamma:g} {name} greedy={100 * greedy:.2f} "
                f"soft={100 * softmax:.2f} match={100 * float((weights > 0).mean()):.2f}",
                flush=True,
            )
        del trained, q
        torch.cuda.empty_cache()
        choice, choice_residual, choice_reward = _take(policies, residual, reward, perm[:cut])
        ranker = _choose_ranker(
            choice, choice_residual, choice_reward,
            np.random.default_rng(derive_seed(int(seed), "nll-ranker", f"g{gamma:g}", "splits")),
        )
        eval_idx = perm[cut:]
        caps = {name: cap for name, cap in RANKERS}
        print(f"[seed {seed}] g={gamma:g} ranker={ranker}", flush=True)
        for policy in policies:
            row = {
                "seed": int(seed), "gamma": float(gamma), "model": policy["name"],
                "greedy": policy["greedy"], "softmax": policy["softmax"],
                "ranker": ranker,
                "match": float((policy["weights"] > 0).mean()),
            }
            for name, cap in RANKERS:
                row[f"score_{name}"] = _sn(
                    policy["direct"], policy["weights"], residual, eval_idx, cap,
                )
            row["score"] = row[f"score_{ranker}"]
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT_DIR / f"seed_{seed}.csv", index=False)
    print(f"[seed {seed}] wrote {OUT_DIR / f'seed_{seed}.csv'}", flush=True)


def _pick(block: pd.DataFrame, column: str) -> str:
    return str(block.loc[block[column].idxmax(), "model"])


def _hits(block: pd.DataFrame, column: str) -> tuple[int, float]:
    hits = 0
    regrets = []
    for _seed, one in block.groupby("seed"):
        truth = _pick(one, "greedy")
        choice = _pick(one, column)
        hits += int(choice == truth)
        true_value = float(one.loc[one["model"] == truth, "greedy"].iloc[0])
        got = float(one.loc[one["model"] == choice, "greedy"].iloc[0])
        regrets.append(100.0 * (true_value - got))
    return hits, float(np.mean(regrets))


def _merge(seeds) -> None:
    frame = pd.concat([pd.read_csv(OUT_DIR / f"seed_{s}.csv") for s in seeds], ignore_index=True)
    frame.to_csv(OUT_DIR / "results.csv", index=False)
    names = [spec[0] for spec in SPECS]
    lines = [
        "# One ranker chosen by split regret",
        "",
        "Weight is 1/p when the logged item is the greedy item, else 0.",
        "score = mean(q at the greedy item) + sum(clipped weight * residual) / sum(clipped weight).",
        "The ranker is chosen on one half. Scores below are that clip on the other half.",
        "Hits use the true greedy click rate. Figures are means over seeds, in percentage points.",
        "",
    ]
    scorers = (
        ("chosen ranker", "score"),
        ("clip 1", "score_m1"),
        ("clip 10", "score_m10"),
        ("clip 100", "score_m100"),
        ("unclipped", "score_raw"),
    )
    for gamma, block in frame.groupby("gamma"):
        lines.append(f"## gamma = {gamma:g}")
        lines.append("")
        lines.append("| model | greedy | softmax |")
        lines.append("|---|---:|---:|")
        for name in names:
            sub = block[block["model"] == name]
            lines.append(
                f"| {name} | {100 * sub['greedy'].mean():.1f} | {100 * sub['softmax'].mean():.1f} |"
            )
        counts = block.drop_duplicates("seed")["ranker"].value_counts()
        picked = ", ".join(f"{name} {int(count)}" for name, count in counts.items())
        lines.append("")
        lines.append(f"Ranker chosen: {picked}.")
        lines.append("")
        n = int(block["seed"].nunique())
        lines.append(f"| scorer | greedy hits / {n} | regret |")
        lines.append("|---|---:|---:|")
        for label, column in scorers:
            hits, regret = _hits(block, column)
            lines.append(f"| {label} | {hits} | {regret:.1f} |")
        lines.append("")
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
                sys.executable, "-m", "training.run_nll_ranker", "--seed", str(seed),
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
