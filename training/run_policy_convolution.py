"""Locked policy-convolution trial.

One placement: kNN smoothing of the DR correction, direct gradient, harmonic
weights 0.1, the study's linear policy class. No hyperparameter search.
MovieLens and KuaiRec, bias none, spread logger (high mismatch, small n).
Three seeds. Oracle greedy value is the learning metric. Off-policy estimates
on a held-out log are recorded and do not choose the arm.

Run all seeds (one process per seed, one GPU each):

    python -m training.run_policy_convolution

One seed:

    python -m training.run_policy_convolution --seed 0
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
from models.policy_convolution import (
    clpi_loss,
    item_knn,
    log_pi_bar,
    logging_neighbor_mean,
    pc_dr_loss,
    shuffled_item_knn,
)
from training.run_full_study import build_condition_world
from training.trainer_trials import (
    _cf_model_inputs,
    _policy_greedy_reward_from_embeddings,
    _policy_reward_from_embeddings,
    _policy_temperature,
    _reward_action_context,
    _simulate_from_embedding_policy,
)
from utils.seeding import derive_seed, seed_everything
from utils.simulation_utils import _normalized_prior, get_train_data

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "BPR" / "embeddings"
OUT_DIR = ROOT / "artifacts" / "policy_convolution"

DATASETS = ("ml", "kuairec")
SEEDS = (0, 1, 2)
GPUS = (0, 3, 1)  # leave the busiest device to the jobs already on it
TRAIN_N = 5000
OPE_N = 10000
EPOCHS = 15
LR = 1e-3
BATCH = 1024
HARMONIC = 0.1
FOLDS = 5
CTR = 0.1


def _device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("this trial trains on CUDA")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda:0")


def _q_matrix(model: RegressionModel, context: np.ndarray, device: torch.device) -> torch.Tensor:
    """Closed-form logistic q for every row of ``context`` and every item."""
    parts = model.linear_qhat_parts(0)
    if parts is None:
        raise RuntimeError("the reward model has no closed form")
    w_context, action_scores, kind, w_interaction = parts
    n = int(context.shape[0])
    n_actions = int(np.asarray(model.action_context).shape[0])
    if kind == "constant":
        return torch.full((n, n_actions), float(action_scores[0]), device=device)
    x = torch.as_tensor(np.asarray(context, dtype=np.float32), device=device)
    logits = x @ torch.as_tensor(w_context, dtype=torch.float32, device=device)
    logits = logits[:, None] + torch.as_tensor(action_scores, dtype=torch.float32, device=device)[None, :]
    if w_interaction is not None:
        ac = torch.as_tensor(np.asarray(model.action_context, dtype=np.float32), device=device)
        wi = torch.as_tensor(w_interaction, dtype=torch.float32, device=device)
        logits = logits + (x * wi) @ ac.T
    return torch.sigmoid(logits)


def _fit_regression(dataset, rows, action_context) -> RegressionModel:
    model = RegressionModel(
        n_actions=int(dataset["n_actions"]),
        action_context=action_context,
        base_model=LogisticRegression(random_state=12345),
        features="interaction",
    )
    model.fit(rows["x"], rows["a"], rows["r"], pscore=rows["pscore"])
    return model


def _crossfit_q(dataset, train, device: torch.device, seed: int):
    """Per-user q from the fold that did not see that user, plus a full-data q for held-out rows."""
    action_context = _reward_action_context(dataset, dataset["our_a"])
    our_x = np.asarray(dataset["our_x"], dtype=np.float32)
    users = np.asarray(train["x_idx"], dtype=np.int64)
    unique = np.unique(users)
    rng = np.random.default_rng(derive_seed(int(seed), "q-folds"))
    order = unique.copy()
    rng.shuffle(order)
    folds = np.array_split(order, FOLDS)
    user_fold = np.full(int(dataset["n_users"]), -1, dtype=np.int64)
    q = torch.empty(int(dataset["n_users"]), int(dataset["n_actions"]), device=device)
    for fold, held in enumerate(folds):
        if len(held) == 0:
            continue
        user_fold[held] = fold
        mask = np.isin(users, held, invert=True)
        if int(mask.sum()) == 0:
            raise RuntimeError(f"fold {fold} left no training rows")
        sub = {key: np.asarray(train[key])[mask] for key in ("x", "a", "r", "pscore")}
        fitted = _fit_regression(dataset, sub, action_context)
        ids = torch.as_tensor(held, dtype=torch.int64, device=device)
        q[ids] = _q_matrix(fitted, our_x[held], device)
    full = _fit_regression(dataset, train, action_context)
    q_full = _q_matrix(full, our_x, device)
    missing = torch.as_tensor(user_fold < 0, device=device)
    q[missing] = q_full[missing]
    return q, q_full


def _graphs(dataset, device: torch.device, seed: int) -> dict[str, np.ndarray]:
    logger = np.asarray(dataset["our_a"], dtype=np.float32)
    true = np.asarray(dataset["env"].emb_a, dtype=np.float32)
    graphs = {
        "logger-1": item_knn(logger, 1, device=device),
        "logger-16": item_knn(logger, 16, device=device),
        "shuffle-16": shuffled_item_knn(logger, 16, seed=derive_seed(seed, "shuffle-knn"), device=device),
    }
    if int(dataset["n_actions"]) > 5000:
        graphs["privileged-16"] = item_knn(true, 16, device=device)
    else:
        graphs["logger-64"] = item_knn(logger, 64, device=device)
    return graphs


def _new_model(dataset, device: torch.device) -> CFModel:
    our_x, our_a = dataset["our_x"], dataset["our_a"]
    x, a, pop = _cf_model_inputs(dataset, our_x, our_a)
    model = CFModel(
        int(dataset["n_users"]),
        int(dataset["n_actions"]),
        int(x.shape[1]),
        initial_user_embeddings=torch.as_tensor(np.asarray(x, dtype=np.float32)),
        initial_actions_embeddings=torch.as_tensor(np.asarray(a, dtype=np.float32)),
        user_transform=make_policy_transform("linear", int(x.shape[1])),
        action_transform=make_policy_transform("linear", int(a.shape[1])),
        temperature=_policy_temperature(dataset),
        learn_logit_scale=False,
        **pop,
    )
    return model.to(device)


def _batch_loss(kind, model, batch, q_cf, knn, mu, tau):
    users, actions, rewards, pscore = batch
    logits = model._dot_scores(users) / max(float(model.temperature), 1e-8)
    if kind == "clpi":
        return clpi_loss(logits, actions, rewards, pscore, tau=tau)
    return pc_dr_loss(logits, actions, rewards, q_cf[users], mu, knn, harmonic_lambda=HARMONIC)


def _train(dataset, train, q_cf, kind, knn, mu_bar, device, seed: int) -> tuple[CFModel, float]:
    model = _new_model(dataset, device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    n = int(len(train["a"]))
    users = torch.as_tensor(np.asarray(train["x_idx"], dtype=np.int64), device=device)
    actions = torch.as_tensor(np.asarray(train["a"], dtype=np.int64), device=device)
    rewards = torch.as_tensor(np.asarray(train["r"], dtype=np.float32), device=device)
    pscore = torch.as_tensor(np.asarray(train["pscore"], dtype=np.float32), device=device)
    mu = torch.as_tensor(np.asarray(mu_bar, dtype=np.float32), device=device)
    knn_t = torch.as_tensor(knn, dtype=torch.int64, device=device)
    tau = 1.0 / float(dataset["n_actions"])
    generator = torch.Generator()
    generator.manual_seed(derive_seed(seed, "minibatches"))
    nominal = BATCH
    t0 = time.perf_counter()
    model.train()
    for _epoch in range(EPOCHS):
        order = torch.randperm(n, generator=generator)
        for start in range(0, n, nominal):
            take = order[start : start + nominal]
            loss = _batch_loss(
                kind, model,
                (users[take], actions[take], rewards[take], pscore[take]),
                q_cf, knn_t, mu[take], tau,
            )
            rows = int(take.shape[0])
            if rows != nominal:
                loss = loss * (rows / float(nominal))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    return model, time.perf_counter() - t0


def _check_k1_matches_dr(dataset, train, q_cf, mu_bar, knn, device) -> None:
    """Abort if the k = 1 convolution is not the study's direct harmonic DR loss."""
    n = min(256, int(len(train["a"])))
    users = torch.as_tensor(np.asarray(train["x_idx"][:n], dtype=np.int64), device=device)
    actions = torch.as_tensor(np.asarray(train["a"][:n], dtype=np.int64), device=device)
    rewards = torch.as_tensor(np.asarray(train["r"][:n], dtype=np.float32), device=device)
    pscore = torch.as_tensor(np.asarray(train["pscore"][:n], dtype=np.float32), device=device)
    mu = torch.as_tensor(np.asarray(mu_bar[:n], dtype=np.float32), device=device)
    knn_t = torch.as_tensor(knn, dtype=torch.int64, device=device)
    model = _new_model(dataset, device)
    model.eval()
    logits = (model._dot_scores(users) / max(float(model.temperature), 1e-8)).detach().requires_grad_(True)
    pc = pc_dr_loss(logits, actions, rewards, q_cf[users], pscore, knn_t, harmonic_lambda=HARMONIC)
    pi = torch.softmax(logits, dim=1)
    ref = DRPolicyLoss(use_log_trick=False, weights="harmonic:0.1")(
        pscore, q_cf[users], pi, rewards, actions
    )
    if not torch.allclose(pc, ref, rtol=1e-4, atol=1e-5):
        raise RuntimeError(f"k=1 convolution loss {float(pc)} != DR loss {float(ref)}")
    gap = float(np.max(np.abs(np.asarray(train["pscore"][:n], dtype=np.float64) - np.asarray(mu_bar[:n]))))
    if gap > 1e-5:
        raise RuntimeError(f"k=1 logging convolution disagrees with stored propensities by {gap}")


@torch.no_grad()
def _ope(model, rows, q_full, mu_pc, knn, device):
    """Mean DR and PC-DR (k given by knn / mu_pc) on a held-out log, plus ESS of each weight."""
    users = torch.as_tensor(np.asarray(rows["x_idx"], dtype=np.int64), device=device)
    actions = torch.as_tensor(np.asarray(rows["a"], dtype=np.int64), device=device)
    rewards = torch.as_tensor(np.asarray(rows["r"], dtype=np.float32), device=device)
    pscore = torch.as_tensor(np.asarray(rows["pscore"], dtype=np.float32), device=device)
    mu = torch.as_tensor(np.asarray(mu_pc, dtype=np.float32), device=device)
    knn_t = torch.as_tensor(knn, dtype=torch.int64, device=device)
    model.eval()
    dr_sum = pc_sum = 0.0
    w_sum = w2_sum = pcw_sum = pcw2_sum = 0.0
    n = int(users.shape[0])
    for start in range(0, n, 1024):
        end = min(start + 1024, n)
        u, a = users[start:end], actions[start:end]
        logits = model._dot_scores(u) / max(float(model.temperature), 1e-8)
        log_z = torch.logsumexp(logits, dim=1)
        pi_a = torch.exp(logits[torch.arange(end - start, device=device), a] - log_z)
        q_rows = q_full[u]
        q_a = q_rows[torch.arange(end - start, device=device), a]
        pi = torch.exp(logits - log_z[:, None])
        direct = (pi * q_rows).sum(dim=1)
        w = pi_a / pscore[start:end].clamp(min=1e-10)
        dr_sum += float((w * (rewards[start:end] - q_a) + direct).double().sum())
        w_sum += float(w.double().sum())
        w2_sum += float(w.double().square().sum())
        pi_bar = log_pi_bar(logits, a, knn_t).exp()
        wpc = pi_bar / mu[start:end].clamp(min=1e-10)
        pc_sum += float((wpc * (rewards[start:end] - q_a) + direct).double().sum())
        pcw_sum += float(wpc.double().sum())
        pcw2_sum += float(wpc.double().square().sum())
    def ess(s, s2):
        return float((s * s) / max(s2, 1e-30) / n)
    return dr_sum / n, pc_sum / n, ess(w_sum, w2_sum), ess(pcw_sum, pcw2_sum)


def _values(dataset, model) -> tuple[float, float]:
    user_emb, item_emb = model.get_params()
    user_emb = user_emb.detach().cpu().numpy()
    item_emb = item_emb.detach().cpu().numpy()
    greedy = float(_policy_greedy_reward_from_embeddings(dataset, user_emb, item_emb))
    softmax = float(_policy_reward_from_embeddings(dataset, user_emb, item_emb))
    return greedy, softmax


def _greedy_q(dataset, q_full: torch.Tensor) -> float:
    best = q_full.argmax(dim=1).detach().cpu().numpy().astype(np.int64)
    users = np.arange(int(dataset["n_users"]), dtype=np.int64)
    reward = np.asarray(dataset["env"].reward_prob(users, best), dtype=np.float64)
    return float(np.dot(_normalized_prior(dataset), reward))


def _split(dataset, seed: int):
    our_x, our_a = dataset["our_x"], dataset["our_a"]
    sim = _simulate_from_embedding_policy(
        dataset, our_x, our_a, TRAIN_N + OPE_N, derive_seed(seed, "log")
    )
    train = get_train_data(int(dataset["n_actions"]), TRAIN_N, sim, np.arange(TRAIN_N), our_x)
    ope = get_train_data(
        int(dataset["n_actions"]), OPE_N, sim, np.arange(TRAIN_N, TRAIN_N + OPE_N), our_x
    )
    return train, ope


def _arms(dataset_name: str):
    arms = [
        ("dr", 1, "logger"),
        ("pc", 16, "logger"),
        ("pc", 16, "shuffle"),
        ("clpi", 1, "none"),
    ]
    if dataset_name == "ml":
        arms.append(("pc", 64, "logger"))
    else:
        arms.append(("pc", 16, "privileged"))
    return arms


def _graph_for(graphs, kind, k, graph):
    if kind == "clpi":
        return graphs["logger-1"]
    if graph == "privileged":
        return graphs["privileged-16"]
    if graph == "shuffle":
        return graphs["shuffle-16"]
    return graphs[f"logger-{k}"]


def run_seed(seed: int) -> pd.DataFrame:
    device = _device()
    rows = []
    for name in DATASETS:
        print(f"[seed {seed}] building {name}", flush=True)
        seed_everything(derive_seed(seed, name, "world"))
        dataset, _params, _levels, _label = build_condition_world(
            name, EMB_DIR, "none", CTR, derive_seed(seed, name, "world"),
            world_options={"logger_greedy_share": "off"},
        )
        t_split = time.perf_counter()
        train, ope = _split(dataset, seed)
        print(f"[seed {seed}] {name} log {time.perf_counter() - t_split:.1f}s "
              f"ctr={float(np.mean(train['r'])):.3f} catalog={dataset['n_actions']}", flush=True)
        t_q = time.perf_counter()
        q_cf, q_full = _crossfit_q(dataset, train, device, seed)
        print(f"[seed {seed}] {name} reward model {time.perf_counter() - t_q:.1f}s", flush=True)
        graphs = _graphs(dataset, device, seed)
        mu = {
            key: logging_neighbor_mean(
                dataset["our_x"], dataset["our_a"], train["x_idx"], train["a"], index,
                _policy_temperature(dataset), device=device,
            )
            for key, index in graphs.items()
        }
        mu_ope = logging_neighbor_mean(
            dataset["our_x"], dataset["our_a"], ope["x_idx"], ope["a"], graphs["logger-16"],
            _policy_temperature(dataset), device=device,
        )
        _check_k1_matches_dr(dataset, train, q_cf, mu["logger-1"], graphs["logger-1"], device)

        logger_model = _new_model(dataset, device)  # delta = 0: the logging policy
        logger_greedy, logger_softmax = _values(dataset, logger_model)
        ope_dr, ope_pc, ess_dr, ess_pc = _ope(
            logger_model, ope, q_full, mu_ope, graphs["logger-16"], device
        )
        rows.append(_row(name, seed, "logger", 1, "logger", logger_greedy, logger_softmax,
                         ope_dr, ope_pc, ess_dr, ess_pc, 0.0))
        rows.append(_row(name, seed, "greedy_q", 0, "none", _greedy_q(dataset, q_full),
                         float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), 0.0))
        del logger_model

        for kind, k, graph in _arms(name):
            index = _graph_for(graphs, kind, k, graph)
            mu_bar = np.asarray(train["pscore"], dtype=np.float64) if kind == "clpi" else mu[
                "logger-1" if kind == "dr" else (
                    "privileged-16" if graph == "privileged" else
                    "shuffle-16" if graph == "shuffle" else f"logger-{k}"
                )
            ]
            print(f"[seed {seed}] {name} train {kind} k={k} {graph}", flush=True)
            model, seconds = _train(dataset, train, q_cf, "clpi" if kind == "clpi" else "pc",
                                    index, mu_bar, device, seed)
            greedy, softmax = _values(dataset, model)
            ope_dr, ope_pc, ess_dr, ess_pc = _ope(
                model, ope, q_full, mu_ope, graphs["logger-16"], device
            )
            rows.append(_row(name, seed, kind, k, graph, greedy, softmax,
                             ope_dr, ope_pc, ess_dr, ess_pc, seconds))
            print(f"[seed {seed}] {name} {kind} k={k} {graph} greedy={greedy:.4f} "
                  f"softmax={softmax:.4f} {seconds:.1f}s", flush=True)
            del model
            torch.cuda.empty_cache()
        del q_cf, q_full
        torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"seed_{seed}.csv"
    frame.to_csv(path, index=False)
    print(f"[seed {seed}] wrote {path}", flush=True)
    return frame


def _row(dataset, seed, arm, k, graph, greedy, softmax, ope_dr, ope_pc, ess_dr, ess_pc, seconds):
    return {
        "dataset": dataset,
        "seed": int(seed),
        "arm": arm,
        "k": int(k),
        "graph": graph,
        "greedy": greedy,
        "softmax": softmax,
        "ope_dr": ope_dr,
        "ope_pc": ope_pc,
        "ess_dr": ess_dr,
        "ess_pc": ess_pc,
        "seconds": seconds,
        "train_n": TRAIN_N,
        "ope_n": OPE_N,
        "lr": LR,
        "epochs": EPOCHS,
        "harmonic_lambda": HARMONIC,
        "ctr": CTR,
        "bias": "none",
        "logger_greedy_share": "off",
    }


def _merge() -> None:
    frames = [pd.read_csv(OUT_DIR / f"seed_{seed}.csv") for seed in SEEDS]
    all_rows = pd.concat(frames, ignore_index=True)
    all_rows.to_csv(OUT_DIR / "results.csv", index=False)
    lines = ["# Policy convolution trial", "",
             "Oracle greedy value is the mean over seeds 0, 1, 2. "
             "Delta is that mean minus the DR arm on the same dataset. "
             "OPE MSE is the mean squared error of the held-out estimate against "
             "the oracle softmax value of the same policy.", ""]
    for dataset, block in all_rows.groupby("dataset"):
        lines.append(f"## {dataset}")
        lines.append("")
        lines.append("| arm | k | graph | greedy | delta vs DR | softmax | OPE-DR MSE | OPE-PC MSE |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
        dr = block[block["arm"] == "dr"]
        dr_greedy = float(dr["greedy"].mean())
        for (arm, k, graph), sub in block.groupby(["arm", "k", "graph"], sort=False):
            greedy = float(sub["greedy"].mean())
            delta = greedy - dr_greedy
            softmax = float(sub["softmax"].mean())
            learned = sub[np.isfinite(sub["softmax"]) & np.isfinite(sub["ope_dr"])]
            if len(learned):
                mse_dr = float(np.mean((learned["ope_dr"] - learned["softmax"]) ** 2))
                mse_pc = float(np.mean((learned["ope_pc"] - learned["softmax"]) ** 2))
                mse_dr_s, mse_pc_s = f"{mse_dr:.3e}", f"{mse_pc:.3e}"
                softmax_s = f"{softmax:.4f}"
            else:
                mse_dr_s = mse_pc_s = softmax_s = ""
            lines.append(
                f"| {arm} | {int(k)} | {graph} | {greedy:.4f} | {delta:+.4f} | "
                f"{softmax_s} | {mse_dr_s} | {mse_pc_s} |"
            )
        lines.append("")
    text = "\n".join(lines)
    (OUT_DIR / "RESULTS.md").write_text(text)
    print(text, flush=True)


def _launch() -> None:
    procs = []
    for seed, gpu in zip(SEEDS, GPUS):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env.setdefault("OMP_NUM_THREADS", "8")
        env.setdefault("MKL_NUM_THREADS", "8")
        env.setdefault("OPENBLAS_NUM_THREADS", "8")
        log = OUT_DIR / f"seed_{seed}.log"
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        handle = open(log, "w")
        procs.append((
            seed,
            subprocess.Popen(
                [sys.executable, "-m", "training.run_policy_convolution", "--seed", str(seed)],
                cwd=str(ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT,
            ),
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
    _merge()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if args.seed is None:
        _launch()
    else:
        run_seed(int(args.seed))


if __name__ == "__main__":
    main()
