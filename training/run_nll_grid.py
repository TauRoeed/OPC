"""Harder selection check for likelihood policies.

Gammas 0, 1, 10, and 100. Candidates are the untouched embedding policy, a
linear likelihood policy, and MLP likelihood policies at two learning rates,
two epoch budgets, and two weight decays. Each policy is scored twice. The plain score averages the doubly robust rows.
The self-normalized score divides the weighted correction by the sum of the
weights in use. Its clip is chosen by variance-proportional partitions: the
candidate slice is scored with that clip, the complement with inverse
propensity, and the loss is the squared gap. The clip with the smallest
one-standard-error upper bound is kept. A fresh check chooses the clip on
one half and scores it on the other.

    python -m training.run_nll_grid --seeds 100 101 102 --gammas 0 1 10 100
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
from training.run_clip_mse import _build
from training.run_nll_select import CAP_NAMES, _all_caps, _ess
from training.ocv_learning import _slice_sizes
from training.run_ocv_clip import _crossfit_q, _dr_parts, _learn_tensors, _split_logged
from training.run_ocv_learning import BATCH, GPUS, _device, _log, _values, _world
from utils.seeding import derive_seed

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "ocv_nll_grid_ocv"
K_OCV = 100
TRIALS = tuple(range(100, 110))
GAMMAS = (0.0, 1.0, 10.0, 100.0)
# name, transform, lr, epochs, weight decay. Epochs increase within a trajectory.
SPECS = (
    ("init", "linear+mlp", None, 0, 0.0),
    ("linear_e10", "linear", 1e-3, 10, 0.0),
    ("mlp_e1", "linear+mlp", 1e-3, 1, 0.0),
    ("mlp_e3", "linear+mlp", 1e-3, 3, 0.0),
    ("mlp_e10", "linear+mlp", 1e-3, 10, 0.0),
    ("mlp_wd_e10", "linear+mlp", 1e-3, 10, 1e-3),
    ("mlp_wd_strong_e10", "linear+mlp", 1e-3, 10, 1e-2),
    ("mlp_hi_e1", "linear+mlp", 1e-2, 1, 0.0),
    ("mlp_hi_e10", "linear+mlp", 1e-2, 10, 0.0),
    ("mlp_hi_wd_e10", "linear+mlp", 1e-2, 10, 1e-3),
)


def _nll_state(model, learn, device, lr, wd):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=float(lr), weight_decay=float(wd))
    return opt, _learn_tensors(learn, device), LoggedNLLPolicyLoss(use_log_trick=False)


def _train_nll(model, opt, tensors, loss_fn, seed, gamma, lr, wd, start, stop) -> None:
    users, actions, rewards, pscore = tensors
    n = int(users.shape[0])
    generator = torch.Generator()
    for epoch in range(int(start), int(stop)):
        generator.manual_seed(
            derive_seed(int(seed), "nll-grid", f"g{gamma:g}", f"lr{lr:g}", f"wd{wd:g}", epoch)
        )
        model.train()
        order = torch.randperm(n, generator=generator)
        for start_row in range(0, n, BATCH):
            take = order[start_row : start_row + BATCH]
            clicks = model.click_logits(users[take])
            loss = loss_fn(
                pscore[take], clicks, clicks, rewards[take], actions[take], click_logits=clicks,
            )
            got = int(take.shape[0])
            if got != BATCH:
                loss = loss * (got / float(BATCH))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()


def _choose(direct, weights, residual) -> tuple[str, dict]:
    caps = _all_caps(direct, weights, residual)
    name = min(CAP_NAMES, key=lambda item: (caps[item]["mse"], -caps[item]["value"]))
    return name, caps


def _sn_phi(direct, used, residual) -> tuple[float, float, np.ndarray]:
    """Self-normalized value, its variance, and the row influence.

    value = mean(direct) + sum(used × residual) / sum(used).
    """
    direct = np.asarray(direct, dtype=np.float64)
    used = np.asarray(used, dtype=np.float64)
    residual = np.asarray(residual, dtype=np.float64)
    n = int(direct.shape[0])
    mean_u = float(used.mean())
    if not np.isfinite(mean_u) or mean_u <= 1e-30:
        mean_u = 1e-30
    ratio = float((used * residual).mean() / mean_u)
    phi = (direct - float(direct.mean())) + (used * residual - ratio * used) / mean_u
    var = float(phi.var(ddof=1) / n)
    return float(direct.mean() + ratio), var, phi


def _sn_caps(direct, weights, residual) -> dict[str, dict[str, float]]:
    """Bias-bound rule for the self-normalized score. Unclipped bias bound is zero."""
    weights = np.asarray(weights, dtype=np.float64)
    fitted = {}
    for cap in (1.0, 10.0, 100.0, None):
        used = weights if cap is None else np.minimum(weights, float(cap))
        value, var, phi = _sn_phi(direct, used, residual)
        fitted[_cap_name_of(cap)] = {"value": value, "var": var, "phi": phi}
    raw = fitted["raw"]["phi"]
    n = int(raw.shape[0])
    out = {}
    for name, item in fitted.items():
        if name == "raw":
            bias_ub = 0.0
        else:
            gap = item["phi"] - raw
            se = float(gap.std(ddof=1) / np.sqrt(n))
            bias_ub = abs(item["value"] - fitted["raw"]["value"]) + 2.0 * se
        out[name] = {
            "value": item["value"],
            "mse": float(bias_ub * bias_ub + item["var"]),
        }
    return out


def _cap_name_of(cap) -> str:
    return "raw" if cap is None else f"m{cap:g}"


def _used_weight(weights, name: str) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    if name == "raw":
        return weights
    cap = float(name[1:])
    return np.minimum(weights, cap)


def _choose_sn(direct, weights, residual) -> tuple[str, dict]:
    caps = _sn_caps(direct, weights, residual)
    name = min(CAP_NAMES, key=lambda item: (caps[item]["mse"], -caps[item]["value"]))
    return name, caps


def _sn_on(direct, used, residual, idx) -> float:
    u = np.asarray(used, dtype=np.float64)[idx]
    denom = float(u.sum())
    if not np.isfinite(denom) or denom <= 1e-30:
        denom = 1e-30
    correction = float(np.dot(u, np.asarray(residual, dtype=np.float64)[idx]) / denom)
    return float(np.asarray(direct, dtype=np.float64)[idx].mean() + correction)


def _ocv_choose(direct, weights, residual, reward, rng) -> tuple[str, int]:
    """Pick a self-normalized clip by the one-SE upper bound of the split loss.

    A tie keeps the tighter clip. The returned count is the candidate slice of
    the winner, from ``n * sigma_candidate / (sigma_candidate + sigma_validator)``.
    """
    direct = np.asarray(direct, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    residual = np.asarray(residual, dtype=np.float64)
    ips = weights * np.asarray(reward, dtype=np.float64)
    n = int(ips.shape[0])
    perms = [rng.permutation(n) for _ in range(K_OCV)]
    fitted = {}
    for cap in (1.0, 10.0, 100.0, None):
        used = weights if cap is None else np.minimum(weights, float(cap))
        mean_u = float(used.mean())
        if not np.isfinite(mean_u) or mean_u <= 1e-30:
            mean_u = 1e-30
        n_cand, _n_val = _slice_sizes(direct + used * residual / mean_u, ips)
        losses = np.empty(K_OCV, dtype=np.float64)
        for i, perm in enumerate(perms):
            gap = _sn_on(direct, used, residual, perm[:n_cand]) - float(ips[perm[n_cand:]].mean())
            losses[i] = gap * gap
        se = float(losses.std(ddof=1) / np.sqrt(K_OCV))
        fitted[_cap_name_of(cap)] = (float(losses.mean() + se), n_cand)
    name = min(CAP_NAMES, key=lambda item: (fitted[item][0], CAP_NAMES.index(item)))
    return name, int(fitted[name][1])


def _score_policy(dataset, model, hold, q, device, seed, gamma) -> dict:
    direct, weights, residual = _dr_parts(model, hold, q, device)
    chosen, caps = _choose(direct, weights, residual)
    sn_chosen, sn_caps = _choose_sn(direct, weights, residual)
    n = int(direct.shape[0])
    rng = np.random.default_rng(derive_seed(int(seed), "nll-grid", f"g{gamma:g}", "split"))
    perm = rng.permutation(n)
    cut = n // 2
    left = slice(None, cut)
    right = slice(cut, None)
    pick, _caps_a = _choose(direct[perm[left]], weights[perm[left]], residual[perm[left]])
    _name_b, caps_b = _choose(direct[perm[right]], weights[perm[right]], residual[perm[right]])
    sn_pick, _sn_a = _choose_sn(direct[perm[left]], weights[perm[left]], residual[perm[left]])
    _sn_b, sn_b = _choose_sn(direct[perm[right]], weights[perm[right]], residual[perm[right]])
    reward = np.asarray(hold["r"], dtype=np.float64)
    if reward.shape[0] != weights.shape[0]:
        raise RuntimeError(f"holdout reward length {reward.shape[0]} != {weights.shape[0]}")
    ocv_rng = np.random.default_rng(derive_seed(int(seed), "nll-grid", f"g{gamma:g}", "ocv"))
    ocv_clip, ocv_cand = _ocv_choose(direct, weights, residual, reward, ocv_rng)
    fresh_rng = np.random.default_rng(derive_seed(int(seed), "nll-grid", f"g{gamma:g}", "ocv-half"))
    ocv_split_clip, _ocv_half = _ocv_choose(
        direct[perm[left]], weights[perm[left]], residual[perm[left]], reward[perm[left]], fresh_rng,
    )
    full_idx = np.arange(n)
    greedy, softmax = _values(dataset, model)
    row = {
        "greedy": float(greedy),
        "softmax": float(softmax),
        "eval_clip": chosen,
        "score": float(caps[chosen]["value"]),
        "split_clip": pick,
        "split_score": float(caps_b[pick]["value"]),
        "sn_clip": sn_chosen,
        "sn_score": float(sn_caps[sn_chosen]["value"]),
        "sn_split_clip": sn_pick,
        "sn_split": float(sn_b[sn_pick]["value"]),
        "ocv_clip": ocv_clip,
        "ocv_score": _sn_on(direct, _used_weight(weights, ocv_clip), residual, full_idx),
        "ocv_frac": float(ocv_cand) / float(n),
        "ocv_split_clip": ocv_split_clip,
        "ocv_split": _sn_on(direct, _used_weight(weights, ocv_split_clip), residual, perm[right]),
        "ess": _ess(weights),
        "w_max": float(np.max(weights)),
    }
    for name in CAP_NAMES:
        row[f"score_{name}"] = float(caps[name]["value"])
        row[f"sn_{name}"] = float(sn_caps[name]["value"])
    return row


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
            scored = _score_policy(dataset, model, hold, q, device, seed, gamma)
            scored.update({
                "seed": int(seed), "gamma": float(gamma), "model": name,
                "transform": transform, "epochs": int(epochs),
                "lr": float("nan") if lr is None else float(lr), "wd": float(wd),
            })
            rows.append(scored)
            print(
                f"[seed {seed}] g={gamma:g} {name} greedy={100 * scored['greedy']:.2f} "
                f"soft={100 * scored['softmax']:.2f} ocv={scored['ocv_score']:.3f} "
                f"via {scored['ocv_clip']} slice={scored['ocv_frac']:.2f}",
                flush=True,
            )
        del trained, q
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(OUT_DIR / f"seed_{seed}.csv", index=False)
    print(f"[seed {seed}] wrote {OUT_DIR / f'seed_{seed}.csv'}", flush=True)


def _pick(block: pd.DataFrame, column: str) -> str:
    return str(block.loc[block[column].idxmax(), "model"])


def _hits(block: pd.DataFrame, truth_col: str, score_col: str) -> tuple[int, float]:
    hits = 0
    regrets = []
    for _seed, one in block.groupby("seed"):
        truth = _pick(one, truth_col)
        choice = _pick(one, score_col)
        hits += int(choice == truth)
        true_value = float(one.loc[one["model"] == truth, truth_col].iloc[0])
        got = float(one.loc[one["model"] == choice, truth_col].iloc[0])
        regrets.append(100.0 * (true_value - got))
    return hits, float(np.mean(regrets))


def _mean_gap(block: pd.DataFrame, column: str) -> float:
    gaps = []
    for _seed, one in block.groupby("seed"):
        ordered = np.sort(one[column].to_numpy())
        gaps.append(100.0 * float(ordered[-1] - ordered[-2]))
    return float(np.mean(gaps))


def _merge(seeds) -> None:
    frame = pd.concat([pd.read_csv(OUT_DIR / f"seed_{s}.csv") for s in seeds], ignore_index=True)
    frame.to_csv(OUT_DIR / "results.csv", index=False)
    names = [spec[0] for spec in SPECS]
    lines = [
        "# Likelihood grid, clip chosen by variance-proportional partitions",
        "",
        "init is the embedding policy with no step. linear is a linear correction.",
        "mlp is the linear correction plus an MLP. hi is learning rate 0.01, otherwise 0.001.",
        "wd is weight decay 0.001, wd_strong is 0.01. e is the epoch.",
        "greedy and softmax are true click rates.",
        "sn is the self-normalized score whose clip was chosen by the bias bound.",
        "ocv chooses that clip by 100 variance-proportional partitions against inverse propensity.",
        "The loss on a split is the squared gap, and the bound is its mean plus its standard error.",
        "A tie keeps the tighter clip. fresh chooses the clip on one half and scores the other half.",
        "Figures are means over seeds, in percentage points.",
        "",
    ]
    scorers = (
        ("ocv, full holdout", "ocv_score"),
        ("ocv, fresh half", "ocv_split"),
        ("sn bias bound", "sn_score"),
        ("sn, always unclipped", "sn_raw"),
        ("sn, always clip 100", "sn_m100"),
        ("sn, always clip 10", "sn_m10"),
        ("sn, always clip 1", "sn_m1"),
    )
    for gamma, block in frame.groupby("gamma"):
        lines.append(f"## gamma = {gamma:g}")
        lines.append("")
        lines.append("| model | greedy | softmax | ocv | ocv fresh | ocv clip | slice |")
        lines.append("|---|---:|---:|---:|---:|---|---:|")
        for name in names:
            sub = block[block["model"] == name]
            clips = sub["ocv_clip"].value_counts()
            clip_txt = ", ".join(f"{clip} {int(count)}" for clip, count in clips.items())
            lines.append(
                f"| {name} | {100 * sub['greedy'].mean():.1f} | {100 * sub['softmax'].mean():.1f} | "
                f"{100 * sub['ocv_score'].mean():.1f} | {100 * sub['ocv_split'].mean():.1f} | "
                f"{clip_txt} | {100 * sub['ocv_frac'].mean():.0f}% |"
            )
        lines.append("")
        n = int(block["seed"].nunique())
        lines.append(
            f"Best minus second best, mean over seeds: greedy {_mean_gap(block, 'greedy'):.1f}, "
            f"softmax {_mean_gap(block, 'softmax'):.1f}."
        )
        lines.append("")
        lines.append(f"| scorer | greedy hits / {n} | greedy regret | softmax hits / {n} | softmax regret |")
        lines.append("|---|---:|---:|---:|---:|")
        for label, column in scorers:
            g_hits, g_regret = _hits(block, "greedy", column)
            s_hits, s_regret = _hits(block, "softmax", column)
            lines.append(f"| {label} | {g_hits} | {g_regret:.1f} | {s_hits} | {s_regret:.1f} |")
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
                sys.executable, "-m", "training.run_nll_grid", "--seed", str(seed),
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
