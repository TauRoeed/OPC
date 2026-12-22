"""Same selectors with vector noise on and warp and group off.

Bias is none/none/high: one Gaussian offset per user and per item, at the
high level. The grid, the greedy score, and the rules are unchanged.

    python -m training.run_nll_vector --seeds 100 101 102 --gammas 0 1 10 100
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

from training.run_full_study import build_condition_world
from training.run_nll_grid import GAMMAS, SPECS, TRIALS, _nll_state, _train_nll
from training.run_nll_ranker import _choose_ranker, _greedy_rows, _residual, _sn, _take
from training.run_nll_standard import _holdout_nll, _scores
from training.run_clip_mse import _build
from training.run_ocv_clip import _crossfit_q, _split_logged
from training.run_ocv_learning import BATCH, CTR, EMB_DIR, GPUS, _device, _log
from training.run_ocv_learning import _values
from utils.residual_env import format_residual_spec
from utils.seeding import derive_seed, seed_everything

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "ocv_nll_vector"
BIAS = "none/none/high"
RANKERS = (("m1", 1.0), ("m10", 10.0), ("m100", 100.0), ("raw", None))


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
        "ml", EMB_DIR, BIAS, CTR, world_seed, world_options=opts,
    )
    return dataset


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
        reward, residual = _residual(hold, q, device)
        n = int(reward.shape[0])
        half = np.random.default_rng(derive_seed(int(seed), "nll-ranker", f"g{gamma:g}", "half"))
        perm = half.permutation(n)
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
            nll = _holdout_nll(model, hold, device)
            scored = _scores(direct, weights, residual, reward, nll)
            policies.append({
                "name": name, "direct": direct, "weights": weights,
                "greedy": float(greedy), "softmax": float(softmax), "nll": nll, **scored,
            })
            print(
                f"[seed {seed}] g={gamma:g} {name} greedy={100 * greedy:.2f}",
                flush=True,
            )
        del trained, q
        choice, choice_residual, choice_reward = _take(policies, residual, reward, perm[:cut])
        ranker = _choose_ranker(
            choice, choice_residual, choice_reward,
            np.random.default_rng(derive_seed(int(seed), "nll-ranker", f"g{gamma:g}", "splits")),
        )
        caps = {name: cap for name, cap in RANKERS}
        eval_idx = perm[cut:]
        print(f"[seed {seed}] g={gamma:g} ranker={ranker}", flush=True)
        for policy in policies:
            row = {
                "seed": int(seed), "gamma": float(gamma), "model": policy["name"],
                "greedy": policy["greedy"], "softmax": policy["softmax"], "ranker": ranker,
            }
            for key in ("nll", "dm", "ips", "snips", "dr", "sndr", "ips_lo", "dr_lo"):
                row[key] = policy[key]
            row["ours"] = _sn(policy["direct"], policy["weights"], residual, eval_idx, caps[ranker])
            rows.append(row)
        del policies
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
        "# Vector noise, high, warp and group off",
        "",
        "True greedy click rate of the policy each rule keeps. Percentage points.",
        "",
        "| γ | best | ours | likelihood | DM | IPS | SNIPS | DR | SNDR | IPS lower | DR lower |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rules = (
        ("ours", False), ("nll", True), ("dm", False), ("ips", False), ("snips", False),
        ("dr", False), ("sndr", False), ("ips_lo", False), ("dr_lo", False),
    )
    for gamma, block in frame.groupby("gamma"):
        best = float(np.mean([100.0 * float(one["greedy"].max()) for _seed, one in block.groupby("seed")]))
        cells = " | ".join(f"{_picked(block, column, low):.1f}" for column, low in rules)
        counts = block.drop_duplicates("seed")["ranker"].value_counts()
        picked = ", ".join(f"{name} {int(count)}" for name, count in counts.items())
        lines.append(f"| {gamma:g} | {best:.1f} | {cells} |")
        lines.append(f"")
        lines.append(f"γ = {gamma:g} ranker: {picked}.")
        lines.append("")
    # The blank lines inside the table break markdown. Build the table first.
    text_lines = lines[:6]
    notes = []
    body = []
    for gamma, block in frame.groupby("gamma"):
        best = float(np.mean([100.0 * float(one["greedy"].max()) for _seed, one in block.groupby("seed")]))
        cells = " | ".join(f"{_picked(block, column, low):.1f}" for column, low in rules)
        body.append(f"| {gamma:g} | {best:.1f} | {cells} |")
        counts = block.drop_duplicates("seed")["ranker"].value_counts()
        picked = ", ".join(f"{name} {int(count)}" for name, count in counts.items())
        notes.append(f"γ = {gamma:g} ranker: {picked}.")
    text = "\n".join(text_lines + body + ["", *notes, ""])
    (OUT_DIR / "RESULTS.md").write_text(text)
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
                sys.executable, "-m", "training.run_nll_vector", "--seed", str(seed),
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
