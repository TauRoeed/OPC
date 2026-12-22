"""Score several NLL policies by a cross-validated doubly robust clip.

The policy is an MLP correction that starts at the embedding policy. One
candidate is left there. The others train by logged likelihood at a few
learning rates and epoch budgets. On the holdout, each finished policy is
scored at clips 1, 10, 100, and unclipped. The clip with the smallest bias
bound squared plus variance is that policy's score. Model selection keeps the
policy with the highest chosen score.

    python -m training.run_nll_select --seeds 100 101 102 --gammas 0 100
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
from training.run_clip_mse import EVAL_CAPS, _build, _interval, _fmt
from training.run_ocv_clip import _crossfit_q, _dr_parts, _learn_tensors, _split_logged
from training.run_ocv_learning import BATCH, GPUS, _device, _log, _values, _world
from utils.seeding import derive_seed

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "ocv_nll_select"
TRIALS = tuple(range(100, 110))
GAMMAS = (0.0, 100.0)
TRANSFORM = "linear+mlp"
# Shared trajectory: lr 1e-3 is scored after 1 epoch and after 10.
SPECS = (
    ("init", None, 0),
    ("nll_lr1e-4_e10", 1e-4, 10),
    ("nll_lr1e-3_e1", 1e-3, 1),
    ("nll_lr1e-3_e10", 1e-3, 10),
    ("nll_lr1e-2_e10", 1e-2, 10),
)
CAP_NAMES = ("m1", "m10", "m100", "raw")


def _cap_name(cap) -> str:
    return "raw" if cap is None else f"m{cap:g}"


def _all_caps(direct, weights, residual) -> dict[str, dict[str, float]]:
    """Value and bias-bound squared plus variance for every scoring clip."""
    n = int(direct.shape[0])
    out = {}
    for cap in EVAL_CAPS:
        if cap is None:
            terms = direct + weights * residual
            bias_ub = 0.0
        else:
            clipped = np.minimum(weights, float(cap))
            terms = direct + clipped * residual
            gap = (clipped - weights) * residual
            center = float(gap.mean())
            se = float(gap.std(ddof=1) / np.sqrt(n))
            bias_ub = abs(center) + 2.0 * se
        var = float(terms.var(ddof=1) / n)
        out[_cap_name(cap)] = {
            "value": float(terms.mean()),
            "mse": float(bias_ub * bias_ub + var),
        }
    return out


def _nll_state(model, learn, device, lr):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=float(lr))
    return opt, _learn_tensors(learn, device), LoggedNLLPolicyLoss(use_log_trick=False)


def _train_nll(model, opt, tensors, loss_fn, seed, gamma, lr, start, stop) -> None:
    users, actions, rewards, pscore = tensors
    n = int(users.shape[0])
    generator = torch.Generator()
    for epoch in range(int(start), int(stop)):
        generator.manual_seed(derive_seed(int(seed), "nll-select", f"g{gamma:g}", f"lr{lr:g}", epoch))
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


def _ess(weights) -> float:
    w = np.asarray(weights, dtype=np.float64)
    return float((w.sum() ** 2) / (w.size * max(float(w.dot(w)), 1e-30)))


def _score_policy(dataset, model, hold, q, device) -> dict:
    direct, weights, residual = _dr_parts(model, hold, q, device)
    caps = _all_caps(direct, weights, residual)
    chosen = min(CAP_NAMES, key=lambda name: (caps[name]["mse"], -caps[name]["value"]))
    greedy, softmax = _values(dataset, model)
    row = {
        "greedy": float(greedy),
        "softmax": float(softmax),
        "eval_clip": chosen,
        "score": float(caps[chosen]["value"]),
        "mse": float(caps[chosen]["mse"]),
        "ess": _ess(weights),
        "w_max": float(np.max(weights)),
    }
    for name in CAP_NAMES:
        row[f"score_{name}"] = float(caps[name]["value"])
        row[f"mse_{name}"] = float(caps[name]["mse"])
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
        # lr -> (model, opt, tensors, loss, epochs already run). Later checkpoints
        # of the same learning rate continue that trajectory.
        trained = {}
        for name, lr, epochs in SPECS:
            if lr is None:
                model = _build(dataset, device, TRANSFORM, click_bias=True)
            else:
                have = trained.get(float(lr))
                if have is None:
                    model = _build(dataset, device, TRANSFORM, click_bias=True)
                    opt, tensors, loss_fn = _nll_state(model, learn, device, lr)
                    done = 0
                else:
                    model, opt, tensors, loss_fn, done = have
                    if epochs < done:
                        raise RuntimeError(f"{name} asks for epoch {epochs} after {done}")
                if epochs > done:
                    _train_nll(model, opt, tensors, loss_fn, seed, gamma, lr, done, epochs)
                trained[float(lr)] = (model, opt, tensors, loss_fn, epochs)
            scored = _score_policy(dataset, model, hold, q, device)
            scored.update({
                "seed": int(seed), "gamma": float(gamma), "model": name,
                "lr": float("nan") if lr is None else float(lr), "epochs": int(epochs),
            })
            rows.append(scored)
            print(
                f"[seed {seed}] g={gamma:g} {name} greedy={100 * scored['greedy']:.2f} "
                f"score={scored['score']:.3f} via {scored['eval_clip']} ess={scored['ess']:.3f}",
                flush=True,
            )
        del trained
        del q
        torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT_DIR / f"seed_{seed}.csv", index=False)
    print(f"[seed {seed}] wrote {OUT_DIR / f'seed_{seed}.csv'}", flush=True)


def _pick(block: pd.DataFrame, column: str) -> str:
    return str(block.loc[block[column].idxmax(), "model"])


def _merge(seeds) -> None:
    frame = pd.concat([pd.read_csv(OUT_DIR / f"seed_{s}.csv") for s in seeds], ignore_index=True)
    frame.to_csv(OUT_DIR / "results.csv", index=False)
    lines = [
        "# NLL policies scored by a bias-bound clip",
        "",
        "Policy class: linear+mlp. It starts at the embedding policy, so init is that policy with no step taken.",
        "The other rows train by logged likelihood. Each policy is scored on the holdout by the clip",
        "whose bias bound squared plus variance is smallest. The unclipped score has bias bound 0.",
        "Selection keeps the policy with the highest chosen score.",
        "Oracle numbers are greedy CTR, percentage points. Score is the chosen doubly robust average.",
        "",
    ]
    for gamma, block in frame.groupby("gamma"):
        lines.append(f"## gamma = {gamma:g}")
        lines.append("")
        lines.append("| model | greedy | chosen score | error | usual clip | ess |")
        lines.append("|---|---:|---:|---:|---|---:|")
        for name, _lr, _epochs in SPECS:
            sub = block[block["model"] == name]
            greedy = _interval(sub["greedy"].to_numpy())
            score = _interval(sub["score"].to_numpy())
            err = _interval((sub["score"] - sub["greedy"]).to_numpy())
            clips = sub["eval_clip"].value_counts()
            clip_txt = ", ".join(f"{clip} {int(count)}" for clip, count in clips.items())
            ess = float(sub["ess"].mean())
            lines.append(
                f"| {name} | {_fmt(greedy)} | {_fmt(score)} | {_fmt(err)} | {clip_txt} | {ess:.3f} |"
            )
        lines.append("")
        hits = {cap: 0 for cap in ("rule",) + CAP_NAMES}
        regrets = {cap: [] for cap in ("rule",) + CAP_NAMES}
        for _seed, one in block.groupby("seed"):
            truth = _pick(one, "greedy")
            true_value = float(one.loc[one["model"] == truth, "greedy"].iloc[0])
            choices = {"rule": _pick(one, "score")}
            choices.update({cap: _pick(one, f"score_{cap}") for cap in CAP_NAMES})
            for key, choice in choices.items():
                hits[key] += int(choice == truth)
                got = float(one.loc[one["model"] == choice, "greedy"].iloc[0])
                regrets[key].append(100.0 * (true_value - got))
        n = int(block["seed"].nunique())
        lines.append(f"True-best model picked, out of {n} seeds, and mean regret in CTR points:")
        lines.append("")
        lines.append("| scorer | hits | regret |")
        lines.append("|---|---:|---:|")
        for key in ("rule",) + CAP_NAMES:
            regret = float(np.mean(regrets[key]))
            lines.append(f"| {key} | {hits[key]} | {regret:.2f} |")
        lines.append("")
        lines.append("Mean absolute error of each fixed clip against the true greedy value, percentage points:")
        lines.append("")
        lines.append("| clip | init | trained |")
        lines.append("|---|---:|---:|")
        init = block[block["model"] == "init"]
        trained = block[block["model"] != "init"]
        for cap in CAP_NAMES:
            init_err = 100.0 * float((init[f"score_{cap}"] - init["greedy"]).abs().mean())
            trained_err = 100.0 * float((trained[f"score_{cap}"] - trained["greedy"]).abs().mean())
            lines.append(f"| {cap} | {init_err:.2f} | {trained_err:.2f} |")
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
                sys.executable, "-m", "training.run_nll_select", "--seed", str(seed),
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
