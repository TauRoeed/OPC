#!/usr/bin/env python3
"""W0 train-size ladder: n in {12500,25000,50000} × seeds 320–329 (transfer HPO).

Reports keep-DM / OPC / nll_mlp true CTR and ABSTAIN branch under LOCK doctrine.
Uses nested split cache sizes [6250,12500,25000,50000,100000].
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
OUT = Path("artifacts/full_study/misspec_experiment")
SHARD_DIR = OUT / "logs" / "cookbook_w0_ladder_shards"
LONG_CSV = OUT / "cookbook_w0_ladder_long.csv"
SUMMARY_MD = OUT / "cookbook_w0_ladder_SUMMARY.md"
SIZES = (12500, 25000, 50000)
SEEDS = list(range(320, 330))

sys.path.insert(0, str(REPO))
harden = None
v1 = None


def _load():
    global harden, v1
    import importlib.util
    spec = importlib.util.spec_from_file_location("harden_w0", _HERE / "run_cookbook_v1_harden.py")
    harden = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(harden)
    v1 = harden._load_v1()
    harden.v1 = v1


def jobs():
    return [(n, s) for n in SIZES for s in SEEDS]


def one_job(n: int, seed: int, args) -> dict:
    # Reuse harden.one_job by monkeypatching cell n via a synthetic cell name path:
    # call internals with W0_midN params but train_size n.
    import torch
    from training.run_full_study import _crossfit_bundles
    from training.trainer_trials import (
        LOGGED_RUN_IDX, CrossFitScoresLookup, _policy_greedy_reward_from_embeddings,
        _scores_lookup_from_bundle, _simulate_from_embedding_policy, build_regression_split_cache,
        fit_shared_regression_bundle,
    )
    from utils.seeding import derive_seed
    from utils.simulation_utils import get_train_data

    t0 = time.perf_counter()
    ship = v1._load_ship_module()
    base = v1.CELL_BY_NAME["W0_midN"]
    cell = dict(base)
    cell["n"] = int(n)
    cell["cell"] = f"W0_n{n}"
    kind, spec = ship.SPECS[cell["family"]]
    params, transfer_from = harden.resolve_params_transfer(ship, cell, seed)
    dataset = ship.build_dataset(seed, kind, spec, cell["gamma"], bias=cell["bias"])
    cache = build_regression_split_cache(
        dataset, [6250, 12500, 25000, 50000, 100000],
        val_size=ship.VAL_SIZE, regression_size=ship.REG_SIZE,
        nested_train_prefixes=True, condition_seed=int(seed),
    )
    bundle = cache[(int(n), LOGGED_RUN_IDX)]
    train_data, select_data = bundle["train_data"], bundle["val_data"]
    sim = _simulate_from_embedding_policy(
        dataset, dataset["our_x"], dataset["our_a"], int(args.confirm_size),
        random_state=derive_seed(seed, "cookbook_w0_ladder_confirm", n),
    )
    confirm_data = get_train_data(int(dataset["n_actions"]), int(args.confirm_size), sim,
                                  np.arange(int(args.confirm_size)), dataset["our_x"])
    q_bundle = fit_shared_regression_bundle(dataset, train_data, reward_model="regression",
                                            reward_features="interaction")
    user_fold = np.random.default_rng(derive_seed(seed, "crossfit", "user_fold")).integers(
        0, 5, int(dataset["n_users"]))
    fold_bundles = _crossfit_bundles(dataset, train_data, user_fold, 5,
                                     reward_model="regression", reward_features="interaction")
    device = torch.device(args.device)
    scores_t = CrossFitScoresLookup([_scores_lookup_from_bundle(b, device) for b in fold_bundles],
                                    user_fold, _scores_lookup_from_bundle(q_bundle, device))
    true = {}
    for arm in ("dm", "opc", "nll_mlp64"):
        method = arm.split("_")[0]
        wide = arm.endswith("_mlp64")
        p, src = params[arm if arm in params else ("nll_mlp64" if "mlp" in arm else arm)]
        # params keys always include lin+wide
        p, src = params[arm]
        ux, ua, div, cb = harden.train_arm_ext(
            dataset, train_data, scores_t, p, seed, method, device, train_size=int(n),
            transform="linear+mlp" if wide else "linear", hidden=v1.MLP_HIDDEN,
        )
        true[arm] = float(_policy_greedy_reward_from_embeddings(dataset, ux, ua))
        if arm == "dm":
            ux_dm, ua_dm = ux, ua
        if arm == "opc":
            ux_opc, ua_opc = ux, ua
        if arm == "nll_mlp64":
            bce = harden.heldout_bce(ux, ua, cb, select_data)
    # Stage-1 duel needs OPE — call harden.one_job style lightly via sel scores
    sel = {}
    conf = {}
    for arm in ("dm", "opc", "nll", "nll_mlp64", "opc_mlp64", "dm_mlp64"):
        method = arm.split("_")[0]
        wide = "_mlp64" in arm
        p, src = params[arm]
        ux, ua, div, cb = harden.train_arm_ext(
            dataset, train_data, scores_t, p, seed, method, device, train_size=int(n),
            transform="linear+mlp" if wide else "linear", hidden=v1.MLP_HIDDEN,
        )
        sel[arm] = v1.arm_ope(ship, dataset, select_data, ux, ua, ship.CLIP_M)
        conf[arm] = v1.arm_ope(ship, dataset, confirm_data, ux, ua, ship.CLIP_M)
        true[arm] = float(_policy_greedy_reward_from_embeddings(dataset, ux, ua))

    sc = v1.Scorer(args.tau, 1e-6, "frac", args.z, args.boot_b)
    rng = np.random.default_rng(derive_seed(seed, "w0_ladder_boot", n))
    d1 = sc.duel(sel["dm"], sel["opc"], rng)
    s1_point = "dm" if d1["delta"] >= 0 else "opc"
    ab = bool(d1["abstain"])
    row = dict(
        cell=f"W0_n{n}", train_size=int(n), seed=int(seed),
        dm_true=true["dm"], opc_true=true["opc"], nll_mlp64_true=true["nll_mlp64"],
        s1_delta=d1["delta"], s1_se=d1["se"], s1_abstain=int(d1["abstain"]),
        s1_point_pick=s1_point, ab_flag=int(ab),
        gap_opc_minus_dm_pp=100.0 * (true["opc"] - true["dm"]),
        gap_nll_minus_dm_pp=100.0 * (true["nll_mlp64"] - true["dm"]),
        t_total_s=round(time.perf_counter() - t0, 3),
        param_transfer_from="" if transfer_from is None else int(transfer_from),
    )
    return row


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run", "summarize"):
        sp = sub.add_parser(name)
        if name == "run":
            sp.add_argument("--shard", type=int, default=0)
            sp.add_argument("--num-shards", type=int, default=1)
            sp.add_argument("--device", default="cuda")
            sp.add_argument("--confirm-size", type=int, default=20000)
            sp.add_argument("--tau", type=float, default=0.02)
            sp.add_argument("--z", type=float, default=1.0)
            sp.add_argument("--boot-b", type=int, default=200)
            sp.add_argument("--shard-dir", default=str(SHARD_DIR))
    args = p.parse_args()
    _load()
    os.chdir(REPO)
    if args.cmd == "plan":
        print(f"jobs={len(jobs())} sizes={SIZES} seeds={SEEDS[0]}..{SEEDS[-1]}")
        return
    if args.cmd == "summarize":
        rows = []
        for pth in sorted(SHARD_DIR.glob("shard_*.jsonl")):
            for line in pth.open():
                rows.append(json.loads(line))
        if not rows:
            raise SystemExit("no rows")
        keys = sorted({k for r in rows for k in r})
        with LONG_CSV.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        lines = ["# W0 size ladder", "", "| n | seeds | mean OPC−DM pp | mean NLL−DM pp | ABSTAIN rate |",
                 "|---:|---:|---:|---:|---:|"]
        import pandas as pd
        df = pd.DataFrame(rows)
        for n, g in df.groupby("train_size"):
            lines.append(
                f"| {n} | {len(g)} | {g['gap_opc_minus_dm_pp'].mean():+.3f} | "
                f"{g['gap_nll_minus_dm_pp'].mean():+.3f} | {g['ab_flag'].mean():.2f} |"
            )
        SUMMARY_MD.write_text("\n".join(lines) + "\n")
        print(SUMMARY_MD.read_text())
        return
    # run
    shard_dir = Path(args.shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    out = shard_dir / f"shard_{args.shard}.jsonl"
    done = set()
    if out.exists():
        for line in out.open():
            r = json.loads(line)
            done.add((int(r["train_size"]), int(r["seed"])))
    mine = [j for i, j in enumerate(jobs()) if i % args.num_shards == args.shard and j not in done]
    print(f"shard {args.shard}: {len(mine)} jobs", flush=True)
    with out.open("a") as f:
        for n, seed in mine:
            row = one_job(n, seed, args)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"OK n={n} seed={seed} OPC-DM={row['gap_opc_minus_dm_pp']:+.2f} "
                  f"ab={row['ab_flag']} t={row['t_total_s']}", flush=True)


if __name__ == "__main__":
    main()
