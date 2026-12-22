#!/usr/bin/env python3
"""Cookbook LOCK transfer eval on kuairand@mlsize (2 cells × 10 seeds).

Requires HPO tags from ``run_cookbook_kuairand_lock.sh``:
  cookbook_kuairand_g0_none_{lin,mlp64}
  cookbook_kuairand_softand_g2_high_{lin,mlp64}

Same LOCK doctrine as harden schema≥2: Stage-1 {DM,OPC}; CAPACITY⇒nll_mlp;
ABSTAIN⇒well-spec keep DM else BCE < 0.95·H(p).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
OUT = Path("artifacts/full_study/misspec_experiment")
SHARD_DIR = OUT / "logs" / "cookbook_kuairand_eval_shards"
LONG_CSV = OUT / "cookbook_kuairand_eval_long.csv"
SUMMARY_MD = OUT / "cookbook_kuairand_eval_SUMMARY.md"
EMB = Path("BPR/embeddings_mlsize")
DATASET = "kuairand"
SCHEMA = 1
BCE_MULT = 0.95
MLP_HIDDEN = 64

sys.path.insert(0, str(REPO))

# Reuse harden helpers after chdir
harden = None
v1 = None

SEEDS_F = list(range(320, 330))
SEEDS_N = list(range(300, 310))
ANIME_CELLS = [
    dict(cell="kuairand_W0", src="kuairand_g0_none", panel="F", family="none", gamma=0.0, n=100_000,
         bias="none", seeds=SEEDS_F, lin_tag="cookbook_kuairand_g0_none_lin",
         mlp_tags=("cookbook_kuairand_g0_none_mlp64",)),
    dict(cell="kuairand_SA_capflip", src="kuairand_softand_g2_high", panel="N", family="softand",
         gamma=2.0, n=100_000, bias="high", seeds=SEEDS_N,
         lin_tag="cookbook_kuairand_softand_g2_high_lin",
         mlp_tags=("cookbook_kuairand_softand_g2_high_mlp64",)),
]
CELL_BY_NAME = {c["cell"]: c for c in ANIME_CELLS}


def _load():
    global harden, v1
    import importlib.util
    for name, path in (
        ("harden", _HERE / "run_cookbook_v1_harden.py"),
        ("v1", _HERE / "run_offpolicy_cookbook_trial.py"),
    ):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        if name == "harden":
            harden = mod
        else:
            v1 = mod
    harden.v1 = v1


def build_anime_dataset(ship, seed: int, kind: str, spec: str, gamma: float, bias: str):
    from utils.representation_bias import WorldConfig, build_world
    X = np.load(EMB / f"{DATASET}_user_factors.npy")
    A = np.load(EMB / f"{DATASET}_item_factors.npy")
    ib = np.load(EMB / f"{DATASET}_item_bias.npy")
    rk = "none" if float(gamma) <= 0 else kind
    g = 0.0 if float(gamma) <= 0 else float(gamma)
    # PER_DS_RECIPE: kuairec mlsize LOCKED catalog_amp=1.0
    if "catalog_amp" not in str(spec):
        spec = (spec + "," if spec else "") + "catalog_amp=1.0"
    return build_world(
        X, A, str(bias), seed=int(seed), config=WorldConfig(), item_bias=ib,
        residual_gamma=g, residual_kind=rk, residual_spec=spec,
    )


def resolve_params(ship, cell: dict, seed: int):
    """Mirror v1.resolve_params against anime HPO tags under artifacts/full_study."""
    out = {}
    lin_dir = v1._finished_run_dir(ship, cell["lin_tag"], seed)
    for m in v1.LIN_ARMS:
        out[m] = (ship.load_best_params(lin_dir, m, cell["n"]), cell["lin_tag"])
    for m in v1.LIN_ARMS:
        arm = f"{m}_mlp64"
        for tag in cell["mlp_tags"]:
            try:
                d = v1._finished_run_dir(ship, tag, seed)
                out[arm] = (ship.load_best_params(d, m, cell["n"]), tag)
                break
            except (FileNotFoundError, RuntimeError):
                continue
        else:
            out[arm] = (dict(out[m][0]), "linear_fallback")
    return out


def one_job(cell_name: str, seed: int, args) -> dict:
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
    cell = CELL_BY_NAME[cell_name]
    n = int(cell["n"])
    kind, spec = ship.SPECS[cell["family"]]
    params = resolve_params(ship, cell, seed)

    dataset = build_anime_dataset(ship, seed, kind, spec, cell["gamma"], cell["bias"])
    cache = build_regression_split_cache(
        dataset, [6250, 25000, 100000], val_size=ship.VAL_SIZE, regression_size=ship.REG_SIZE,
        nested_train_prefixes=True, condition_seed=int(seed),
    )
    bundle = cache[(n, LOGGED_RUN_IDX)]
    train_data, select_data = bundle["train_data"], bundle["val_data"]
    sim = _simulate_from_embedding_policy(
        dataset, dataset["our_x"], dataset["our_a"], int(args.confirm_size),
        random_state=derive_seed(seed, "cookbook_kuairand_confirm", n),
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
    t_setup = time.perf_counter() - t0

    click_rate = float(np.mean(np.asarray(select_data["r"], dtype=np.float64)))
    bce_null = harden.bernoulli_bce(click_rate)
    sel, conf, true = {}, {}, {}
    row = dict(cell=cell_name, dataset=DATASET, emb_dir=str(EMB), panel=cell["panel"],
               family=cell["family"], bias=cell["bias"], gamma=float(cell["gamma"]),
               train_size=n, seed=int(seed), select_click_rate=click_rate, bce_null=bce_null,
               bce_mult=BCE_MULT, bce_thr=BCE_MULT * bce_null, schema=SCHEMA)
    for arm in v1.LIN_ARMS + v1.WIDE_ARMS:
        method = arm.split("_")[0]
        wide = arm.endswith("_mlp64")
        p, src = params[arm]
        ux, ua, div, cb = harden.train_arm_ext(
            dataset, train_data, scores_t, p, seed, method, device, train_size=n,
            transform="linear+mlp" if wide else "linear", hidden=MLP_HIDDEN,
        )
        sel[arm] = v1.arm_ope(ship, dataset, select_data, ux, ua, ship.CLIP_M)
        conf[arm] = v1.arm_ope(ship, dataset, confirm_data, ux, ua, ship.CLIP_M)
        true[arm] = float(_policy_greedy_reward_from_embeddings(dataset, ux, ua))
        row.update({
            f"{arm}_true": true[arm], f"{arm}_param_src": src, f"{arm}_hpo_trial": p["trial_number"],
            f"{arm}_diverged": int(div),
            f"{arm}_sel_hyb": 0.0,  # filled below
            f"{arm}_sel_soft": sel[arm]["soft"], f"{arm}_sel_ginf": sel[arm]["ginf"],
            f"{arm}_sel_gess_frac": sel[arm]["gess_frac"],
            f"{arm}_conf_soft": conf[arm]["soft"], f"{arm}_conf_ginf": conf[arm]["ginf"],
            f"{arm}_sel_bce": harden.heldout_bce(ux, ua, cb, select_data),
        })

    sc = v1.Scorer(args.tau, args.e_min, args.ess_rule, args.z, args.boot_b)
    for arm in sel:
        row[f"{arm}_sel_hyb"] = sc.score(sel[arm])
        row[f"{arm}_conf_hyb"] = sc.score(conf[arm])
    rng = lambda *lab: np.random.default_rng(derive_seed(seed, "cookbook_kuairand_boot", cell_name, *lab))

    def confirmed(w, l):
        return sc.score(conf[w]) - sc.score(conf[l]) > 0

    d1 = sc.duel(sel["dm"], sel["opc"], rng("stage1"))
    s1_point = "dm" if d1["delta"] >= 0 else "opc"
    loser = "opc" if s1_point == "dm" else "dm"
    conf_flip = 0 if d1["abstain"] else int(not confirmed(s1_point, loser))
    ab = bool(d1["abstain"]) or bool(conf_flip)
    row.update(s1_delta=d1["delta"], s1_se=d1["se"], s1_abstain=int(d1["abstain"]),
               s1_point_pick=s1_point, confirm_flip=conf_flip, ab_flag=int(ab))

    nll_ok = float(sel["nll"]["gess_frac"]) >= float(args.tau)
    delta = sc.score(sel["dm"]) - sc.score(sel["opc"])
    if ab:
        branch = "ABSTAIN"
    elif s1_point == "opc":
        branch = "DR"
    else:
        d_pl = sc.score(sel["dm"]) - sc.score(sel["nll"])
        hygiene = nll_ok and delta > 0 and d_pl >= float(args.kappa) * delta
        branch = "HYGIENE" if hygiene else "CAPACITY"
    row["branch"] = branch

    v_post = max(true.values())
    row["v_post"] = v_post
    row["always_opc_reg"] = 100.0 * (v_post - true["opc"])
    row["always_dm_reg"] = 100.0 * (v_post - true["dm"])
    row["ab_oracle_pick"] = "nll_mlp64" if true["nll_mlp64"] >= true["dm"] else "dm"

    def pack(ship_arm, regime):
        row["ship"] = ship_arm
        row["regime"] = regime
        row["reg_post_pp"] = 100.0 * (v_post - true[ship_arm])
        row["false_dm"] = int(ship_arm in ("dm", "dm_mlp64") and true["opc"] > true["dm"])

    if branch == "DR":
        ship_arm = "opc"
        d_w = sc.duel(sel["opc_mlp64"], sel["opc"], rng("dr_widen"))
        if d_w["delta"] > 0 and not d_w["abstain"] and confirmed("opc_mlp64", "opc"):
            ship_arm = "opc_mlp64"
        pack(ship_arm, "DR")
    elif branch == "HYGIENE":
        pack("dm", "HYGIENE")
    elif branch == "CAPACITY":
        pack("nll_mlp64", "CAPACITY_NLL")
    else:
        pick = harden.bce_abstain_pick(
            float(row["nll_mlp64_sel_bce"]), click_rate,
            family=cell["family"], bias=cell["bias"], bce_mult=BCE_MULT,
        )
        row["ab_bce_pick"] = pick
        row["proxy_agrees_oracle"] = int(pick == row["ab_oracle_pick"])
        pack(pick, "ABSTAIN_AB_BCE")

    if branch != "ABSTAIN":
        row["ab_bce_pick"] = row.get("ship", "")
        row["proxy_agrees_oracle"] = 1
    row["t_setup_s"] = round(t_setup, 3)
    row["t_total_s"] = round(time.perf_counter() - t0, 3)
    return row


def all_jobs(cells, seeds):
    jobs = []
    for c in ANIME_CELLS:
        if cells and c["cell"] not in cells:
            continue
        for s in (seeds if seeds is not None else c["seeds"]):
            jobs.append((c["cell"], int(s)))
    return jobs


def cmd_plan(args):
    jobs = all_jobs(args.cells, args.seeds)
    print(f"anime eval jobs={len(jobs)}")
    for c, n in Counter(c for c, _ in jobs).items():
        print(f"  {c}: {n}")


def cmd_run(args):
    shard_dir = Path(args.shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    out = shard_dir / f"shard_{args.shard}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if int(r.get("schema", -1)) == SCHEMA:
                    done.add((r["cell"], int(r["seed"])))
    jobs = [j for i, j in enumerate(all_jobs(args.cells, args.seeds))
            if i % args.num_shards == args.shard and j not in done]
    print(f"shard {args.shard}: {len(jobs)} jobs", flush=True)
    with out.open("a") as fh:
        for cell, seed in jobs:
            row = one_job(cell, seed, args)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"OK {cell} seed={seed} branch={row['branch']} ship={row['ship']} "
                  f"reg={row['reg_post_pp']:+.3f}", flush=True)


def cmd_summarize(args):
    rows, seen = [], set()
    for p in sorted(Path(args.shard_dir).glob("shard_*.jsonl")):
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["cell"], int(r["seed"]))
            if key in seen:
                continue
            seen.add(key)
            rows.append(r)
    if not rows:
        raise SystemExit("no rows")
    rows.sort(key=lambda r: (r["cell"], int(r["seed"])))
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with Path(args.long_csv).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def q90(xs):
        xs = list(xs)
        return float(np.quantile(xs, 0.9)) if xs else float("nan")

    ab = [r for r in rows if r["branch"] == "ABSTAIN"]
    agree = sum(int(r.get("proxy_agrees_oracle", 0)) for r in ab)
    lines = [
        "# Cookbook kuairand@mlsize transfer eval",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M')} (Asia/Jerusalem). "
        f"dataset=anime emb=`{EMB}` n={len(rows)}.",
        "",
        f"ABSTAIN BCE vs oracle: **{agree}/{len(ab)}**.",
        "",
        "| cell | n | mean | q90 | OPC q90 | ships | ABSTAIN |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for cell in sorted({r["cell"] for r in rows}):
        rs = [r for r in rows if r["cell"] == cell]
        regs = [float(r["reg_post_pp"]) for r in rs]
        ships = Counter(r["ship"] for r in rs)
        lines.append(
            f"| {cell} | {len(rs)} | {np.mean(regs):+.3f} | {q90(regs):+.3f} | "
            f"{q90(float(r['always_opc_reg']) for r in rs):+.3f} | {dict(ships)} | "
            f"{sum(1 for r in rs if r['branch']=='ABSTAIN')} |"
        )
    all_r = [float(r["reg_post_pp"]) for r in rows]
    opc = [float(r["always_opc_reg"]) for r in rows]
    lines += [
        "",
        f"all mean {np.mean(all_r):+.3f} q90 {q90(all_r):+.3f} vs OPC q90 {q90(opc):+.3f} "
        f"({'PASS' if q90(all_r) <= q90(opc) else 'FAIL'})",
        "",
        f"Long: `{args.long_csv}`",
        "",
    ]
    Path(args.summary_md).write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    os.chdir(REPO)
    _load()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run", "summarize"):
        p = sub.add_parser(name)
        p.add_argument("--cells", nargs="+", default=None, choices=[c["cell"] for c in ANIME_CELLS])
        p.add_argument("--seeds", type=int, nargs="+", default=None)
        p.add_argument("--shard-dir", default=str(SHARD_DIR))
        if name == "summarize":
            p.add_argument("--long-csv", default=str(LONG_CSV))
            p.add_argument("--summary-md", default=str(SUMMARY_MD))
        if name == "run":
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--num-shards", type=int, default=1)
            p.add_argument("--device", default="cuda")
            p.add_argument("--tau", type=float, default=0.02)
            p.add_argument("--e-min", type=float, default=200.0)
            p.add_argument("--ess-rule", default="frac")
            p.add_argument("--z", type=float, default=1.0)
            p.add_argument("--kappa", type=float, default=0.5)
            p.add_argument("--boot-b", type=int, default=400)
            p.add_argument("--confirm-size", type=int, default=20_000)
    args = ap.parse_args()
    {"plan": cmd_plan, "run": cmd_run, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
