#!/usr/bin/env python3
"""Run 1: log-only well-spec surrogate via Δ_RP = BCE(q̂) − BCE(nll_mlp).

Lightweight: fit shared q̂ + train nll_mlp64 only (no DM/OPC arms).
Joins existing harden long CSV for branch / oracle / regret.

Freeze z_RP on even seeds; validate odd + anime.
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
SHARD_DIR = OUT / "logs" / "cookbook_wellspec_surrogate_shards"
ANIME_SHARD_DIR = OUT / "logs" / "cookbook_wellspec_anime_shards"
LONG_CSV = OUT / "cookbook_wellspec_surrogate_long.csv"
SUMMARY_MD = OUT / "cookbook_wellspec_surrogate_SUMMARY.md"
MVP_CSV = OUT / "cookbook_v1_bce_mvp_long.csv"
ANIME_CSV = OUT / "cookbook_anime_eval_long.csv"
SCHEMA = 1
EMB_MLSIZE = Path("BPR/embeddings_mlsize")

sys.path.insert(0, str(REPO))

harden = None
v1 = None


def _load():
    global harden, v1
    import importlib.util
    spec = importlib.util.spec_from_file_location("harden_ws", _HERE / "run_cookbook_v1_harden.py")
    harden = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(harden)
    v1 = harden._load_v1()
    harden.v1 = v1


def bce_losses_from_probs(p: np.ndarray, r: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    r = np.asarray(r, dtype=np.float64)
    return -(r * np.log(p) + (1.0 - r) * np.log(1.0 - p))


def bce_losses_from_logits(z: np.ndarray, r: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    return np.maximum(z, 0) - z * r + np.log1p(np.exp(-np.abs(z)))


def logged_qhat_probs(lookup, data: dict, chunk: int = 4096) -> np.ndarray:
    users = np.asarray(data["x_idx"], dtype=np.int64)
    actions = np.asarray(data["a"], dtype=np.int64)
    out = np.empty(len(users), dtype=np.float64)
    for s in range(0, len(users), chunk):
        e = min(len(users), s + chunk)
        u = users[s:e]
        a = actions[s:e]
        uniq, inv = np.unique(u, return_inverse=True)
        q = np.asarray(lookup.qhat_rows_numpy(uniq), dtype=np.float64)
        if q.ndim == 3:
            q = q[:, :, 0]
        out[s:e] = q[inv, a]
    return out


def load_ref_index(path: Path) -> dict[tuple[str, int], dict]:
    if not path.exists():
        return {}
    import pandas as pd
    df = pd.read_csv(path)
    out = {}
    for _, r in df.iterrows():
        out[(str(r["cell"]), int(r["seed"]))] = r.to_dict()
    return out


def mvp_jobs() -> list[tuple[str, int]]:
    return [(c["cell"], int(s)) for c in v1.MVP_CELLS for s in c["seeds"]]


def anime_jobs() -> list[tuple[str, int]]:
    import importlib.util
    spec = importlib.util.spec_from_file_location("anime_eval_ws", _HERE / "run_cookbook_anime_eval.py")
    anime = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(anime)
    return [(c["cell"], int(s)) for c in anime.ANIME_CELLS for s in c["seeds"]]


def one_job_anime(cell_name: str, seed: int, args, ref: dict | None) -> dict:
    """Δ_RP probe on anime@mlsize (nll_mlp64 + q̂ only)."""
    import importlib.util
    import torch
    from training.run_full_study import _crossfit_bundles
    from training.trainer_trials import (
        LOGGED_RUN_IDX, CrossFitScoresLookup,
        _scores_lookup_from_bundle, build_regression_split_cache,
        fit_shared_regression_bundle,
    )
    from utils.seeding import derive_seed

    spec = importlib.util.spec_from_file_location("anime_eval_ws", _HERE / "run_cookbook_anime_eval.py")
    anime = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(anime)
    anime.harden = harden
    anime.v1 = v1

    t0 = time.perf_counter()
    ship = v1._load_ship_module()
    cell = anime.CELL_BY_NAME[cell_name]
    n = int(cell["n"])
    kind, rspec = ship.SPECS[cell["family"]]
    params = anime.resolve_params(ship, cell, seed)
    dataset = anime.build_anime_dataset(ship, seed, kind, rspec, cell["gamma"], cell["bias"])
    cache = build_regression_split_cache(
        dataset, [6250, 25000, 100000], val_size=ship.VAL_SIZE, regression_size=ship.REG_SIZE,
        nested_train_prefixes=True, condition_seed=int(seed),
    )
    bundle = cache[(n, LOGGED_RUN_IDX)]
    train_data, select_data = bundle["train_data"], bundle["val_data"]
    q_bundle = fit_shared_regression_bundle(
        dataset, train_data, reward_model="regression", reward_features="interaction",
    )
    user_fold = np.random.default_rng(derive_seed(seed, "crossfit", "user_fold")).integers(
        0, 5, int(dataset["n_users"]))
    fold_bundles = _crossfit_bundles(
        dataset, train_data, user_fold, 5,
        reward_model="regression", reward_features="interaction",
    )
    device = torch.device(args.device)
    scores_t = CrossFitScoresLookup(
        [_scores_lookup_from_bundle(b, device) for b in fold_bundles],
        user_fold, _scores_lookup_from_bundle(q_bundle, device),
    )
    q_lookup = _scores_lookup_from_bundle(q_bundle, "cpu")
    p_arm, src = params["nll_mlp64"]
    ux, ua, div, cb = harden.train_arm_ext(
        dataset, train_data, scores_t, p_arm, seed, "nll", device, train_size=n,
        transform="linear+mlp", hidden=v1.MLP_HIDDEN,
    )
    r = np.asarray(select_data["r"], dtype=np.float64)
    q_prob = logged_qhat_probs(q_lookup, select_data)
    loss_q = bce_losses_from_probs(q_prob, r)
    z_mlp = harden._logged_click_logits(ux, ua, float(cb) if cb is not None else 0.0, select_data)
    loss_mlp = bce_losses_from_logits(z_mlp, r) if cb is not None else np.full_like(r, np.nan)
    bce_q = float(np.mean(loss_q))
    bce_mlp = float(np.mean(loss_mlp)) if np.isfinite(loss_mlp).all() else float("nan")
    d = loss_q - loss_mlp
    delta_rp = float(np.mean(d)) if np.isfinite(d).all() else float("nan")
    se_rp = float(np.std(d, ddof=1) / math.sqrt(len(d))) if np.isfinite(d).all() and len(d) > 1 else float("nan")
    row = dict(
        cell=cell_name, seed=int(seed), dataset="anime", panel=cell["panel"],
        family=cell["family"], bias=cell["bias"], gamma=float(cell["gamma"]),
        train_size=n, nll_mlp64_param_src=src, nll_mlp64_diverged=int(div),
        qhat_sel_bce=bce_q, nll_mlp64_sel_bce=bce_mlp,
        delta_rp=delta_rp, se_rp=se_rp, n_select=int(len(r)),
        schema=SCHEMA, t_total_s=round(time.perf_counter() - t0, 3),
        device=str(device),
    )
    if ref:
        for k in (
            "branch", "ship", "ab_flag", "s1_abstain", "ab_oracle_pick", "ab_bce_pick",
            "reg_post_pp", "always_opc_reg", "always_dm_reg", "dm_true", "opc_true",
            "nll_mlp64_true", "v_post", "select_click_rate", "bce_null", "bce_thr",
        ):
            if k in ref:
                row[f"ref_{k}"] = ref[k]
    return row


def one_job_ml(cell_name: str, seed: int, args, ref: dict | None) -> dict:
    import torch
    from training.run_full_study import _crossfit_bundles
    from training.trainer_trials import (
        LOGGED_RUN_IDX, CrossFitScoresLookup,
        _scores_lookup_from_bundle, build_regression_split_cache,
        fit_shared_regression_bundle,
    )
    from utils.seeding import derive_seed

    t0 = time.perf_counter()
    ship = v1._load_ship_module()
    cell = v1.CELL_BY_NAME[cell_name]
    n = int(cell["n"])
    kind, spec = ship.SPECS[cell["family"]]
    params, transfer_from = harden.resolve_params_transfer(ship, cell, seed)

    dataset = ship.build_dataset(seed, kind, spec, cell["gamma"], bias=cell["bias"])
    cache = build_regression_split_cache(
        dataset, [6250, 25000, 100000], val_size=ship.VAL_SIZE, regression_size=ship.REG_SIZE,
        nested_train_prefixes=True, condition_seed=int(seed),
    )
    bundle = cache[(n, LOGGED_RUN_IDX)]
    train_data, select_data = bundle["train_data"], bundle["val_data"]

    q_bundle = fit_shared_regression_bundle(
        dataset, train_data, reward_model="regression", reward_features="interaction",
    )
    user_fold = np.random.default_rng(derive_seed(seed, "crossfit", "user_fold")).integers(
        0, 5, int(dataset["n_users"]))
    fold_bundles = _crossfit_bundles(
        dataset, train_data, user_fold, 5,
        reward_model="regression", reward_features="interaction",
    )
    device = torch.device(args.device)
    scores_t = CrossFitScoresLookup(
        [_scores_lookup_from_bundle(b, device) for b in fold_bundles],
        user_fold, _scores_lookup_from_bundle(q_bundle, device),
    )
    q_lookup = _scores_lookup_from_bundle(q_bundle, "cpu")

    p_arm, src = params["nll_mlp64"]
    ux, ua, div, cb = harden.train_arm_ext(
        dataset, train_data, scores_t, p_arm, seed, "nll", device, train_size=n,
        transform="linear+mlp", hidden=v1.MLP_HIDDEN,
    )
    r = np.asarray(select_data["r"], dtype=np.float64)
    q_prob = logged_qhat_probs(q_lookup, select_data)
    loss_q = bce_losses_from_probs(q_prob, r)
    z_mlp = harden._logged_click_logits(ux, ua, float(cb) if cb is not None else 0.0, select_data)
    if cb is None:
        loss_mlp = np.full_like(r, np.nan)
    else:
        loss_mlp = bce_losses_from_logits(z_mlp, r)

    bce_q = float(np.mean(loss_q))
    bce_mlp = float(np.mean(loss_mlp)) if np.isfinite(loss_mlp).all() else float("nan")
    d = loss_q - loss_mlp
    delta_rp = float(np.mean(d)) if np.isfinite(d).all() else float("nan")
    se_rp = float(np.std(d, ddof=1) / math.sqrt(len(d))) if np.isfinite(d).all() and len(d) > 1 else float("nan")

    row = dict(
        cell=cell_name, seed=int(seed), dataset="ml", panel=cell["panel"],
        family=cell["family"], bias=cell["bias"], gamma=float(cell["gamma"]),
        train_size=n, param_transfer_from="" if transfer_from is None else int(transfer_from),
        nll_mlp64_param_src=src, nll_mlp64_diverged=int(div),
        qhat_sel_bce=bce_q, nll_mlp64_sel_bce=bce_mlp,
        delta_rp=delta_rp, se_rp=se_rp, n_select=int(len(r)),
        schema=SCHEMA, t_total_s=round(time.perf_counter() - t0, 3),
        device=str(device),
    )
    if ref:
        for k in (
            "branch", "ship", "ab_flag", "s1_abstain", "ab_oracle_pick", "ab_bce_pick",
            "reg_post_pp", "always_opc_reg", "always_dm_reg", "dm_true", "opc_true",
            "nll_mlp64_true", "v_post", "select_click_rate", "bce_null", "bce_thr",
            "nll_mlp64_bce_vs_nll", "cf_oracle_reg",
        ):
            if k in ref and ref[k] == ref[k]:  # not NaN
                row[f"ref_{k}"] = ref[k]
            elif k in ref:
                row[f"ref_{k}"] = ref[k]
    return row


def annotate_surrogate(rows: list[dict], z_rp: float) -> list[dict]:
    out = []
    for r in rows:
        rr = dict(r)
        dr = float(rr["delta_rp"])
        se = float(rr["se_rp"])
        looks_ws = int(np.isfinite(dr) and np.isfinite(se) and dr <= float(z_rp) * se)
        rr["z_rp"] = float(z_rp)
        rr["looks_wellspec"] = looks_ws
        # Monday ABSTAIN rule under surrogate (CAPACITY guard optional)
        branch = str(rr.get("ref_branch", ""))
        bce_mlp = float(rr["nll_mlp64_sel_bce"])
        bce_thr = float(rr.get("ref_bce_thr", float("nan")))
        if branch == "ABSTAIN":
            if looks_ws:
                pick = "dm"
            elif np.isfinite(bce_thr) and bce_mlp < bce_thr:
                pick = "nll_mlp64"
            else:
                pick = "dm"
            rr["sur_ab_pick"] = pick
            rr["sur_ship"] = pick
        elif branch == "CAPACITY":
            # secondary: if looks well-spec, keep DM instead of forced NLL
            rr["sur_ab_pick"] = ""
            rr["sur_ship"] = "dm" if looks_ws else "nll_mlp64"
        else:
            rr["sur_ab_pick"] = ""
            rr["sur_ship"] = str(rr.get("ref_ship", ""))
        oracle = str(rr.get("ref_ab_oracle_pick", ""))
        if branch == "ABSTAIN" and oracle in ("dm", "nll_mlp64"):
            rr["sur_agrees_oracle"] = int(rr["sur_ab_pick"] == oracle)
        else:
            rr["sur_agrees_oracle"] = ""
        out.append(rr)
    return out


def summarize(rows: list[dict], z_rp: float) -> str:
    rows = annotate_surrogate(rows, z_rp)
    ab = [r for r in rows if str(r.get("ref_branch")) == "ABSTAIN"]
    lines = [
        f"# Well-spec surrogate (Δ_RP) — z_RP={z_rp}",
        "",
        f"Rows={len(rows)} ABSTAIN={len(ab)}",
        "",
        "| split | n_ab | agree | W0_midN NLL ships | false keep-DM (Noise/Rstar/SA_null) |",
        "|---|---:|---:|---:|---:|",
    ]

    def split_rows(pred):
        return [r for r in ab if pred(r)]

    def stats(rs):
        if not rs:
            return "0", "—", "—", "—"
        agree = [r for r in rs if r.get("sur_agrees_oracle") != ""]
        n_ag = sum(int(r["sur_agrees_oracle"]) for r in agree)
        w0 = [r for r in rs if r["cell"] == "W0_midN"]
        w0_nll = sum(1 for r in w0 if r.get("sur_ab_pick") == "nll_mlp64")
        falsers = [r for r in rs if r["cell"] in ("Noise_high", "Rstar_high", "SA_null")
                   and r.get("sur_ab_pick") == "dm" and r.get("ref_ab_oracle_pick") == "nll_mlp64"]
        return (str(len(rs)), f"{n_ag}/{len(agree)}" if agree else "—",
                f"{w0_nll}/{len(w0)}" if w0 else "—", str(len(falsers)))

    even = split_rows(lambda r: int(r["seed"]) % 2 == 0)
    odd = split_rows(lambda r: int(r["seed"]) % 2 == 1)
    ml = split_rows(lambda r: r.get("dataset", "ml") == "ml")
    anime = split_rows(lambda r: r.get("dataset") == "anime")
    for name, rs in (("even(freeze)", even), ("odd(valid)", odd), ("ml_all", ml), ("anime", anime), ("all_ab", ab)):
        a, b, c, d = stats(rs)
        lines.append(f"| {name} | {a} | {b} | {c} | {d} |")

    # pooled regret under surrogate ship (need true CTR from ref)
    def regret_for(ship_key: str, r: dict) -> float | None:
        v_post = r.get("ref_v_post")
        if v_post is None or v_post != v_post:
            return None
        key = {"dm": "ref_dm_true", "opc": "ref_opc_true", "nll_mlp64": "ref_nll_mlp64_true"}.get(ship_key)
        if not key or r.get(key) is None or r.get(key) != r.get(key):
            return None
        return 100.0 * (float(v_post) - float(r[key]))

    regs, opc_regs = [], []
    for r in rows:
        if r.get("dataset", "ml") != "ml":
            continue
        rg = regret_for(str(r.get("sur_ship", "")), r)
        if rg is not None:
            regs.append(rg)
        if r.get("ref_always_opc_reg") == r.get("ref_always_opc_reg"):
            opc_regs.append(float(r["ref_always_opc_reg"]))
    if regs:
        q90 = float(np.quantile(regs, 0.9))
        lines += [
            "",
            f"ML pooled surrogate mean/q90 regret: {np.mean(regs):+.3f} / {q90:+.3f} "
            f"(n={len(regs)}); always-OPC q90={np.quantile(opc_regs, 0.9):+.3f}" if opc_regs else "",
        ]
    return "\n".join(lines) + "\n"


def cmd_plan(args):
    _load()
    jobs = anime_jobs() if args.preset == "anime" else mvp_jobs()
    print(f"preset={args.preset} jobs={len(jobs)}")
    print(Counter(c for c, _ in jobs))


def cmd_run(args):
    _load()
    os.chdir(REPO)
    shard_dir = Path(args.shard_dir)
    if args.preset == "anime" and args.shard_dir == str(SHARD_DIR):
        shard_dir = ANIME_SHARD_DIR
    shard_dir.mkdir(parents=True, exist_ok=True)
    out = shard_dir / f"shard_{args.shard}.jsonl"
    done = set()
    if out.exists():
        for line in out.open():
            try:
                r = json.loads(line)
                done.add((r["cell"], int(r["seed"])))
            except Exception:
                pass
    ref = load_ref_index(ANIME_CSV if args.preset == "anime" else MVP_CSV)
    allj = anime_jobs() if args.preset == "anime" else mvp_jobs()
    jobs = [j for i, j in enumerate(allj)
            if i % args.num_shards == args.shard and j not in done]
    print(f"preset={args.preset} shard {args.shard}/{args.num_shards}: {len(jobs)} jobs "
          f"(skip {len(done)})", flush=True)
    with out.open("a") as f:
        for cell, seed in jobs:
            if args.preset == "anime":
                row = one_job_anime(cell, seed, args, ref.get((cell, seed)))
            else:
                row = one_job_ml(cell, seed, args, ref.get((cell, seed)))
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"OK {cell} seed={seed} dRP={row['delta_rp']:+.4f}±{row['se_rp']:.4f} "
                  f"t={row['t_total_s']}s", flush=True)


def _read_shards(shard_dir: Path) -> list[dict]:
    rows = []
    for p in sorted(Path(shard_dir).glob("shard_*.jsonl")):
        for line in p.open():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def cmd_summarize(args):
    rows = _read_shards(Path(args.shard_dir))
    for extra in getattr(args, "extra_shard_dirs", None) or []:
        rows.extend(_read_shards(Path(extra)))
    if not rows:
        raise SystemExit(f"no rows in {args.shard_dir}")
    # write long csv
    keys = sorted({k for r in rows for k in r})
    with LONG_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    parts = []
    for z in args.z_grid:
        parts.append(summarize(rows, z))
        parts.append("")
    # pick freeze: even-seed agree maximized among z with W0_midN NLL ships <=1 on even
    best = None
    for z in args.z_grid:
        ann = annotate_surrogate(rows, z)
        even_ab = [r for r in ann if str(r.get("ref_branch")) == "ABSTAIN" and int(r["seed"]) % 2 == 0
                   and r.get("dataset", "ml") == "ml"]
        agree = [r for r in even_ab if r.get("sur_agrees_oracle") != ""]
        n_ag = sum(int(r["sur_agrees_oracle"]) for r in agree) if agree else -1
        w0 = [r for r in even_ab if r["cell"] == "W0_midN"]
        w0_nll = sum(1 for r in w0 if r.get("sur_ab_pick") == "nll_mlp64")
        cand = (n_ag, -w0_nll, -z)  # prefer agree, few W0 NLL, smaller z tiebreak via -z? prefer larger agree
        if best is None or cand > best[0]:
            best = (cand, z, n_ag, w0_nll, len(agree))
    if best:
        parts.append(
            f"**Freeze pick (even ML ABSTAIN):** z_RP={best[1]} agree={best[2]}/{best[4]} "
            f"W0_midN NLL ships={best[3]}"
        )
        parts.append("")
        parts.append(summarize(rows, best[1]))
    SUMMARY_MD.write_text("\n".join(parts))
    print(SUMMARY_MD.read_text())


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run", "summarize"):
        sp = sub.add_parser(name)
        sp.add_argument("--shard-dir", default=str(SHARD_DIR))
        sp.add_argument("--preset", choices=("ml", "anime"), default="ml")
        if name == "run":
            sp.add_argument("--shard", type=int, default=0)
            sp.add_argument("--num-shards", type=int, default=1)
            sp.add_argument("--device", default="cuda")
        if name == "summarize":
            sp.add_argument("--z-grid", type=float, nargs="+", default=[0.5, 1.0, 2.0])
            sp.add_argument("--extra-shard-dirs", nargs="*", default=[])
    args = p.parse_args()
    if args.cmd == "plan":
        cmd_plan(args)
    elif args.cmd == "run":
        cmd_run(args)
    else:
        cmd_summarize(args)


if __name__ == "__main__":
    main()
