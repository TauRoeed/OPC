#!/usr/bin/env python3
"""Scale val (and optionally train) N: does greedy-SNIPS start picking NLL when abs ESS grows?

Same HPO winners as the ship-rule grid. One train per (cell, seed, train_n); OPE on
val prefixes so policies are identical across val sizes.

Note: ESS/N for sparse greedy-NLL stays ~match-driven and need not grow with N;
absolute ESS should. We report both, plus soft / greedy-inf picks and regret.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from training.trainer_trials import (
    LOGGED_RUN_IDX,
    build_regression_split_cache,
    fit_shared_regression_bundle,
    _scores_lookup_from_bundle,
    CrossFitScoresLookup,
)
from training.run_full_study import _crossfit_bundles
from utils.seeding import derive_seed

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "snips_ship", Path(__file__).resolve().parent / "run_snips_ship_rule.py",
)
_ship = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ship)
CELLS = _ship.CELLS
METHODS = _ship.METHODS
REG_SIZE = _ship.REG_SIZE
SPECS = _ship.SPECS
build_dataset = _ship.build_dataset
find_run_dir = _ship.find_run_dir
load_best_params = _ship.load_best_params
ope_arm = _ship.ope_arm
train_arm = _ship.train_arm
OUT = _ship.OUT

# N-panel only (where NLL actually wins on this grid)
N_CELLS = [c for c in CELLS if c[0].startswith("N")]
VAL_PREFIXES = (20_000, 50_000, 100_000, 200_000)
TRAIN_SIZES = (100_000, 400_000)  # 100k = locked HPO; 400k = same knobs, more data


def _subset_val(val_data: dict, n: int) -> dict:
    n = min(int(n), int(len(val_data["r"])))
    out = {}
    for k, v in val_data.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) >= n:
            out[k] = v[:n]
        elif isinstance(v, (list, tuple)) and len(v) >= n:
            out[k] = v[:n]
        else:
            out[k] = v
    return out


def one_job(cell_id, family_key, gamma, _n_locked, run_tag, bias, seed, train_n, device: str):
    kind, spec = SPECS[family_key]
    dataset = build_dataset(seed, kind, spec, gamma, bias=bias)
    n_max = max(TRAIN_SIZES)
    v_max = max(VAL_PREFIXES)
    cache = build_regression_split_cache(
        dataset, list(TRAIN_SIZES),
        val_size=v_max, regression_size=REG_SIZE,
        nested_train_prefixes=True, condition_seed=int(seed),
    )
    bundle = cache[(int(train_n), LOGGED_RUN_IDX)]
    train_data, val_full = bundle["train_data"], bundle["val_data"]
    assert len(val_full["r"]) >= v_max, (len(val_full["r"]), v_max)

    q_bundle = fit_shared_regression_bundle(
        dataset, train_data, reward_model="regression", reward_features="interaction",
    )
    user_fold = np.random.default_rng(derive_seed(seed, "crossfit", "user_fold")).integers(
        0, 5, int(dataset["n_users"])
    )
    fold_bundles = _crossfit_bundles(
        dataset, train_data, user_fold, 5,
        reward_model="regression", reward_features="interaction",
    )
    device_t = torch.device(device)
    shared_scores = _scores_lookup_from_bundle(q_bundle, device_t)
    scores_t = CrossFitScoresLookup(
        [_scores_lookup_from_bundle(b, device_t) for b in fold_bundles],
        user_fold, shared_scores,
    )
    q_model = q_bundle["regression_model"]
    run_dir = find_run_dir(run_tag, seed)

    emb = {}
    study = {}
    for method in METHODS:
        params = load_best_params(run_dir, method, train_n)  # falls back to 100k HPO
        ux, ua = train_arm(
            dataset, train_data, scores_t, params, seed, method, device_t, train_size=int(train_n),
        )
        emb[method] = (ux, ua)
        study[method] = params["study_greedy"]

    rows = []
    for v in VAL_PREFIXES:
        val_data = _subset_val(val_full, v)
        metrics = {}
        for method in METHODS:
            ux, ua = emb[method]
            metrics[method] = ope_arm(dataset, val_data, ux, ua, q_model.predict_pairs)
        oracle = max(METHODS, key=lambda m: metrics[m]["true_greedy"])
        soft = max(METHODS, key=lambda m: metrics[m]["snips"])
        ginf = max(METHODS, key=lambda m: metrics[m]["greedy_by_clip"]["inf"]["snips"])
        g10 = max(METHODS, key=lambda m: metrics[m]["snips_greedy"])

        def regret(choice):
            return (metrics[oracle]["true_greedy"] - metrics[choice]["true_greedy"]) * 100.0

        row = dict(
            cell_id=cell_id, bias=bias, gamma=float(gamma), seed=int(seed),
            train_size=int(train_n), val_size=int(v),
            oracle=oracle,
            soft_pick=soft, ginf_pick=ginf, g10_pick=g10,
            soft_match=int(soft == oracle), ginf_match=int(ginf == oracle), g10_match=int(g10 == oracle),
            regret_soft_pp=regret(soft), regret_ginf_pp=regret(ginf), regret_g10_pp=regret(g10),
            regret_always_dm_pp=regret("dm"), regret_always_opc_pp=regret("opc"),
            regret_always_nll_pp=regret("nll"),
            oracle_true=metrics[oracle]["true_greedy"],
        )
        for m in METHODS:
            row[f"{m}_true"] = metrics[m]["true_greedy"]
            row[f"{m}_snips"] = metrics[m]["snips"]
            row[f"{m}_snips_ginf"] = metrics[m]["greedy_by_clip"]["inf"]["snips"]
            row[f"{m}_gess"] = metrics[m]["greedy_ess"]
            row[f"{m}_gess_frac"] = metrics[m]["greedy_ess_frac"]
            row[f"{m}_gmatch"] = metrics[m]["greedy_match_frac"]
            row[f"{m}_study_true"] = study[m]
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> str:
    import numpy as np
    from collections import defaultdict, Counter

    lines = [
        "# SNIPS N-scale (val prefixes; N-panel)",
        "",
        "Train once per (cell, seed, train_n); OPE on val prefixes. HPO knobs from N=100k winners.",
        "",
        "| train_n | val_n | soft hit% | ginf hit% | soft regret | ginf regret | "
        "NLL abs ESS | NLL ESS/N | NLL match | #oracle=NLL | ginf→NLL when oracle=NLL |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by = defaultdict(list)
    for r in rows:
        by[(int(r["train_size"]), int(r["val_size"]))].append(r)
    for key in sorted(by):
        rs = by[key]
        nll_o = [r for r in rs if r["oracle"] == "nll"]
        ginf_nll = sum(1 for r in nll_o if r["ginf_pick"] == "nll")
        lines.append(
            "| {tn} | {vn} | {sh:.0f}% | {gh:.0f}% | {rs:+.3f} | {rg:+.3f} | "
            "{ess:.1f} | {ef:.4f} | {gm:.4f} | {no} | {gn}/{nto} |".format(
                tn=key[0], vn=key[1],
                sh=100 * np.mean([r["soft_match"] for r in rs]),
                gh=100 * np.mean([r["ginf_match"] for r in rs]),
                rs=float(np.mean([r["regret_soft_pp"] for r in rs])),
                rg=float(np.mean([r["regret_ginf_pp"] for r in rs])),
                ess=float(np.mean([r["nll_gess"] for r in rs])),
                ef=float(np.mean([r["nll_gess_frac"] for r in rs])),
                gm=float(np.mean([r["nll_gmatch"] for r in rs])),
                no=len(nll_o), gn=ginf_nll, nto=max(len(nll_o), 1),
            )
        )

    lines += ["", "## Confusion greedy-inf by val_n (train=100k)", ""]
    for vn in VAL_PREFIXES:
        rs = [r for r in rows if int(r["train_size"]) == 100000 and int(r["val_size"]) == vn]
        if not rs:
            continue
        conf = Counter((r["oracle"], r["ginf_pick"]) for r in rs)
        hit = sum(conf[(m, m)] for m in METHODS)
        lines.append(f"### val={vn}  hit={hit}/{len(rs)}")
        lines.append("| oracle \\ ginf | nll | opc | dm |")
        lines.append("|---|---:|---:|---:|")
        for o in METHODS:
            lines.append(
                f"| {o} | {conf[(o,'nll')]} | {conf[(o,'opc')]} | {conf[(o,'dm')]} |"
            )
        lines.append("")
    return "\n".join(lines)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--train-sizes", type=int, nargs="+", default=list(TRAIN_SIZES))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-tag", default="nscale")
    args = ap.parse_args()
    want = set(args.cells) if args.cells else None
    cells = [c for c in N_CELLS if want is None or c[0] in want]

    jobs = []
    for c in cells:
        seeds = args.seeds if args.seeds is not None else c[6]
        for tn in args.train_sizes:
            for s in seeds:
                jobs.append((*c[:6], s, int(tn), args.device))

    rows = []
    for j in jobs:
        print(f"... {j[0]} seed={j[6]} train={j[7]}", flush=True)
        part = one_job(*j)
        rows.extend(part)
        last = part[-1]
        print(
            f"done {j[0]} seed={j[6]} train={j[7]} oracle={last['oracle']} "
            f"ginf@vmax={last['ginf_pick']} nll_ess@vmax={last['nll_gess']:.1f}",
            flush=True,
        )

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"snips_n_scale_long_{args.out_tag}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    md = summarize(rows)
    (OUT / f"snips_n_scale_SUMMARY_{args.out_tag}.md").write_text(md)
    print(md)
    print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
