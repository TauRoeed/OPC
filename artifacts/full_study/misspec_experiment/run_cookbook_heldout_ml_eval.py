#!/usr/bin/env python3
"""Doctrine eval on held-out ML interpolant cells (HPO from run_cookbook_heldout_ml_lock.sh)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
OUT = Path("artifacts/full_study/misspec_experiment")
SHARD_DIR = OUT / "logs" / "cookbook_heldout_ml_eval_shards"
LONG_CSV = OUT / "cookbook_heldout_ml_eval_long.csv"
SUMMARY_MD = OUT / "cookbook_heldout_ml_eval_SUMMARY.md"
SEEDS = list(range(320, 330))

sys.path.insert(0, str(REPO))
harden = None
v1 = None

CELLS = [
    dict(cell="HO_softand_g1_high", panel="N", family="softand", gamma=1.0, n=100_000, bias="high",
         seeds=SEEDS, lin_tag="cookbook_heldout_softand_g1_high_lin",
         mlp_tags=("cookbook_heldout_softand_g1_high_mlp64",), base="SA_capflip"),
    dict(cell="HO_softand_g2_none", panel="F", family="softand", gamma=2.0, n=100_000, bias="none",
         seeds=SEEDS, lin_tag="cookbook_heldout_softand_g2_none_lin",
         mlp_tags=("cookbook_heldout_softand_g2_none_mlp64",), base="SA_null"),
    dict(cell="HO_rstar_g0p5_none", panel="F", family="rstar", gamma=0.5, n=100_000, bias="none",
         seeds=SEEDS, lin_tag="cookbook_heldout_rstar_g0p5_none_lin",
         mlp_tags=("cookbook_heldout_rstar_g0p5_none_mlp64",), base="Rstar_persist"),
]
CELL_BY = {c["cell"]: c for c in CELLS}


def _load():
    global harden, v1
    import importlib.util
    spec = importlib.util.spec_from_file_location("harden_ho", _HERE / "run_cookbook_v1_harden.py")
    harden = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(harden)
    v1 = harden._load_v1()
    harden.v1 = v1


def resolve_params(ship, cell: dict, seed: int):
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


def all_jobs():
    return [(c["cell"], int(s)) for c in CELLS for s in c["seeds"]]


def one_job(cell_name: str, seed: int, args):
    cell = CELL_BY[cell_name]
    base = dict(v1.CELL_BY_NAME[cell["base"]])
    base.update({k: cell[k] for k in ("cell", "panel", "family", "gamma", "n", "bias", "seeds", "lin_tag", "mlp_tags")})
    base["src"] = cell_name
    v1.CELL_BY_NAME[cell_name] = base
    orig = harden.resolve_params_transfer

    def _resolve(ship, c, s):
        if c["cell"] == cell_name:
            return resolve_params(ship, cell, s), None
        return orig(ship, c, s)

    harden.resolve_params_transfer = _resolve
    try:
        return harden.one_job(cell_name, seed, args)
    finally:
        harden.resolve_params_transfer = orig


def cmd_run(args):
    _load()
    os.chdir(REPO)
    shard_dir = Path(args.shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    out = shard_dir / f"shard_{args.shard}.jsonl"
    done = set()
    if out.exists():
        for line in out.open():
            r = json.loads(line)
            done.add((r["cell"], int(r["seed"])))
    jobs = [j for i, j in enumerate(all_jobs())
            if i % args.num_shards == args.shard and j not in done]
    print(f"shard {args.shard}: {len(jobs)} jobs", flush=True)

    class A:
        pass
    ha = A()
    for k, v in dict(device=args.device, confirm_size=args.confirm_size, tau=args.tau, kappa=args.kappa,
                     z=args.z, e_min=args.e_min, ess_rule=args.ess_rule, boot_b=args.boot_b,
                     bce_mult=args.bce_mult, brier_mult=args.brier_mult).items():
        setattr(ha, k, v)
    with out.open("a") as f:
        for cell, seed in jobs:
            row = one_job(cell, seed, ha)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"OK {cell} seed={seed} ship={row.get('ship')} reg={float(row.get('reg_post_pp', nan)):+.3f}",
                  flush=True)


nan = float("nan")


def cmd_summarize(args):
    rows = []
    for p in sorted(Path(args.shard_dir).glob("shard_*.jsonl")):
        for line in p.open():
            rows.append(json.loads(line))
    if not rows:
        raise SystemExit("no rows")
    keys = sorted({k for r in rows for k in r})
    with LONG_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    lines = ["# Held-out ML interpolant cookbook eval", "", f"n={len(rows)}", "",
             "| cell | n | mean | q90 | OPC q90 | ships |",
             "|---|---:|---:|---:|---:|---|"]
    for cell, rs in sorted(defaultdict(list, {r["cell"]: [] for r in rows}).items()) if False else []:
        pass
    by = defaultdict(list)
    for r in rows:
        by[r["cell"]].append(r)
    all_regs, all_opc = [], []
    for cell, rs in sorted(by.items()):
        regs = [float(r["reg_post_pp"]) for r in rs]
        opc = [float(r["always_opc_reg"]) for r in rs]
        ships = defaultdict(int)
        for r in rs:
            ships[r["ship"]] += 1
        all_regs.extend(regs)
        all_opc.extend(opc)
        lines.append(
            f"| {cell} | {len(rs)} | {np.mean(regs):+.3f} | {np.quantile(regs, 0.9):+.3f} | "
            f"{np.quantile(opc, 0.9):+.3f} | {dict(ships)} |"
        )
    q90, oq = float(np.quantile(all_regs, 0.9)), float(np.quantile(all_opc, 0.9))
    lines += ["", f"all mean {np.mean(all_regs):+.3f} q90 {q90:+.3f} vs OPC q90 {oq:+.3f} "
              f"({'PASS' if q90 < oq else 'FAIL'})", ""]
    SUMMARY_MD.write_text("\n".join(lines))
    print(SUMMARY_MD.read_text())


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run", "summarize"):
        sp = sub.add_parser(name)
        sp.add_argument("--shard-dir", default=str(SHARD_DIR))
        if name == "run":
            sp.add_argument("--shard", type=int, default=0)
            sp.add_argument("--num-shards", type=int, default=1)
            sp.add_argument("--device", default="cuda")
            sp.add_argument("--confirm-size", type=int, default=20000)
            sp.add_argument("--tau", type=float, default=0.02)
            sp.add_argument("--kappa", type=float, default=0.5)
            sp.add_argument("--z", type=float, default=1.0)
            sp.add_argument("--e-min", type=float, default=50.0)
            sp.add_argument("--ess-rule", default="frac")
            sp.add_argument("--boot-b", type=int, default=200)
            sp.add_argument("--bce-mult", type=float, default=0.95)
            sp.add_argument("--brier-mult", type=float, default=0.95)
    args = p.parse_args()
    if args.cmd == "plan":
        print(f"jobs={len(all_jobs())}")
    elif args.cmd == "run":
        cmd_run(args)
    else:
        cmd_summarize(args)


if __name__ == "__main__":
    main()
