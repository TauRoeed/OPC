#!/usr/bin/env python3
"""Doctrine eval for fair OPC-loss confirmatory HPO tags (sndr / ipw).

Cells: W0_midN + SA_capflip × 10 seeds. Uses loss-tag HPO for lin+mlp64.
Compares post-action regret under LOCK doctrine vs always-OPC.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
OUT = Path("artifacts/full_study/misspec_experiment")
SHARD_DIR = OUT / "logs" / "cookbook_loss_confirm_eval_shards"
LONG_CSV = OUT / "cookbook_loss_confirm_eval_long.csv"
SUMMARY_MD = OUT / "cookbook_loss_confirm_eval_SUMMARY.md"

sys.path.insert(0, str(REPO))
harden = None
v1 = None

LOSSES = ("sndr", "ipw")
SEEDS_F = list(range(320, 330))
SEEDS_N = list(range(300, 310))


def _load():
    global harden, v1
    import importlib.util
    spec = importlib.util.spec_from_file_location("harden_loss", _HERE / "run_cookbook_v1_harden.py")
    harden = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(harden)
    v1 = harden._load_v1()
    harden.v1 = v1


def cells_for(loss: str) -> list[dict]:
    return [
        dict(
            cell=f"{loss}_W0_midN", src=f"loss_{loss}_g0", panel="F", family="none",
            gamma=0.0, n=100_000, bias="none", seeds=SEEDS_F,
            lin_tag=f"cookbook_loss_{loss}_g0_none_lin",
            mlp_tags=(f"cookbook_loss_{loss}_g0_none_mlp64",),
            loss=loss,
        ),
        dict(
            cell=f"{loss}_SA_capflip", src=f"loss_{loss}_sa", panel="N", family="softand",
            gamma=2.0, n=100_000, bias="high", seeds=SEEDS_N,
            lin_tag=f"cookbook_loss_{loss}_softand_g2_high_lin",
            mlp_tags=(f"cookbook_loss_{loss}_softand_g2_high_mlp64",),
            loss=loss,
        ),
    ]


def all_jobs(losses=None):
    jobs = []
    for loss in (losses or LOSSES):
        for c in cells_for(loss):
            for s in c["seeds"]:
                jobs.append((c["cell"], int(s), loss))
    return jobs


def resolve_params_loss(ship, cell: dict, seed: int):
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


def one_job(cell_name: str, seed: int, loss: str, args) -> dict:
    # Monkeypatch resolve into a harden-compatible cell by calling harden.one_job
    # after injecting CELL_BY_NAME entry and resolve_params_transfer override.
    cell = next(c for c in cells_for(loss) if c["cell"] == cell_name)
    # Register as W0_midN / SA_capflip twin for SPECS / family, but custom tags.
    base_name = "W0_midN" if cell["panel"] == "F" else "SA_capflip"
    base = dict(v1.CELL_BY_NAME[base_name])
    base.update({
        "cell": cell_name, "src": cell["src"], "panel": cell["panel"],
        "family": cell["family"], "gamma": cell["gamma"], "n": cell["n"],
        "bias": cell["bias"], "seeds": cell["seeds"],
        "lin_tag": cell["lin_tag"], "mlp_tags": cell["mlp_tags"],
    })
    v1.CELL_BY_NAME[cell_name] = base

    orig = harden.resolve_params_transfer

    def _resolve(ship, c, s):
        if c["cell"] == cell_name:
            return resolve_params_loss(ship, cell, s), None
        return orig(ship, c, s)

    harden.resolve_params_transfer = _resolve
    try:
        row = harden.one_job(cell_name, seed, args)
    finally:
        harden.resolve_params_transfer = orig
    row["opc_loss"] = loss
    row["cell"] = cell_name
    return row


def cmd_run(args):
    _load()
    os.chdir(REPO)
    shard_dir = Path(args.shard_dir)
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
    jobs = [j for i, j in enumerate(all_jobs())
            if i % args.num_shards == args.shard and (j[0], j[1]) not in done]
    print(f"shard {args.shard}: {len(jobs)} jobs", flush=True)
    # minimal args namespace for harden.one_job
    class A:
        pass
    ha = A()
    ha.device = args.device
    ha.confirm_size = args.confirm_size
    ha.tau = args.tau
    ha.kappa = args.kappa
    ha.z = args.z
    ha.e_min = args.e_min
    ha.ess_rule = args.ess_rule
    ha.boot_b = args.boot_b
    ha.bce_mult = args.bce_mult
    ha.brier_mult = args.brier_mult
    with out.open("a") as f:
        for cell, seed, loss in jobs:
            row = one_job(cell, seed, loss, ha)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"OK {cell} seed={seed} branch={row.get('branch')} ship={row.get('ship')} "
                  f"reg={row.get('reg_post_pp'):+.3f} t={row.get('t_total_s')}", flush=True)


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
        for r in rows:
            w.writerow(r)
    lines = [
        "# Cookbook OPC-loss confirmatory eval (sndr / ipw)",
        "",
        f"n={len(rows)}. LOCK doctrine; HPO tags `cookbook_loss_{{loss}}_…`.",
        "",
        "| loss | cell | n | mean | q90 | OPC q90 | ships |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    by = defaultdict(list)
    for r in rows:
        by[(r.get("opc_loss"), r["cell"])].append(r)
    for (loss, cell), rs in sorted(by.items()):
        regs = [float(r["reg_post_pp"]) for r in rs]
        opc = [float(r["always_opc_reg"]) for r in rs]
        ships = defaultdict(int)
        for r in rs:
            ships[r["ship"]] += 1
        lines.append(
            f"| {loss} | {cell} | {len(rs)} | {np.mean(regs):+.3f} | {np.quantile(regs, 0.9):+.3f} | "
            f"{np.quantile(opc, 0.9):+.3f} | {dict(ships)} |"
        )
    # pooled per loss
    lines += ["", "## Pooled per loss", "", "| loss | n | mean | q90 | OPC q90 | vs OPC |",
              "|---|---:|---:|---:|---:|---|"]
    for loss in LOSSES:
        rs = [r for r in rows if r.get("opc_loss") == loss]
        if not rs:
            continue
        regs = [float(r["reg_post_pp"]) for r in rs]
        opc = [float(r["always_opc_reg"]) for r in rs]
        q90, oq = float(np.quantile(regs, 0.9)), float(np.quantile(opc, 0.9))
        lines.append(
            f"| {loss} | {len(rs)} | {np.mean(regs):+.3f} | {q90:+.3f} | {oq:+.3f} | "
            f"{'PASS' if q90 < oq else 'FAIL'} |"
        )
    SUMMARY_MD.write_text("\n".join(lines) + "\n")
    print(SUMMARY_MD.read_text())


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run", "summarize"):
        sp = sub.add_parser(name)
        sp.add_argument("--shard-dir", default=str(SHARD_DIR))
        if name == "plan":
            pass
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
        _load()
        print(f"jobs={len(all_jobs())}")
        return
    if args.cmd == "run":
        cmd_run(args)
    else:
        cmd_summarize(args)


if __name__ == "__main__":
    main()
