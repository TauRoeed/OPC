#!/usr/bin/env python3
"""Novelty bet-1 prep: oracle B=ΔΔ_proj ladder under bias=none, all families on v2.

Writes:
  artifacts/full_study/misspec_experiment/novelty_oracle_ladder.csv
  .../novelty_oracle_ladder.md  (calibration table + suggested matched-γ pairs)

Uses training.class_oracles affine_bilinear likelihood/value greedy CTR.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from training.class_oracles import class_oracles
from utils.representation_bias import WorldConfig, build_world

OUT = Path("artifacts/full_study/misspec_experiment")
EMB = Path("BPR/embeddings")

FAMILIES = [
    # kind, spec, gammas to sweep
    ("none", "s=1,m=4,psi=tanh", [0.0]),
    ("rstar", "s=1,m=4,psi=tanh,proj_tag=default,norm=v2", [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]),
    ("softand", "m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2", [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]),
    ("softthresh", "m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2", [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]),
    ("pl", "m=4,proj_tag=default,norm=v2", [0.0, 0.5, 1.0, 2.0]),
    ("nc1", "m=4,proj_tag=default,norm=v2,nc1_amp=0.5", [0.0, 0.5, 1.0, 2.0]),
]


def one_cell(seed: int, bias: str, kind: str, spec: str, gamma: float, device: str, steps: int):
    X = np.load(EMB / "ml_user_factors.npy")
    A = np.load(EMB / "ml_item_factors.npy")
    ib = np.load(EMB / "ml_item_bias.npy")
    rk = "none" if float(gamma) <= 0 and kind != "none" else kind
    # keep kind for γ=0 residual bookkeeping when measuring B(0); class_oracles still see γ=0 world
    if float(gamma) <= 0.0:
        rk = "none"
        g = 0.0
    else:
        g = float(gamma)
        rk = kind
    w = build_world(
        X, A, bias, seed=int(seed), config=WorldConfig(), item_bias=ib,
        residual_gamma=g, residual_kind=rk, residual_spec=spec,
    )
    co = class_oracles(
        w, classes=("affine_bilinear",), objectives=("likelihood", "value"),
        steps=int(steps), fit_users=min(20000, int(w["n_users"])), seed=int(seed), device=device,
    )
    by = {(r["class"], r["objective"]): r for r in co}
    lik = by[("affine_bilinear", "likelihood")]
    val = by[("affine_bilinear", "value")]
    B = float(val["greedy"]) - float(lik["greedy"])
    return dict(
        seed=int(seed), bias=bias, kind=kind, spec=spec, gamma=float(gamma),
        residual_kind_used=rk, V_lik=float(lik["greedy"]), V_val=float(val["greedy"]),
        B=B, lik_flat=bool(lik["flat"]), val_flat=bool(val["flat"]),
        steps=int(steps),
    )


def main():
    import argparse
    from collections import defaultdict

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[300, 301, 302])
    ap.add_argument("--bias", default="none")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--kinds", nargs="+", default=None, help="Subset of family kinds (default: all)")
    ap.add_argument("--out-suffix", default="", help="Append to csv/md basename for parallel shards")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    families = FAMILIES
    if args.kinds:
        want = set(args.kinds)
        families = [f for f in FAMILIES if f[0] in want]
        if not families:
            raise SystemExit(f"no families match --kinds {args.kinds}")
    suffix = args.out_suffix or ("_" + "_".join(args.kinds) if args.kinds else "")
    csv_path = OUT / f"novelty_oracle_ladder{suffix}.csv"
    fieldnames = [
        "seed", "bias", "kind", "spec", "gamma", "residual_kind_used",
        "V_lik", "V_val", "B", "lik_flat", "val_flat", "steps",
    ]
    done = set()
    rows = []
    if csv_path.exists():
        with csv_path.open() as f:
            for r in csv.DictReader(f):
                rows.append(r)
                done.add((int(r["seed"]), r["kind"], float(r["gamma"])))
        print(f"resume {csv_path}: {len(done)} cells", flush=True)
    for seed in args.seeds:
        for kind, spec, gammas in families:
            for g in gammas:
                key = (int(seed), kind, float(g))
                if key in done:
                    print(f"skip seed={seed} kind={kind} γ={g}", flush=True)
                    continue
                print(f"seed={seed} bias={args.bias} kind={kind} γ={g}", flush=True)
                row = one_cell(seed, args.bias, kind, spec, g, args.device, args.steps)
                rows.append(row)
                done.add(key)
                print(
                    f"  B={100*row['B']:.2f}pt lik={100*row['V_lik']:.2f} val={100*row['V_val']:.2f}",
                    flush=True,
                )
                with csv_path.open("w", newline="") as f:
                    wri = csv.DictWriter(f, fieldnames=fieldnames)
                    wri.writeheader()
                    for r in rows:
                        wri.writerow({k: r[k] for k in fieldnames})
    if not rows:
        raise SystemExit("no rows written")
    # Suggest SoftAND γ=0.5 B match for other families (best-effort on this shard)
    by = defaultdict(list)
    for r in rows:
        kind, g = r["kind"], float(r["gamma"])
        if kind == "none" or g <= 0:
            continue
        by[(kind, g)].append(float(r["B"]))
    means = {k: float(np.mean(v)) for k, v in by.items()}
    sa05 = means.get(("softand", 0.5))
    md = ["# Novelty oracle ladder (bias=none)", "", f"Wrote `{csv_path}`.", ""]
    if sa05 is not None:
        md.append(f"SoftAND γ=0.5 mean B = **{100*sa05:.2f}** pt. Closest other (γ):")
        for kind in ("rstar", "softthresh", "pl", "nc1"):
            cands = [(g, means[(kind, g)]) for (k, g) in means if k == kind]
            if not cands:
                continue
            g_star, b_star = min(cands, key=lambda t: abs(t[1] - sa05))
            md.append(f"- {kind}: γ={g_star} → B={100*b_star:.2f} pt (Δ={100*(b_star-sa05):+.2f})")
    md.append("")
    md.append("| kind | γ | mean B (pt) |")
    md.append("|---|---:|---:|")
    for (kind, g), b in sorted(means.items()):
        md.append(f"| {kind} | {g} | {100*b:.2f} |")
    (OUT / f"novelty_oracle_ladder{suffix}.md").write_text("\n".join(md) + "\n")
    (OUT / f"novelty_oracle_ladder{suffix}_settings.json").write_text(
        json.dumps(
            {"seeds": args.seeds, "bias": args.bias, "steps": args.steps, "kinds": args.kinds, "families": families},
            indent=2,
        )
    )
    print(f"wrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()
