"""Phase-0a oracle sweep for latent-alt residuals (PROTOCOL_APPROVAL_latent_alt.md).

Eligible lock candidates: softand (c=1,gate_s=0.25); softthresh tau in {1,1.5,2}.
Also runs pl (G6 foil) and nc1 (G5) with norm=v2. Cosine is not in the lock grid.

Example:
  python -m training.misspec_phase0a_latent \\
    --datasets ml --seeds 200 201 202 --bias-configs none high \\
    --gammas 0.25 0.5 1 2 \\
    --out artifacts/full_study/misspec_experiment/phase0a_latent
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from training.class_oracles import class_oracles
from training.misspec_phase0a import _flip_rate, _logger_ess, evaluate_world
from training.oracle_repair import _git_commit, logger_values
from training.run_full_study import build_condition_world
from utils.representation_bias import add_world_arguments, resolve_bias_configs, world_options_from_args
from utils.residual_env import format_residual_spec
from utils.seeding import enable_determinism, seed_everything

# Lex order among lock-eligible candidates (bias handled separately).
CANDIDATE_ORDER = (
    ("softand", {"c": 1.0, "gate_s": 0.25}),
    ("softthresh", {"tau": 1.0, "s_th": 0.25}),
    ("softthresh", {"tau": 1.5, "s_th": 0.25}),
    ("softthresh", {"tau": 2.0, "s_th": 0.25}),
)


def _spec_for(kind: str, knobs: dict) -> str:
    base = {"m": 4, "proj_tag": "default", "norm": "v2", "nc1_amp": 0.5, **knobs}
    return format_residual_spec(base, kind=kind)


def _cell_id(kind: str, knobs: dict) -> str:
    if kind == "softand":
        return "softand_c1"
    if kind == "softthresh":
        return f"softthresh_tau{knobs['tau']:g}"
    return kind


# Fixed column order so appends never drift (baseline vs γ>0).
ORACLE_COLUMNS = (
    "dataset", "bias", "bias_label", "seed", "cell", "kind", "gamma", "residual_spec",
    "flip_rate", "T_log", "logging_ctr", "logger_greedy_ctr", "reference_ctr", "best_item_ctr",
    "ESS", "B_pre_unit", "B_raw", "retained_var", "logger_ctr_drift_pt",
    "V_logger", "V_ceiling", "V_logger_softmax", "V_val", "V_lik", "delta_proj", "headroom_val",
    "world_seconds", "commit",
)


def _append_row(path: Path, rec: dict) -> None:
    row = {k: rec.get(k) for k in ORACLE_COLUMNS}
    pd.DataFrame([row], columns=list(ORACLE_COLUMNS)).to_csv(
        path, mode="a", header=not path.exists(), index=False,
    )


def _build(ds, emb_dir, bias, ctr, seed, world_options, gamma, kind, spec_str):
    opts = dict(world_options)
    opts["residual_gamma"] = float(gamma)
    opts["residual_kind"] = str(kind) if float(gamma) != 0.0 else "none"
    opts["residual_spec"] = spec_str
    seed_everything(seed)
    return build_condition_world(ds, Path(emb_dir), bias, ctr, seed, world_options=opts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--datasets", nargs="+", default=["ml"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[200, 201, 202])
    ap.add_argument("--ctr", type=float, default=0.05)
    ap.add_argument("--gammas", nargs="+", type=float, default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--emb-dir", default="BPR/embeddings")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--fit-users", type=int, default=20_000)
    ap.add_argument("--batch-users", type=int, default=2048)
    ap.add_argument("--skip-ess", action="store_true")
    ap.add_argument("--ess-samples", type=int, default=100_000)
    ap.add_argument("--include-cosine", action="store_true",
                    help="Log cosine as exploratory (never eligible for lock).")
    ap.add_argument("--only-kinds", nargs="+", default=None,
                    help="If set, only run these kinds (e.g. nc1). Still evaluates gates on full CSV.")
    add_world_arguments(ap, bias_default=("none", "high"))
    args = ap.parse_args(argv)
    enable_determinism(True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    base_opts = world_options_from_args(args)
    base_opts.pop("residual_gamma", None)
    base_opts.pop("residual_kind", None)
    base_opts.pop("residual_spec", None)

    cells = list(CANDIDATE_ORDER)
    cells += [("pl", {}), ("nc1", {})]
    if args.include_cosine:
        cells.append(("cosine", {}))
    if args.only_kinds:
        keep = {str(k).lower() for k in args.only_kinds}
        cells = [(k, kn) for k, kn in cells if k in keep]
        if not cells:
            raise SystemExit(f"--only-kinds {args.only_kinds} matched no cells")

    settings = dict(
        protocol="misspec-latent-alt-v1.0-phase0a",
        datasets=args.datasets, seeds=args.seeds, gammas=args.gammas,
        bias_configs=list(resolve_bias_configs(args.bias_configs)), ctr=args.ctr,
        cells=[(_cell_id(k, kn), k, kn) for k, kn in cells],
        steps=args.steps, fit_users=args.fit_users,
        world_options=base_opts, commit=_git_commit(),
    )
    (out / "phase0a_settings.json").write_text(json.dumps(settings, indent=2, default=str))

    rows_path = out / "phase0a_oracles.csv"
    done = set()
    if rows_path.exists():
        prev = pd.read_csv(rows_path)
        done = set(zip(
            prev["dataset"], prev["bias"], prev["seed"], prev["cell"], prev["gamma"].astype(float),
        ))

    baselines = {}
    for seed in args.seeds:
        for ds in args.datasets:
            for bias in resolve_bias_configs(args.bias_configs):
                bkey = (ds, bias, seed)
                if bkey not in baselines:
                    t0 = time.time()
                    # gamma=0 baseline: kind-independent; use softand default spec string for bookkeeping
                    spec0 = _spec_for("softand", {"c": 1.0, "gate_s": 0.25})
                    ds0, _, _, label0 = _build(
                        ds, args.emb_dir, bias, args.ctr, seed, base_opts, 0.0, "none", spec0,
                    )
                    base_key = (ds, bias, seed, "none", 0.0)
                    if base_key not in done:
                        print(f"[phase0a_latent] baseline {ds} {bias} seed={seed}", flush=True)
                        metrics = evaluate_world(
                            ds0, steps=args.steps, fit_users=args.fit_users,
                            batch_users=args.batch_users, seed=seed,
                        )
                        ess = None if args.skip_ess else _logger_ess(ds0, n_samples=args.ess_samples, seed=seed)
                        rec = dict(
                            dataset=ds, bias=bias, bias_label=label0, seed=seed,
                            cell="none", kind="none", gamma=0.0, residual_spec=spec0,
                            flip_rate=0.0,
                            T_log=float(ds0["policy_temperature"]),
                            logging_ctr=float(ds0["world"]["logging_ctr"]),
                            logger_greedy_ctr=float(ds0["world"]["logger_greedy_ctr"]),
                            reference_ctr=float(ds0["world"]["reference_ctr"]),
                            best_item_ctr=float(ds0["world"]["best_item_ctr"]),
                            ESS=ess,
                            B_pre_unit=None, B_raw=None, retained_var=None,
                            logger_ctr_drift_pt=0.0,
                            world_seconds=time.time() - t0, commit=settings["commit"],
                            **{k: metrics[k] for k in (
                                "V_logger", "V_ceiling", "V_logger_softmax",
                                "V_val", "V_lik", "delta_proj", "headroom_val",
                            )},
                        )
                        _append_row(rows_path, rec)
                        print(json.dumps({k: rec[k] for k in (
                            "dataset", "bias", "seed", "cell", "gamma", "delta_proj",
                        )}, default=float), flush=True)
                    baselines[bkey] = ds0
                ds0 = baselines[bkey]

                for gamma in args.gammas:
                    if float(gamma) == 0.0:
                        continue
                    for kind, knobs in cells:
                        cell = _cell_id(kind, knobs)
                        key = (ds, bias, seed, cell, float(gamma))
                        if key in done:
                            continue
                        spec_str = _spec_for(kind, knobs)
                        t0 = time.time()
                        print(
                            f"[phase0a_latent] {ds} {bias} seed={seed} {cell} gamma={gamma}",
                            flush=True,
                        )
                        dsg, _, _, label = _build(
                            ds, args.emb_dir, bias, args.ctr, seed, base_opts,
                            gamma, kind, spec_str,
                        )
                        metrics = evaluate_world(
                            dsg, steps=args.steps, fit_users=args.fit_users,
                            batch_users=args.batch_users, seed=seed,
                        )
                        flip = _flip_rate(ds0["env"], dsg["env"], seed=seed)
                        ess = None if args.skip_ess else _logger_ess(
                            dsg, n_samples=args.ess_samples, seed=seed,
                        )
                        diag = getattr(dsg["env"], "diagnostics", {}) or {}
                        v_logger_0 = float(logger_values(ds0)["greedy"])
                        rec = dict(
                            dataset=ds, bias=bias, bias_label=label, seed=seed,
                            cell=cell, kind=kind, gamma=float(gamma), residual_spec=spec_str,
                            flip_rate=float(flip),
                            T_log=float(dsg["policy_temperature"]),
                            logging_ctr=float(dsg["world"]["logging_ctr"]),
                            logger_greedy_ctr=float(dsg["world"]["logger_greedy_ctr"]),
                            reference_ctr=float(dsg["world"]["reference_ctr"]),
                            best_item_ctr=float(dsg["world"]["best_item_ctr"]),
                            ESS=ess,
                            B_pre_unit=diag.get("B_pre_unit"),
                            B_raw=diag.get("B_raw"),
                            retained_var=diag.get("retained_var"),
                            logger_ctr_drift_pt=100.0 * (metrics["V_logger"] - v_logger_0),
                            world_seconds=time.time() - t0, commit=settings["commit"],
                            **{k: metrics[k] for k in (
                                "V_logger", "V_ceiling", "V_logger_softmax",
                                "V_val", "V_lik", "delta_proj", "headroom_val",
                            )},
                        )
                        _append_row(rows_path, rec)
                        print(json.dumps({k: rec[k] for k in (
                            "dataset", "bias", "seed", "cell", "gamma", "flip_rate",
                            "delta_proj", "headroom_val", "B_pre_unit", "retained_var",
                        )}, default=float), flush=True)
                        del dsg
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                del baselines[bkey]
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    df = pd.read_csv(rows_path)
    gates = evaluate_gates_latent(df)
    (out / "phase0a_gates.json").write_text(json.dumps(gates, indent=2, default=str))
    print(json.dumps(gates, indent=2, default=str), flush=True)


def evaluate_gates_latent(df: pd.DataFrame) -> dict:
    """G0–G6 + lexicographic lock recommendation."""
    df = df.copy()
    df["delta_proj_pt"] = 100.0 * df["delta_proj"]
    df["headroom_val_pt"] = 100.0 * df["headroom_val"]
    out = {"protocol": "misspec-latent-alt-v1.0", "by_cell_bias": {}, "recommendation": None}

    lock_cells = [_cell_id(k, kn) for k, kn in CANDIDATE_ORDER]
    bias_order = ["none", "high", "combined-high"]
    # normalize bias labels: resolve_bias_configs may emit 'high' for combined-high recipes
    biases = list(df["bias"].unique())

    def _ddp(cell_df, base_df):
        merged = cell_df.merge(base_df, on=["dataset", "seed"], suffixes=("", "_0"))
        return merged, 100.0 * (merged["delta_proj"] - merged["delta_proj_0"])

    candidates = []
    for bias in biases:
        base = df[(df["kind"] == "none") & (df["bias"] == bias) & (df["gamma"] == 0.0)]
        pl = df[(df["kind"] == "pl") & (df["bias"] == bias)]
        nc1 = df[(df["kind"] == "nc1") & (df["bias"] == bias)]
        for kind, knobs in CANDIDATE_ORDER:
            cell = _cell_id(kind, knobs)
            sub = df[(df["cell"] == cell) & (df["bias"] == bias)]
            if sub.empty or base.empty:
                continue
            gammas = sorted(g for g in sub["gamma"].unique() if g > 0)
            detail = []
            pick = None
            for g in gammas:
                cell_g = sub[sub["gamma"] == g]
                merged, ddp = _ddp(cell_g, base)
                if merged.empty:
                    continue
                # G0
                b_ok = bool(merged["B_pre_unit"].fillna(1.0).le(0.05).all()) if "B_pre_unit" in merged else False
                r_ok = bool(merged["retained_var"].fillna(0.0).ge(0.10).all()) if "retained_var" in merged else False
                g0 = b_ok and r_ok
                g1 = bool((merged["flip_rate"] >= 0.20).all())
                g2 = bool((ddp >= 2.5).all())
                g3 = bool((merged["headroom_val_pt"] >= 9.0).all())
                logger_drift = 100.0 * (merged["V_logger"] - merged["V_logger_0"]).abs()
                g4_logger = bool((logger_drift <= 1.0).all())
                if "ESS" in merged.columns and merged["ESS"].notna().all() and "ESS_0" in merged.columns:
                    ratio = merged["ESS"] / merged["ESS_0"].replace(0, np.nan)
                    g4_ess = bool(((ratio - 1.0).abs() <= 0.20).all())
                else:
                    g4_ess = None
                g4 = g4_logger and (g4_ess is not False)

                # G6 vs PL at same gamma
                pl_g = pl[pl["gamma"] == g]
                g6 = None
                g6_mean = g6_min = None
                if not pl_g.empty:
                    m_pl, ddp_pl = _ddp(pl_g, base)
                    m_f = merged[["dataset", "seed"]].copy()
                    m_f["ddp_f"] = ddp.values
                    m_p = m_pl[["dataset", "seed"]].copy()
                    m_p["ddp_pl"] = ddp_pl.values
                    both = m_f.merge(m_p, on=["dataset", "seed"])
                    d = both["ddp_f"] - both["ddp_pl"]
                    g6_mean = float(d.mean())
                    g6_min = float(d.min())
                    g6 = bool(g6_mean >= 1.5 and g6_min > 0.0)

                # G5 NC1 at this gamma (checked at lock time too)
                g5 = None
                if not nc1.empty:
                    nc1_g = nc1[nc1["gamma"] == g]
                    if not nc1_g.empty:
                        _, ddp_n = _ddp(nc1_g, base)
                        g5 = bool((ddp_n.abs() <= 0.5).all())

                row = dict(
                    gamma=float(g), G0=g0, G0a_B=b_ok, G0b_retained=r_ok,
                    G1_flip=g1, G2_delta_proj=g2, G3_headroom=g3, G4=g4,
                    G4_logger=g4_logger, G4_ess=g4_ess, G5_nc1=g5, G6=g6,
                    G6_mean=g6_mean, G6_min=g6_min,
                    mean_ddp=float(ddp.mean()), min_ddp=float(ddp.min()),
                    mean_flip=float(merged["flip_rate"].mean()),
                    mean_headroom=float(merged["headroom_val_pt"].mean()),
                    n=int(len(merged)),
                )
                detail.append(row)
                ok = g0 and g1 and g2 and g3 and g4 and (g5 is True) and (g6 is True)
                if pick is None and ok:
                    pick = float(g)

            entry = dict(
                cell=cell, kind=kind, knobs=knobs, bias=bias,
                gamma_star=pick, gammas=detail, pass_gates=pick is not None,
            )
            out["by_cell_bias"][f"{cell}|{bias}"] = entry
            if entry["pass_gates"]:
                candidates.append(entry)

    # Lexicographic: bias none ≻ high/combined-high; then CANDIDATE_ORDER; then smallest γ*
    def _bias_rank(b):
        b = str(b)
        if b == "none":
            return 0
        return 1

    def _cell_rank(cell):
        try:
            return lock_cells.index(cell)
        except ValueError:
            return 999

    candidates.sort(key=lambda e: (_bias_rank(e["bias"]), _cell_rank(e["cell"]), e["gamma_star"]))
    out["recommendation"] = candidates[0] if candidates else None
    out["abort"] = out["recommendation"] is None
    return out


if __name__ == "__main__":
    main()
