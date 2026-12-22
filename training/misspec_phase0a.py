"""Phase-0a oracle sweep for the locked misspec protocol (PROTOCOL_LOCKED.md §2).

Builds residual worlds (no learners), fits affine_bilinear value + likelihood oracles,
and evaluates gates G1–G5. Writes CSV + gate summary under --out.

Example:
  python -m training.misspec_phase0a \\
    --datasets ml --seeds 200 201 202 --bias-configs none high \\
    --gammas 0 0.5 1 2 --kinds rstar nc1 pl \\
    --out artifacts/full_study/misspec_experiment/phase0a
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
from training.oracle_repair import _git_commit, logger_values
from training.run_full_study import build_condition_world
from utils.policies import Policy
from utils.representation_bias import add_world_arguments, resolve_bias_configs, world_options_from_args
from utils.residual_env import format_residual_spec, parse_residual_spec
from utils.seeding import derive_seed, enable_determinism, seed_everything
from utils.simulation_utils import calc_ESS, create_simulation_data_from_policy


def _flip_rate(env0, env_g, *, n_users: int = 2000, seed: int = 0,
               candidate_idx: np.ndarray | None = None) -> float:
    """Fraction of users whose argmax_a q* changes vs gamma=0 (optionally on C(u) only)."""
    rng = np.random.default_rng(derive_seed(seed, "phase0a", "flip"))
    users = rng.choice(int(env_g.emb_x.shape[0]), size=min(n_users, env_g.emb_x.shape[0]), replace=False)
    n_a = int(env_g.emb_a.shape[0])
    flips = 0
    for s in range(0, len(users), 128):
        u = users[s:s + 128]
        q0 = env0.reward_prob_block(u, 0, n_a)
        q1 = env_g.reward_prob_block(u, 0, n_a)
        if candidate_idx is None:
            a0, a1 = q0.argmax(axis=1), q1.argmax(axis=1)
        else:
            from utils.candidate_sets import masked_row_argmax
            c = np.asarray(candidate_idx[u], dtype=np.int64)
            a0, a1 = masked_row_argmax(q0, c), masked_row_argmax(q1, c)
        flips += int(np.sum(a0 != a1))
    return flips / len(users)


def _logger_ess(dataset: dict, *, n_samples: int = 100_000, seed: int = 0) -> float:
    """ESS of 1/pscore on logged rows (frozen-T invariant when propensities match)."""
    pol = Policy(
        n_users=dataset["n_users"], n_items=dataset["n_actions"],
        user_emb=dataset["our_x"], item_emb=dataset["our_a"],
        emb_dim=dataset["emb_dim"], temperature=dataset["policy_temperature"],
        rng=np.random.default_rng(derive_seed(seed, "phase0a", "ess_policy")),
        candidate_idx=dataset.get("candidate_idx"),
    )
    data = create_simulation_data_from_policy(
        dataset, pol, n_samples=n_samples, random_state=int(derive_seed(seed, "phase0a", "ess_data")),
    )
    w = 1.0 / np.maximum(np.asarray(data["pscore"], dtype=np.float64), 1e-12)
    return float(calc_ESS(w))


def _build(ds, emb_dir, bias, ctr, seed, world_options, gamma, kind, spec):
    opts = dict(world_options)
    opts["residual_gamma"] = float(gamma)
    opts["residual_kind"] = str(kind) if float(gamma) != 0.0 else "none"
    opts["residual_spec"] = spec if isinstance(spec, str) else ",".join(f"{k}={v}" for k, v in spec.items())
    seed_everything(seed)
    dataset, params, levels, label = build_condition_world(
        ds, Path(emb_dir), bias, ctr, seed, world_options=opts,
    )
    return dataset, params, levels, label


def evaluate_world(dataset, *, steps, fit_users, batch_users, seed, classes=("affine_bilinear",)):
    from utils.simulation_utils import ensure_exact_env_q_cache

    # Default EXACT_Q_CACHE_MAX_CELLS=25M fits ml (~21M) but not kuairec/kuairand/myket/anime.
    # Materializing once is far cheaper than repeated residual reward_prob during oracle fit.
    # Cap ~1e9 cells (~4GB float32) — anime is ~0.8B pairs.
    ensure_exact_env_q_cache(dataset, max_cells=1_000_000_000)
    lv = logger_values(dataset)
    rows = class_oracles(
        dataset, classes=list(classes), objectives=("value", "likelihood"),
        steps=steps, fit_users=fit_users, batch_users=batch_users, seed=seed,
    )
    by = {(r["class"], r["objective"]): r for r in rows}
    v_val = float(by[("affine_bilinear", "value")]["greedy"])
    v_lik = float(by[("affine_bilinear", "likelihood")]["greedy"])
    return {
        "V_logger": float(lv["greedy"]),
        "V_ceiling": float(lv["ceiling"]),
        "V_logger_softmax": float(lv["value"]),
        "V_val": v_val,
        "V_lik": v_lik,
        "delta_proj": v_val - v_lik,
        "headroom_val": v_val - float(lv["greedy"]),
        "oracle_rows": rows,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--datasets", nargs="+", default=["ml"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[200, 201, 202])
    ap.add_argument("--ctr", type=float, default=0.05)
    ap.add_argument("--gammas", nargs="+", type=float, default=[0.0, 0.5, 1.0, 2.0])
    ap.add_argument("--kinds", nargs="+", default=["rstar", "nc1", "pl"],
                    choices=["rstar", "rsquare", "nc1", "pl"])
    ap.add_argument("--emb-dir", default="BPR/embeddings")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--fit-users", type=int, default=20_000)
    ap.add_argument("--batch-users", type=int, default=2048)
    ap.add_argument("--skip-ess", action="store_true")
    ap.add_argument("--ess-samples", type=int, default=100_000)
    ap.add_argument("--candidate-topk", type=int, default=None,
                    help="Restrict greedy/softmax/flip/ESS to per-user top-K clean-score items "
                         "(PROTOCOL_DRAFT_topk_candidates.md). Default: full catalog.")
    ap.add_argument("--catalog-amp-mode", default=None,
                    choices=["none", "sqrt_na", "log_na", "sqrt_pairs", "na_025"],
                    help="C3 catalog-aware φ amp after unit-sd (PROTOCOL_DRAFT_catalog_amp.md). "
                         "Overrides residual-spec catalog_amp_mode when set.")
    ap.add_argument("--catalog-amp-ref-nA", type=int, default=None,
                    help="Reference nA for catalog amp (default 3533 = ml).")
    ap.add_argument("--catalog-amp-ref-nU", type=int, default=None,
                    help="Reference nU for sqrt_pairs mode (default 6038 = ml).")
    ap.add_argument("--phi-norm", default=None, choices=["catalog", "support_topk"],
                    help="C2 φ normalization (PROTOCOL_DRAFT_support_norm.md). "
                         "support_topk: unit-sd on clean top-K pairs after catalog unit-sd.")
    ap.add_argument("--support-k", type=int, default=None,
                    help="K for phi_norm=support_topk (default 1766).")
    add_world_arguments(ap, bias_default=("none", "high"))
    args = ap.parse_args(argv)
    enable_determinism(True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base_opts = world_options_from_args(args)
    # strip residual CLI defaults from base; we set them per cell
    base_opts.pop("residual_gamma", None)
    base_opts.pop("residual_kind", None)
    spec = parse_residual_spec(base_opts.pop("residual_spec", args.residual_spec))
    if args.catalog_amp_mode is not None:
        spec["catalog_amp_mode"] = str(args.catalog_amp_mode)
    if args.catalog_amp_ref_nA is not None:
        spec["catalog_amp_ref_nA"] = int(args.catalog_amp_ref_nA)
    if args.catalog_amp_ref_nU is not None:
        spec["catalog_amp_ref_nU"] = int(args.catalog_amp_ref_nU)
    if args.phi_norm is not None:
        spec["phi_norm"] = str(args.phi_norm)
    if args.support_k is not None:
        spec["support_k"] = int(args.support_k)
    # re-validate after CLI merges
    spec = parse_residual_spec(spec)
    spec_str = format_residual_spec(spec, kind="rstar")
    cand_k = None if args.candidate_topk is None else int(args.candidate_topk)

    def _maybe_attach(ds):
        if cand_k is None:
            return ds
        from utils.candidate_sets import attach_topk_candidates
        return attach_topk_candidates(ds, cand_k, source="clean")

    settings = dict(
        datasets=args.datasets, seeds=args.seeds, gammas=args.gammas, kinds=args.kinds,
        bias_configs=list(resolve_bias_configs(args.bias_configs)), ctr=args.ctr,
        residual_spec=spec, residual_spec_str=spec_str, steps=args.steps, fit_users=args.fit_users,
        world_options=base_opts, commit=_git_commit(), protocol="misspec-DR-v1-phase0a",
        candidate_topk=cand_k,
        catalog_amp_mode=spec.get("catalog_amp_mode", "none"),
        catalog_amp_ref_nA=spec.get("catalog_amp_ref_nA", 3533),
        catalog_amp_ref_nU=spec.get("catalog_amp_ref_nU", 6038),
        phi_norm=spec.get("phi_norm", "catalog"),
        support_k=spec.get("support_k", 1766),
    )
    (out / "phase0a_settings.json").write_text(json.dumps(settings, indent=2, default=str))

    rows_path = out / "phase0a_oracles.csv"
    done = set()
    if rows_path.exists():
        prev = pd.read_csv(rows_path)
        done = set(zip(prev["dataset"], prev["bias"], prev["seed"], prev["kind"], prev["gamma"]))

    # gamma=0 baseline worlds cached per (ds, bias, seed)
    baselines = {}
    records = []

    for seed in args.seeds:
        for ds in args.datasets:
            for bias in resolve_bias_configs(args.bias_configs):
                # always need gamma=0 baseline for flip rate / logger drift
                bkey = (ds, bias, seed)
                if bkey not in baselines:
                    t0 = time.time()
                    ds0, _, _, label0 = _build(ds, args.emb_dir, bias, args.ctr, seed, base_opts, 0.0, "none", spec_str)
                    ds0 = _maybe_attach(ds0)
                    if (ds, bias, seed, "none", 0.0) not in done:
                        print(f"[phase0a] baseline {ds} {bias} seed={seed} topk={cand_k}", flush=True)
                        metrics = evaluate_world(ds0, steps=args.steps, fit_users=args.fit_users,
                                                 batch_users=args.batch_users, seed=seed)
                        ess = None if args.skip_ess else _logger_ess(ds0, n_samples=args.ess_samples, seed=seed)
                        rec = dict(
                            dataset=ds, bias=bias, bias_label=label0, seed=seed, kind="none", gamma=0.0,
                            residual_spec=spec_str, candidate_topk=cand_k,
                            flip_rate=0.0,
                            T_log=float(ds0["policy_temperature"]),
                            T_log_0=float(ds0["policy_temperature"]),
                            logging_ctr=float(ds0["world"]["logging_ctr"]),
                            logger_greedy_ctr=float(ds0["world"]["logger_greedy_ctr"]),
                            reference_ctr=float(ds0["world"]["reference_ctr"]),
                            best_item_ctr=float(ds0["world"]["best_item_ctr"]),
                            ESS=ess,
                            logger_ctr_drift_pt=0.0,
                            world_seconds=time.time() - t0,
                            commit=settings["commit"],
                            **{k: metrics[k] for k in ("V_logger", "V_ceiling", "V_logger_softmax",
                                                       "V_val", "V_lik", "delta_proj", "headroom_val")},
                        )
                        pd.DataFrame([rec]).to_csv(rows_path, mode="a", header=not rows_path.exists(), index=False)
                        records.append(rec)
                        print(json.dumps({k: rec[k] for k in ("dataset", "bias", "seed", "kind", "gamma",
                                                              "V_logger", "V_val", "V_lik", "delta_proj")},
                                         default=float), flush=True)
                    baselines[bkey] = ds0
                else:
                    ds0 = baselines[bkey]

                for gamma in args.gammas:
                    if float(gamma) == 0.0:
                        continue
                    for kind in args.kinds:
                        key = (ds, bias, seed, kind, float(gamma))
                        if key in done:
                            continue
                        t0 = time.time()
                        print(f"[phase0a] {ds} {bias} seed={seed} kind={kind} gamma={gamma}", flush=True)
                        dsg, _, _, label = _build(ds, args.emb_dir, bias, args.ctr, seed, base_opts,
                                                  gamma, kind, spec_str)
                        # reuse baseline C(u) so the candidate set is frozen across γ
                        if cand_k is not None and ds0.get("candidate_idx") is not None:
                            dsg["candidate_idx"] = ds0["candidate_idx"]
                            dsg["candidate_k"] = ds0["candidate_k"]
                            dsg["candidate_source"] = ds0["candidate_source"]
                        else:
                            dsg = _maybe_attach(dsg)
                        metrics = evaluate_world(dsg, steps=args.steps, fit_users=args.fit_users,
                                                 batch_users=args.batch_users, seed=seed)
                        flip = _flip_rate(ds0["env"], dsg["env"], seed=seed,
                                         candidate_idx=ds0.get("candidate_idx"))
                        ess = None if args.skip_ess else _logger_ess(dsg, n_samples=args.ess_samples, seed=seed)
                        v_logger_0 = float(logger_values(ds0)["greedy"])
                        rec = dict(
                            dataset=ds, bias=bias, bias_label=label, seed=seed, kind=kind, gamma=float(gamma),
                            residual_spec=spec_str, candidate_topk=cand_k,
                            flip_rate=float(flip),
                            T_log=float(dsg["policy_temperature"]),
                            T_log_0=float(ds0["policy_temperature"]),
                            logging_ctr=float(dsg["world"]["logging_ctr"]),
                            logger_greedy_ctr=float(dsg["world"]["logger_greedy_ctr"]),
                            reference_ctr=float(dsg["world"]["reference_ctr"]),
                            best_item_ctr=float(dsg["world"]["best_item_ctr"]),
                            ESS=ess,
                            logger_ctr_drift_pt=100.0 * (metrics["V_logger"] - v_logger_0),
                            world_seconds=time.time() - t0,
                            commit=settings["commit"],
                            **{k: metrics[k] for k in ("V_logger", "V_ceiling", "V_logger_softmax",
                                                       "V_val", "V_lik", "delta_proj", "headroom_val")},
                        )
                        pd.DataFrame([rec]).to_csv(rows_path, mode="a", header=not rows_path.exists(), index=False)
                        records.append(rec)
                        print(json.dumps({k: rec[k] for k in ("dataset", "bias", "seed", "kind", "gamma",
                                                              "flip_rate", "V_logger", "V_val", "V_lik",
                                                              "delta_proj", "headroom_val")}, default=float),
                              flush=True)
                        del dsg
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                # free baseline after its gammas (keep T_log / env for flip — already done)
                del baselines[bkey]
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    df = pd.read_csv(rows_path)
    gates = _evaluate_gates(df)
    (out / "phase0a_gates.json").write_text(json.dumps(gates, indent=2, default=str))
    print(json.dumps(gates, indent=2, default=str), flush=True)


def _evaluate_gates(df: pd.DataFrame) -> dict:
    """G1–G5 from PROTOCOL_LOCKED §2 (per kind, preferring feature cell none)."""
    df = df.copy()
    df["delta_proj_pt"] = 100.0 * df["delta_proj"]
    df["headroom_val_pt"] = 100.0 * df["headroom_val"]
    out = {"protocol": "misspec-DR-v1", "by_kind_bias": {}, "recommendation": None}
    recommendations = []
    for kind in sorted(set(df["kind"]) - {"none"}):
        for bias in sorted(df["bias"].unique()):
            sub = df[(df["kind"] == kind) & (df["bias"] == bias)]
            base = df[(df["kind"] == "none") & (df["bias"] == bias) & (df["gamma"] == 0.0)]
            if sub.empty or base.empty:
                continue
            # pick gamma* = smallest gamma meeting G2 on all calib seeds & datasets in the table
            gammas = sorted(g for g in sub["gamma"].unique() if g > 0)
            pick = None
            detail = []
            for g in gammas:
                cell = sub[sub["gamma"] == g]
                merged = cell.merge(base, on=["dataset", "seed"], suffixes=("", "_0"))
                if merged.empty:
                    continue
                ddp = merged["delta_proj_pt"] - 100.0 * merged["delta_proj_0"]
                g1 = bool((merged["flip_rate"] >= 0.20).all())
                g2 = bool((ddp >= 2.5).all())
                g3 = bool((merged["headroom_val_pt"] >= 9.0).all())
                # G4: |V_logger - V_logger0| <= 1 pt; ESS ±20% if present
                logger_drift = 100.0 * (merged["V_logger"] - merged["V_logger_0"]).abs()
                g4_logger = bool((logger_drift <= 1.0).all())
                if "ESS" in merged.columns and merged["ESS"].notna().all() and "ESS_0" in merged.columns:
                    ratio = merged["ESS"] / merged["ESS_0"].replace(0, np.nan)
                    g4_ess = bool(((ratio - 1.0).abs() <= 0.20).all())
                else:
                    g4_ess = None
                g4 = g4_logger and (g4_ess is not False)
                row = dict(gamma=float(g), G1_flip=g1, G2_delta_proj=g2, G3_headroom=g3,
                           G4_logger=g4_logger, G4_ess=g4_ess, G4=g4,
                           mean_ddp=float(ddp.mean()), min_ddp=float(ddp.min()),
                           mean_flip=float(merged["flip_rate"].mean()),
                           mean_headroom=float(merged["headroom_val_pt"].mean()),
                           mean_logger_drift_pt=float(logger_drift.mean()),
                           n=int(len(merged)))
                detail.append(row)
                if pick is None and g1 and g2 and g3 and g4:
                    pick = float(g)
            entry = dict(kind=kind, bias=bias, gamma_star=pick, gammas=detail,
                         pass_G1_G4=pick is not None)
            out["by_kind_bias"][f"{kind}|{bias}"] = entry
            if entry["pass_G1_G4"] and kind == "rstar":
                recommendations.append(entry)
    # G5: at each rstar recommendation's gamma*, NC1 |ΔΔ_proj| <= 0.5 on the same bias cell
    for e in recommendations:
        g_star = e["gamma_star"]
        bias = e["bias"]
        nc1 = df[(df["kind"] == "nc1") & (df["bias"] == bias) & (df["gamma"] == g_star)]
        base = df[(df["kind"] == "none") & (df["bias"] == bias) & (df["gamma"] == 0.0)]
        if nc1.empty or base.empty:
            e["G5_nc1"] = None
            e["pass_gates"] = False
            continue
        merged = nc1.merge(base, on=["dataset", "seed"], suffixes=("", "_0"))
        ddp = 100.0 * (merged["delta_proj"] - merged["delta_proj_0"])
        e["G5_nc1"] = bool((ddp.abs() <= 0.5).all())
        e["G5_nc1_mean_ddp"] = float(ddp.mean())
        e["pass_gates"] = bool(e["G5_nc1"])
        out["by_kind_bias"][f"nc1|{bias}"]["G5_at_rstar_gamma"] = {
            "gamma": g_star, "pass": e["G5_nc1"], "mean_ddp": float(ddp.mean()),
            "max_abs_ddp": float(ddp.abs().max()),
        }
    rec = None
    for e in recommendations:
        if e.get("pass_gates") and e["bias"] == "none":
            rec = e
            break
    if rec is None:
        for e in recommendations:
            if e.get("pass_gates"):
                rec = e
                break
    out["recommendation"] = rec
    out["abort"] = rec is None
    return out


if __name__ == "__main__":
    main()
