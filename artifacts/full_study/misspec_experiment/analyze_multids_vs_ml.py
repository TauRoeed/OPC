#!/usr/bin/env python3
"""Why multi-ds DiD is near-null vs ml: catalog / oracle / learner contrast."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("artifacts/full_study/misspec_experiment/multids_vs_ml")
EMB = Path("BPR/embeddings")


def catalog_stats() -> pd.DataFrame:
    rows = []
    for ds in ["ml", "kuairec", "kuairand", "myket", "anime"]:
        U = np.load(EMB / f"{ds}_user_factors.npy")
        A = np.load(EMB / f"{ds}_item_factors.npy")
        # score concentration on a user sample
        rng = np.random.default_rng(0)
        users = rng.choice(U.shape[0], size=min(500, U.shape[0]), replace=False)
        S = U[users] @ A.T  # (n, nA)
        # top-k mass of softmax at T=1 relative to argmax gap
        logits = S - S.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        top1 = p.max(axis=1).mean()
        top10 = np.sort(p, axis=1)[:, -10:].sum(axis=1).mean()
        top50 = np.sort(p, axis=1)[:, -50:].sum(axis=1).mean()
        # gap best vs 2nd / sd
        part = np.partition(S, -2, axis=1)
        gap = (part[:, -1] - part[:, -2]).mean()
        sd = S.std(axis=1).mean()
        rows.append(
            dict(
                dataset=ds,
                nU=int(U.shape[0]),
                nA=int(A.shape[0]),
                pairs_M=U.shape[0] * A.shape[0] / 1e6,
                score_sd=float(sd),
                best_2nd_gap=float(gap),
                gap_over_sd=float(gap / max(sd, 1e-12)),
                softT1_top1=float(top1),
                softT1_top10=float(top10),
                softT1_top50=float(top50),
            )
        )
    return pd.DataFrame(rows)


def oracle_table() -> pd.DataFrame:
    frames = []
    ml = Path("artifacts/full_study/misspec_experiment/phase0a/phase0a_oracles.csv")
    if ml.exists():
        d = pd.read_csv(ml)
        d = d[d.bias == "high"]
        frames.append(d)
    md = Path("artifacts/full_study/misspec_experiment/phase0a_multids/phase0a_oracles_merged.csv")
    if md.exists():
        frames.append(pd.read_csv(md))
    df = pd.concat(frames, ignore_index=True)
    rows = []
    for ds, sub in df.groupby("dataset"):
        base = sub[(sub.kind == "none") & (sub.gamma == 0)].set_index("seed")
        for g, gdf in sub[sub.kind == "rstar"].groupby("gamma"):
            m = gdf.set_index("seed")
            seeds = sorted(set(m.index) & set(base.index))
            ddp = 100 * (m.loc[seeds, "delta_proj"] - base.loc[seeds, "delta_proj"])
            drift = 100 * (m.loc[seeds, "V_logger"] - base.loc[seeds, "V_logger"]).abs()
            rows.append(
                dict(
                    dataset=ds,
                    gamma=float(g),
                    base_ddp_pt=100 * float(base.loc[seeds, "delta_proj"].mean()),
                    base_head_pt=100 * float(base.loc[seeds, "headroom_val"].mean()),
                    base_ESS=float(base.loc[seeds, "ESS"].mean()),
                    T_log=float(base.loc[seeds, "T_log"].mean()),
                    flip=float(m.loc[seeds, "flip_rate"].mean()),
                    ddp_min=float(ddp.min()),
                    ddp_mean=float(ddp.mean()),
                    drift_max=float(drift.max()),
                    V_val=100 * float(m.loc[seeds, "V_val"].mean()),
                    V_lik=100 * float(m.loc[seeds, "V_lik"].mean()),
                    V_logger=100 * float(m.loc[seeds, "V_logger"].mean()),
                )
            )
    return pd.DataFrame(rows)


def learner_did() -> pd.DataFrame:
    """Compare Phase-1 DiD across datasets."""
    specs = [
        ("ml", "nlres_p1_rstar_g0", "nlres_p1_rstar_g0.5", 0.5),
        ("ml_h1", "nlres_h1_rstar_g0", "nlres_h1_rstar_g0.5", 0.5),
        ("anime", "nlres_p1_anime_rstar_g0", "nlres_p1_anime_rstar_g0.6", 0.6),
        ("myket", "nlres_p1_myket_rstar_g0", "nlres_p1_myket_rstar_g0.5", 0.5),
    ]
    rows = []
    for ds, t0, t1, gstar in specs:
        p0 = Path(f"artifacts/full_study/run_{t0}/all_summary_metrics.csv")
        p1 = Path(f"artifacts/full_study/run_{t1}/all_summary_metrics.csv")
        if not p0.exists() or not p1.exists():
            continue
        d0 = pd.read_csv(p0)
        d1 = pd.read_csv(p1)
        d0 = d0[d0.method.notna()]
        d1 = d1[d1.method.notna()]
        for m in ("opc", "nll", "nll_dr", "hybrid_seq_f0.5"):
            a = d0[d0.method == m].set_index("seed")["policy_rewards_greedy"]
            b = d1[d1.method == m].set_index("seed")["policy_rewards_greedy"]
            common = sorted(set(a.index) & set(b.index))
            if not common:
                continue
            did = 100 * (b.loc[common] - a.loc[common])
            rows.append(
                dict(
                    dataset=ds,
                    gamma_star=gstar,
                    method=m,
                    n=len(common),
                    ctr0_pct=100 * float(a.loc[common].mean()),
                    ctr1_pct=100 * float(b.loc[common].mean()),
                    DiD_mean=float(did.mean()),
                    DiD_std=float(did.std(ddof=1)) if len(common) > 1 else 0.0,
                    DiD_pos=int((did > 0).sum()),
                )
            )
        # OPC - NLL DiD contrast
        for label, m_a, m_b in (("OPC-NLL", "opc", "nll"), ("H-NLL", "hybrid_seq_f0.5", "nll")):
            a0 = d0[d0.method == m_a].set_index("seed")["policy_rewards_greedy"]
            b0 = d0[d0.method == m_b].set_index("seed")["policy_rewards_greedy"]
            a1 = d1[d1.method == m_a].set_index("seed")["policy_rewards_greedy"]
            b1 = d1[d1.method == m_b].set_index("seed")["policy_rewards_greedy"]
            common = sorted(set(a0.index) & set(b0.index) & set(a1.index) & set(b1.index))
            if not common:
                continue
            delta = (100 * (a1.loc[common] - a0.loc[common])) - (100 * (b1.loc[common] - b0.loc[common]))
            rows.append(
                dict(
                    dataset=ds,
                    gamma_star=gstar,
                    method=label,
                    n=len(common),
                    ctr0_pct=np.nan,
                    ctr1_pct=np.nan,
                    DiD_mean=float(delta.mean()),
                    DiD_std=float(delta.std(ddof=1)) if len(common) > 1 else 0.0,
                    DiD_pos=int((delta > 0).sum()),
                )
            )
    return pd.DataFrame(rows)


def level_gap_vs_oracle() -> pd.DataFrame:
    """How far learners sit below V_val oracle at γ*."""
    # oracle V_val from phase0a; learner from phase1
    ora = oracle_table()
    did = learner_did()
    rows = []
    mapping = {
        "ml": ("ml", 0.5, "nlres_p1_rstar_g0.5"),
        "ml_h1": ("ml", 0.5, "nlres_h1_rstar_g0.5"),
        "anime": ("anime", 0.6, "nlres_p1_anime_rstar_g0.6"),
        "myket": ("myket", 0.5, "nlres_p1_myket_rstar_g0.5"),
    }
    for ds_label, (ds, g, tag) in mapping.items():
        o = ora[(ora.dataset == ds) & (np.isclose(ora.gamma, g))]
        if o.empty:
            continue
        p = Path(f"artifacts/full_study/run_{tag}/all_summary_metrics.csv")
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df = df[df.method.notna()]
        for m in ("opc", "nll", "hybrid_seq_f0.5"):
            sub = df[df.method == m]
            if sub.empty:
                continue
            rows.append(
                dict(
                    dataset=ds_label,
                    gamma=g,
                    method=m,
                    V_val_oracle_pct=float(o.V_val.iloc[0]),
                    V_lik_oracle_pct=float(o.V_lik.iloc[0]),
                    V_logger_pct=float(o.V_logger.iloc[0]),
                    learner_pct=100 * float(sub.policy_rewards_greedy.mean()),
                    gap_to_Vval=float(o.V_val.iloc[0]) - 100 * float(sub.policy_rewards_greedy.mean()),
                    gap_to_Vlik=float(o.V_lik.iloc[0]) - 100 * float(sub.policy_rewards_greedy.mean()),
                    ddp_mean=float(o.ddp_mean.iloc[0]),
                )
            )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cat = catalog_stats()
    ora = oracle_table()
    did = learner_did()
    gap = level_gap_vs_oracle()
    cat.to_csv(OUT / "catalog_geometry.csv", index=False)
    ora.to_csv(OUT / "oracle_by_gamma.csv", index=False)
    did.to_csv(OUT / "learner_did.csv", index=False)
    gap.to_csv(OUT / "learner_vs_oracle_gap.csv", index=False)

    print("=== CATALOG / SCORE CONCENTRATION ===")
    print(cat.to_string(index=False))
    print("\n=== ORACLE AT KEY γ ===")
    key = ora[ora.gamma.isin([0.5, 0.6])]
    print(key.to_string(index=False))
    print("\n=== LEARNER DiD ===")
    print(did.to_string(index=False))
    print("\n=== LEARNER vs ORACLE GAP AT γ* ===")
    print(gap.to_string(index=False))

    # hypotheses ranking
    hyp = {
        "H1_weak_projectable_gap": "ddp_mean at γ* much smaller than ml → less room for DR vs NLL",
        "H2_level_ceiling": "learners already near V_lik; residual gain mostly outside linear class",
        "H3_catalog_dilution": "softT1_topK lower / larger nA → identifying signal diluted",
        "H4_ESS_logging": "pathological ESS (kuairec) or different T_log changes IPW variance",
        "H5_gamma_mismatch": "anime γ*=0.6 not matched to ml's identifying regime",
    }
    notes = []
    ml_ddp = ora[(ora.dataset == "ml") & np.isclose(ora.gamma, 0.5)]
    for ds in ("anime", "myket"):
        g = 0.6 if ds == "anime" else 0.5
        row = ora[(ora.dataset == ds) & np.isclose(ora.gamma, g)]
        if row.empty or ml_ddp.empty:
            continue
        notes.append(
            f"{ds}: ddp_mean={row.ddp_mean.iloc[0]:.2f} vs ml={ml_ddp.ddp_mean.iloc[0]:.2f}; "
            f"base_ddp={row.base_ddp_pt.iloc[0]:.2f} vs ml={ml_ddp.base_ddp_pt.iloc[0]:.2f}"
        )
    summary = {"hypotheses": hyp, "notes": notes}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nNotes:")
    for n in notes:
        print(" -", n)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
