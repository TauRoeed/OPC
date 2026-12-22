#!/usr/bin/env python3
"""Dump all key experimental results to stdout."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda x: f"{x:.3f}")

ROOT = Path("artifacts/full_study")
ME = Path("artifacts/full_study/misspec_experiment")


def load_summary(tag: str) -> pd.DataFrame | None:
    p = ROOT / f"run_{tag}" / "all_summary_metrics.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df = df[df.method.notna() & (df.method.astype(str) != "")]
    if "seed" in df.columns:
        df = df.drop_duplicates(["method", "seed"], keep="last")
    return df


def did_table(tag0, tag1, methods=None, metric="policy_rewards_greedy"):
    d0, d1 = load_summary(tag0), load_summary(tag1)
    if d0 is None or d1 is None:
        return None, None, f"missing {tag0 if d0 is None else tag1}"
    if methods is None:
        methods = sorted(set(d0.method) & set(d1.method))
    rows = []
    for m in methods:
        if m not in set(d0.method) or m not in set(d1.method):
            continue
        a = d0[d0.method == m].set_index("seed")[metric]
        b = d1[d1.method == m].set_index("seed")[metric]
        common = sorted(set(a.index) & set(b.index))
        if not common:
            continue
        did = 100 * (b.loc[common] - a.loc[common])
        rows.append(
            dict(
                method=m,
                n=len(common),
                ctr0=100 * float(a.loc[common].mean()),
                ctr1=100 * float(b.loc[common].mean()),
                DiD=float(did.mean()),
                DiD_sd=float(did.std(ddof=1)) if len(common) > 1 else 0.0,
                pos=f"{int((did > 0).sum())}/{len(common)}",
            )
        )
    contrasts = []
    for name, ma, mb in [
        ("OPC-NLL", "opc", "nll"),
        ("H-NLL", "hybrid_seq_f0.5", "nll"),
        ("H-OPC", "hybrid_seq_f0.5", "opc"),
    ]:
        if ma not in set(d0.method) or mb not in set(d0.method):
            continue
        if ma not in set(d1.method) or mb not in set(d1.method):
            continue
        a0 = d0[d0.method == ma].set_index("seed")[metric]
        b0 = d0[d0.method == mb].set_index("seed")[metric]
        a1 = d1[d1.method == ma].set_index("seed")[metric]
        b1 = d1[d1.method == mb].set_index("seed")[metric]
        common = sorted(set(a0.index) & set(b0.index) & set(a1.index) & set(b1.index))
        if not common:
            continue
        g0 = 100 * (a0.loc[common] - b0.loc[common])
        g1 = 100 * (a1.loc[common] - b1.loc[common])
        delta = g1 - g0
        contrasts.append(
            dict(
                contrast=name,
                n=len(common),
                D_at_g0=float(g0.mean()),
                D_at_g1=float(g1.mean()),
                DiD=float(delta.mean()),
                DiD_sd=float(delta.std(ddof=1)) if len(common) > 1 else 0.0,
                pos=f"{int((delta > 0).sum())}/{len(common)}",
            )
        )
    return pd.DataFrame(rows), pd.DataFrame(contrasts), None


def section(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def show_pair(title, t0, t1, methods=None):
    section(title)
    print(f"tags: {t0}  →  {t1}")
    tab, con, err = did_table(t0, t1, methods)
    if err:
        print(err)
        return
    print(tab.to_string(index=False))
    if con is not None and len(con):
        print("-- contrasts (D = V(A)-V(B); DiD = D(γ1)-D(γ0)) --")
        print(con.to_string(index=False))


def main():
    # ---- Learner DiD tables ----
    show_pair(
        "1. Phase-1 R* ml (identifying)",
        "nlres_p1_rstar_g0",
        "nlres_p1_rstar_g0.5",
        ["opc", "nll", "nll_dr", "dm"],
    )
    show_pair(
        "2. Hybrid H1 R* ml (f*=0.5)",
        "nlres_h1_rstar_g0",
        "nlres_h1_rstar_g0.5",
        ["opc", "nll", "nll_dr", "hybrid_seq_f0.5"],
    )
    show_pair(
        "3. Hybrid H1 SoftAND ml γ: 0 → 0.5",
        "nlres_h1_softand_g0",
        "nlres_h1_softand_g0.5",
        ["opc", "nll", "nll_dr", "hybrid_seq_f0.5"],
    )
    show_pair(
        "4. Hybrid H1 SoftAND ml γ: 0 → 100",
        "nlres_h1_softand_g0",
        "nlres_h1_softand_g100",
        ["opc", "nll", "nll_dr", "hybrid_seq_f0.5"],
    )

    # gamma100 phase1 family runs
    for fam in ["rstar", "softand", "softthresh", "nc1", "pl"]:
        t1 = f"nlres_p1_{fam}_g100"
        t0 = f"nlres_p1_{fam}_g0"
        if not (ROOT / f"run_{t1}" / "all_summary_metrics.csv").exists():
            # softand/softthresh may use different tags
            alt = list(ROOT.glob(f"run_nlres_*{fam}*g100*/all_summary_metrics.csv"))
            if not alt:
                continue
            t1 = alt[0].parent.name.replace("run_", "")
            t0_cands = list(ROOT.glob(f"run_nlres_*{fam}*g0/all_summary_metrics.csv"))
            t0 = t0_cands[0].parent.name.replace("run_", "") if t0_cands else "nlres_p1_rstar_g0"
        elif not (ROOT / f"run_{t0}" / "all_summary_metrics.csv").exists():
            t0 = "nlres_p1_rstar_g0"
        show_pair(f"5. γ=100 family={fam}", t0, t1, ["opc", "nll"])

    show_pair(
        "6. Multi-ds anime R* γ: 0 → 0.6",
        "nlres_p1_anime_rstar_g0",
        "nlres_p1_anime_rstar_g0.6",
        ["opc", "nll", "nll_dr", "hybrid_seq_f0.5"],
    )
    show_pair(
        "7. Multi-ds myket R* γ: 0 → 0.5",
        "nlres_p1_myket_rstar_g0",
        "nlres_p1_myket_rstar_g0.5",
        ["opc", "nll", "nll_dr", "hybrid_seq_f0.5"],
    )

    show_pair(
        "8. Phase-2 OPC-mlp64",
        "nlres_p2_rstar_g0_mlp64",
        "nlres_p2_rstar_g0.5_mlp64",
    )
    show_pair(
        "9. Blobcls opc/nll (10 seeds after B2)",
        "nlres_blobcls_rstar_g0",
        "nlres_blobcls_rstar_g0.5",
        ["opc", "nll"],
    )
    show_pair(
        "10. Phase-2b B1 blobcls hybrid",
        "nlres_p2b_blobcls_hyb_rstar_g0",
        "nlres_p2b_blobcls_hyb_rstar_g0.5",
        ["opc", "nll", "hybrid_seq_f0.5"],
    )

    # absolute levels Phase-2
    section("11. Phase-2 absolute levels (greedy CTR %)")
    for label, tag0, tag1 in [
        ("mlp64", "nlres_p2_rstar_g0_mlp64", "nlres_p2_rstar_g0.5_mlp64"),
        ("refs", "nlres_p2_rstar_g0_refs", "nlres_p2_rstar_g0.5_refs"),
    ]:
        print(f"\n-- {label} --")
        for g, tag in [(0.0, tag0), (0.5, tag1)]:
            df = load_summary(tag)
            if df is None:
                print(f"γ={g}: missing {tag}")
                continue
            s = 100 * df.groupby("method")["policy_rewards_greedy"].agg(["mean", "count"])
            # fix: agg then scale mean only
            gstat = df.groupby("method")["policy_rewards_greedy"].agg(["mean", "count"])
            gstat["mean_pct"] = 100 * gstat["mean"]
            print(f"γ={g}")
            print(gstat[["mean_pct", "count"]].sort_values("mean_pct", ascending=False).to_string())

    # oracles
    section("12. Oracle R* metrics (Phase-0a / multi-ds)")
    ora_path = ME / "multids_vs_ml" / "oracle_by_gamma.csv"
    if ora_path.exists():
        ora = pd.read_csv(ora_path)
        key = ora[ora.gamma.isin([0.25, 0.5, 0.6, 1.0])].copy()
        cols = [
            "dataset",
            "gamma",
            "ddp_mean",
            "ddp_min",
            "flip",
            "drift_max",
            "base_ESS",
            "base_ddp_pt",
            "V_val",
            "V_lik",
            "V_logger",
        ]
        print(key[cols].sort_values(["dataset", "gamma"]).to_string(index=False))
    else:
        print("missing", ora_path)

    section("13. Multi-ds gate decisions")
    gpath = ME / "phase0a_multids" / "phase0a_gates_by_dataset.json"
    if gpath.exists():
        g = json.loads(gpath.read_text())
        print("passers:", g.get("passers"))
        print("gamma_star_by_ds:", json.dumps(g.get("gamma_star_by_ds"), indent=2))
    else:
        print("missing gates json")

    section("14. Absolute-spread probe decision")
    p = ME / "phase0a_abspread" / "probe_decision.json"
    if p.exists():
        print(json.dumps(json.loads(p.read_text()), indent=2))
    # fractional vs absolute compact from analyze log if present
    dec = ME / "logs" / "abspread_decision.txt"
    if dec.exists():
        print("\n" + dec.read_text()[-2500:])

    section("15. Tier-0 BLOB selection-swap (ΔV pt = DR-select − NLL-select)")
    bp = ME / "phase2b_tier0" / "blob_selection_swap.csv"
    if bp.exists():
        b = pd.read_csv(bp).dropna(subset=["delta_pt"])
        print(b.groupby("gamma")["delta_pt"].agg(["mean", "std", "count"]).to_string())
        print("\nper-seed:")
        print(b[["gamma", "seed", "V_by_nll", "V_by_dr", "delta_pt"]].sort_values(["gamma", "seed"]).to_string(index=False))

    section("16. Tier-0 CausE oracle ceiling (best trial − NLL-selected), gap_pt")
    cp = ME / "phase2b_tier0" / "cause_oracle_ceiling.csv"
    if cp.exists():
        c = pd.read_csv(cp)
        if len(c):
            print(c.groupby(["gamma", "head"])["gap_pt"].agg(["mean", "std", "count"]).to_string())

    section("17. Catalog geometry vs ml")
    cat = ME / "multids_vs_ml" / "catalog_geometry.csv"
    if cat.exists():
        print(pd.read_csv(cat).to_string(index=False))

    print("\n(done)")


if __name__ == "__main__":
    main()
