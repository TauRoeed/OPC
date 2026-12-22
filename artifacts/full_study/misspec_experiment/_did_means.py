import numpy as np
import pandas as pd
from pathlib import Path

root = Path("artifacts/full_study")


def load_run(tag):
    rows = []
    run = root / f"run_{tag}"
    if not run.exists():
        return pd.DataFrame()
    for sm in run.glob("dataset=*/summary_metrics.csv"):
        seed = int(sm.parent.name.split("seed=")[1].split("__")[0])
        df = pd.read_csv(sm)
        for method, g in df.groupby("method", sort=False):
            r = g.iloc[-1]
            rows.append(
                dict(
                    tag=tag,
                    method=str(method),
                    seed=seed,
                    greedy=float(r["policy_rewards_greedy"]),
                    logger=float(r["logger_greedy"]) if "logger_greedy" in r.index else np.nan,
                )
            )
    return pd.DataFrame(rows)


def show(tag, label):
    df = load_run(tag)
    print(f"\n=== {label}  [{tag}] ===")
    if df.empty:
        print("  missing")
        return
    for m, s in df.groupby("method")["greedy"]:
        print(f"  {m:22s}  {100 * s.mean():5.2f}%  (sd {100 * s.std(ddof=1):4.2f}, n={len(s)})")
    if df["logger"].notna().any():
        lg = df.groupby("seed")["logger"].first()
        print(f"  {'logger_greedy':22s}  {100 * lg.mean():5.2f}%")


for g, tag in [
    (0, "nlres_p1_rstar_g0"),
    (0.25, "nlres_p1_rstar_g0.25"),
    (0.5, "nlres_p1_rstar_g0.5"),
]:
    show(tag, f"Phase1 γ={g}")

show("nlres_p1_nc1_g0.5", "NC1 γ=0.5")

for g in ["0", "0.25", "0.5"]:
    show(f"nlres_p2_rstar_g{g}_mlp64", f"Phase2 mlp γ={g}")
    show(f"nlres_p2_rstar_g{g}_refs", f"Phase2 refs γ={g}")

for g, tag in [(0, "nlres_p3_lgs95_rstar_g0"), (0.5, "nlres_p3_lgs95_rstar_g0.5")]:
    show(tag, f"Phase3 lgs95 γ={g}")

for g, tag in [(0, "nlres_p2sens_harm_g0"), (0.5, "nlres_p2sens_harm_g0.5")]:
    show(tag, f"Sens harmonic γ={g}")
show("nlres_p2sens_ips_g0.5", "Sens IPS γ=0.5")

print("\n=== saved reports ===")
for p in [
    "artifacts/full_study/misspec_experiment/phase1_did/did_report.txt",
    "artifacts/full_study/misspec_experiment/phase1_nc1_did/did_report.txt",
    "artifacts/full_study/misspec_experiment/phase2/phase2_report.txt",
    "artifacts/full_study/misspec_experiment/phase3_lgs95/did_report.txt",
    "artifacts/full_study/misspec_experiment/phase2_sens/sens_report.txt",
]:
    print(f"\n--- {p} ---")
    print(Path(p).read_text())
