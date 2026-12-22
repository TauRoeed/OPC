#!/usr/bin/env python3
"""Compare BCE vs Brier (MSE-on-probs) ABSTAIN gates on brier_probe shards."""
from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path("artifacts/full_study/misspec_experiment")
SHARDS = OUT / "logs" / "cookbook_v1_brier_probe_shards"
LONG = OUT / "cookbook_v1_brier_probe_long.csv"
MD = OUT / "cookbook_v1_brier_probe_SUMMARY.md"
SUCCESS = OUT / "COOKBOOK_SUCCESS_CHECKLIST.md"


def q90(xs):
    xs = list(xs)
    return float(np.quantile(xs, 0.9)) if xs else float("nan")


def se(xs):
    xs = np.asarray(list(xs), float)
    return float(xs.std(ddof=1) / math.sqrt(len(xs))) if len(xs) > 1 else float("nan")


def load() -> list[dict]:
    rows, seen = [], set()
    for p in sorted(SHARDS.glob("shard_*.jsonl")):
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["cell"], int(r["seed"]))
            if key in seen:
                continue
            seen.add(key)
            rows.append(r)
    return rows


def main() -> None:
    rows = load()
    if not rows:
        raise SystemExit(f"no rows in {SHARDS}")
    rows.sort(key=lambda r: (r["cell"], int(r["seed"])))
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with LONG.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    ab = [r for r in rows if r["branch"] == "ABSTAIN"]
    agree_bce = sum(1 for r in ab if r["ab_bce_pick"] == r["ab_oracle_pick"])
    agree_br = sum(1 for r in ab if r["ab_brier_pick"] == r["ab_oracle_pick"])
    agree_both = sum(
        1 for r in ab
        if r["ab_bce_pick"] == r["ab_oracle_pick"] and r["ab_brier_pick"] == r["ab_oracle_pick"]
    )
    disagree = [r for r in ab if r["ab_bce_pick"] != r["ab_brier_pick"]]

    def regret_if(ship_key: str) -> list[float]:
        out = []
        for r in rows:
            if r["branch"] == "ABSTAIN":
                ship = r[ship_key]
            else:
                ship = r["ship"]
            out.append(100.0 * (float(r["v_post"]) - float(r[f"{ship}_true"])))
        return out

    reg_bce = regret_if("ab_bce_pick")
    reg_br = regret_if("ab_brier_pick")
    # for non-abstain ab_*_pick may be ""; use ship
    reg_bce, reg_br = [], []
    for r in rows:
        if r["branch"] == "ABSTAIN":
            sb, sbr = r["ab_bce_pick"], r["ab_brier_pick"]
        else:
            sb = sbr = r["ship"]
        reg_bce.append(100.0 * (float(r["v_post"]) - float(r[f"{sb}_true"])))
        reg_br.append(100.0 * (float(r["v_post"]) - float(r[f"{sbr}_true"])))
    opc = [float(r["always_opc_reg"]) for r in rows]

    lines = [
        "# Brier (MSE) vs BCE ABSTAIN gate — probe",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M')} (Asia/Jerusalem). "
        f"Cells {sorted({r['cell'] for r in rows})}, n={len(rows)} "
        f"(original 10 HPO seeds). Same NLL heads; only the proper score changes.",
        "",
        "On binary clicks, **MSE of predicted probabilities = Brier score**. "
        "Null = \(p(1-p)\) for constant predictor \(p=\\bar r_{\\mathrm{SELECT}}\). "
        "Gate mirrors BCE: well-spec → DM; else ship `nll_mlp` iff score < 0.95 · null.",
        "",
        "## Agreement with oracle on ABSTAIN",
        "",
        f"| gate | agree |",
        f"|---|---:|",
        f"| BCE vs \(0.95\\cdot H(p)\) | **{agree_bce}/{len(ab)}** |",
        f"| Brier vs \(0.95\\cdot p(1-p)\) | **{agree_br}/{len(ab)}** |",
        f"| both agree with oracle | {agree_both}/{len(ab)} |",
        f"| BCE≠Brier pick | {len(disagree)}/{len(ab)} |",
        "",
    ]
    if disagree:
        lines += ["### Rows where BCE and Brier disagree", "",
                  "| cell | seed | BCE | Brier | oracle | gap_pp | bce/H | brier/null |",
                  "|---|---:|---|---|---|---:|---:|---:|"]
        for r in disagree:
            p = float(r["select_click_rate"])
            lines.append(
                f"| {r['cell']} | {r['seed']} | {r['ab_bce_pick']} | {r['ab_brier_pick']} | "
                f"{r['ab_oracle_pick']} | {float(r['ab_oracle_gap_pp']):+.2f} | "
                f"{float(r['nll_mlp64_sel_bce'])/float(r['bce_null']):.3f} | "
                f"{float(r['nll_mlp64_sel_brier'])/float(r['brier_null']):.3f} |"
            )
        lines.append("")

    lines += [
        "## Per-cell ABSTAIN agree",
        "",
        "| cell | n_ab | BCE | Brier |",
        "|---|---:|---:|---:|",
    ]
    for cell in sorted({r["cell"] for r in ab}):
        rs = [r for r in ab if r["cell"] == cell]
        lines.append(
            f"| {cell} | {len(rs)} | "
            f"{sum(1 for r in rs if r['ab_bce_pick']==r['ab_oracle_pick'])}/{len(rs)} | "
            f"{sum(1 for r in rs if r['ab_brier_pick']==r['ab_oracle_pick'])}/{len(rs)} |"
        )

    lines += [
        "",
        "## Regret if shipped by each gate",
        "",
        f"| gate | mean±se | q90 | vs OPC q90 ({q90(opc):+.3f}) |",
        "|---|---:|---:|---|",
        f"| BCE | {np.mean(reg_bce):+.3f}±{se(reg_bce):.3f} | {q90(reg_bce):+.3f} | "
        f"{'PASS' if q90(reg_bce)<=q90(opc) else 'FAIL'} |",
        f"| Brier | {np.mean(reg_br):+.3f}±{se(reg_br):.3f} | {q90(reg_br):+.3f} | "
        f"{'PASS' if q90(reg_br)<=q90(opc) else 'FAIL'} |",
        "",
        "## Takeaway",
        "",
        "Brier is the right MSE stand-in **on this binary-click chamber**. "
        "A true continuous-reward MSE head would need a different env + MSE-trained ETO loss "
        "(not in `custom_losses` today). If BCE and Brier agree here, the proper-score template "
        "generalizes across CE vs squared scoring; only the null changes.",
        "",
        f"Long: `{LONG.name}`.",
        "",
    ]
    MD.write_text("\n".join(lines))
    print(MD.read_text())

    # success checklist (static + live numbers from mvp if present)
    mvp = OUT / "cookbook_v1_bce_mvp_SUMMARY.md"
    checklist = f"""# Cookbook LOCK — success checklist

**Date:** {time.strftime('%Y-%m-%d %H:%M')} (Asia/Jerusalem).  
**Target file when green:** `PROTOCOL_LOCKED_offpolicy_cookbook.md`.

## Already green (do not re-burn)

| # | Claim | Evidence |
|---|---|---|
| 1 | Stage-1 `{{DM,OPC}}` + hybrid SNIPS | `cookbook_v1_*` runners |
| 2 | CAPACITY ⇒ `nll_mlp`, **no OPC re-duel** | `cookbook_v1_nocap_opc_*` / harden |
| 3 | ABSTAIN offline A/B via **proper score**, not SNIPS/plug-in | BCE gate; plug-in rejected on SA |
| 4 | Well-spec ABSTAIN → keep DM | W0_smallN / W0_midN |
| 5 | Rate-adjusted null (`0.95·H(p)` / `0.95·p(1-p)`) | harden + brier probe |
| 6 | MVP mean & q90 beat always-OPC (all-panel) | `cookbook_v1_bce_mvp_SUMMARY.md` (n=120) |
| 7 | F4 / SA_capflip ships widened ETO | 28/30 under BCE doctrine |

## Must finish before calling LOCK a success

| # | Item | Why | Suggested run |
|---|---|---|---|
| A | **Held-out mult calibration** | `0.95` fit on this chamber; need a held-out cell or second seed block | Freeze mult on seeds 300–314; validate 315–329 (or vice versa) |
| B | **Second dataset / embedding pack** | Avoid ML-1M-only overfitting of the doctrine | 1 SoftAND-high + 1 well-spec cell on Kuai / alternate emb |
| C | **false-DM ≤15% on residual/N DM-ships** | Protocol hard bar; still watch W0 DM-ships | Report from `cookbook_v1_bce_mvp_long.csv`; if >15%, tighten ABSTAIN or hygiene |
| D | **F-panel q90** | Still can lose to always-OPC on F | Accept as documented caveat **or** add absolute-value stop / ship-margin |
| E | **Proper-score family check** | CE vs Brier (done in probe); continuous MSE only if reward is real-valued | This brier probe + (optional) continuous-reward toy |
| F | **Wire into production runner** | Harden script ≠ LOCKED flowchart in `run_offpolicy_cookbook_trial.py` | Port BCE/Brier ABSTAIN + CAPACITY⇒NLL into v1 trial; re-LOCK bars |
| G | **Paper outline sync** | Outline still may describe old SNIPS capacity ladder | Update `COOKBOOK_PAPER_OUTLINE.tex` Monday path |

## Explicit non-goals (do not block LOCK)

- Full 8-cell × 30-seed HPO redo
- Plug-in \(\\hat q\) A/B
- Blind ABSTAIN→NLL
- mlp256 third rung (optional SoftAND-only follow-up)

## Call it a success when

1. Checklist A–C green (D either pass or explicitly waived in LOCK text),  
2. Brier probe shows CE/Brier gates agree (≥90% on ABSTAIN) **or** documents which proper score is LOCKED,  
3. `PROTOCOL_LOCKED_offpolicy_cookbook.md` written with the exact ship rule + pass bars from the n=120 MVP table.

Live MVP pointer: `{mvp if mvp.exists() else 'missing'}`.  
Brier probe: `{MD.name}` (agree BCE {agree_bce}/{len(ab)}, Brier {agree_br}/{len(ab)}).
"""
    SUCCESS.write_text(checklist)
    print("--- wrote", SUCCESS)


if __name__ == "__main__":
    main()
