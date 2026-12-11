# Paper A — Audit results (γ=0, bias=none, seeds 320–329)

Arms: SGD-NLL, OPC (DR), DM. N ∈ {6.25k, 25k, 100k}.

| N | OPC−NLL | OPC−DM | DM−NLL |
|---|---|---|---|
| 6.25k | **+9.57** [+8.43,+10.70] | **+0.83** [+0.47,+1.20] | **+8.73** [+7.69,+9.77] |
| 25k | **+6.26** [+5.41,+7.12] | **−0.27** [−0.38,−0.16] | **+6.53** [+5.67,+7.40] |
| 100k | **+1.54** [+1.00,+2.07] | **−0.66** [−0.83,−0.49] | **+2.20** [+1.80,+2.60] |

**Verdict:** Audit thesis **confirmed**. Almost all of the small-N OPC−NLL gap is DM−NLL (converged \(\hat q\)/ETO vs under-budgeted SGD-NLL). OPC−DM is small at 6.25k and **negative** at 25k/100k (DM wins). SoftAND-geometry remains NO-GO; γ=0 “DR win” is not DR-specific.
