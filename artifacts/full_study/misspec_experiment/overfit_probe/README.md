# NLL tiny-batch overfit (capacity rule of thumb)

**Question.** Can logged NLL even overfit a small sample? If not, misspec/capacity DiDs are confounded with a broken train path.

| | |
|--|--|
| Library | `training/nll_overfit_sanity.py` |
| Pytest | `tests/test_nll_tiny_batch_overfit.py` |
| CLI gate | `python .../probe_nll_overfit.py --tiny-batch` |
| Protocol | `PROTOCOL_DRAFT_capacity.md` § Pre-flight |

**Pass.** Every class under test (`linear`, `mlp64`, `mlp256`) drives train NLL \< ½ \(H(\bar y)\) on 64 synthetic labels.

**Study-DGP curves** (optional): same probe without `--tiny-batch` — on ML residual worlds, linear often floors near \(H(\bar y)\) while MLP can open train≪val on small \(n\).
