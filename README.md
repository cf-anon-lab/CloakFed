# CloakFed

CloakFed is a conditional cloaking mechanism for **observable control-plane statistics** in cloud–edge collaborative federated learning with missing modalities.

This repository contains the **core implementation** of:
- Output-side cloaking operators: bucket-id remapping, ProxyCloak (quantize + deterministic dither), and CountCloak (noisy counts with a conservation correction).
- CondLeak-style evaluation utilities for two empirical leakage proxies:
  - **P1**: conditional inference from per-bucket observable statistics.
  - **P2**: cross-round linkability of per-bucket observable statistics.

Supplementary tables referenced by the paper (Table S1–S4) are under `supplementary/`.

## Install

```bash
pip install -e .
```

Optional (for one-to-one assignment attacker in P2 evaluation):

```bash
pip install -e ".[hungarian]"
```

## Minimal Usage

```python
import pandas as pd

from cloakfed import (
    CondLeakSplit,
    ProxyScales,
    count_cloak_vector,
    evaluate_condleak,
    proxy_cloak_vector,
)

# Example: apply cloaking to one round of bucket-level observables
bucket_id_outs = [1, 2, 3]
n_raw = [10, 5, 0]
s_raw = [0.8, 0.4, 0.0]
u_raw = [1.2, 0.7, 0.0]

scales = ProxyScales(s_scale=1.0, u_scale=2.0)
s_tilde = proxy_cloak_vector(
    s_raw,
    scale=scales.s_scale,
    levels=32,
    seed=0,
    round_index_1based=1,
    bucket_id_outs=bucket_id_outs,
    column="s_bar_b",
    salt=123,
)
u_tilde = proxy_cloak_vector(
    u_raw,
    scale=scales.u_scale,
    levels=32,
    seed=0,
    round_index_1based=1,
    bucket_id_outs=bucket_id_outs,
    column="u_bar_b",
    salt=123,
)
n_tilde = count_cloak_vector(
    bucket_id_outs=bucket_id_outs,
    counts=n_raw,
    sigma=1.0,
    seed=0,
    round_index_1based=1,
    salt=123,
)

# Example: evaluate CondLeak metrics from a DataFrame of observables
df = pd.DataFrame(
    {
        "round": [1, 1, 1, 2, 2, 2],
        "bucket_id_out": [1, 2, 3, 1, 2, 3],
        "n_b": [10, 5, 0, 9, 6, 0],
        "s_bar_b": [0.8, 0.4, 0.0, 0.7, 0.5, 0.0],
        "u_bar_b": [1.2, 0.7, 0.0, 1.0, 0.8, 0.0],
    }
)

client_types = {i: ("I" if i % 3 == 0 else "T" if i % 3 == 1 else "IT") for i in range(100)}

res = evaluate_condleak(
    observables=df,
    feature_columns=["n_b", "s_bar_b", "u_bar_b"],
    num_buckets=3,
    seed=0,
    total_clients=100,
    clients_per_round=20,
    rounds=2,
    client_types=client_types,
    split=CondLeakSplit(train_rounds_inclusive=(1, 1), test_rounds_inclusive=(2, 2)),
    remap_bucket_ids=False,
)
print(res["p1_auc_ovr_macro"], res["p2_recall_at_1"])
```

## Notes

- The evaluation utilities assume bucket-level observables; they do not operate on per-client telemetry.
- For anonymity during review, consider releasing a fixed snapshot (release/tag/commit) referenced by the paper.
