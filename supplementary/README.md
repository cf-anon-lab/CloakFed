# Supplementary Material

This directory hosts supplementary tables referenced by the paper as **Table S1–S4**.

All tables are provided as CSV for transparency and easy reuse.

## Tables

- `tables/tableS1_delta_p2_ci.csv`
  - Bootstrap 95% confidence intervals for the **macro-average** improvement of ΔP2 (relative to the best privacy baseline per dataset), plus per-dataset CIs.
- `tables/tableS2_p2_hungarian.csv`
  - P2 under a stronger cross-round linkage attacker based on **global one-to-one assignment** (Hungarian algorithm), compared against the best privacy baseline per dataset.
- `tables/tableS3_countcloak_fidelity.csv`
  - Fidelity statistics of CountCloak under the conservation constraint (per-round total count preserved).
- `tables/tableS4_p1_fewshot_labels.csv`
  - P1 under limited bucket-label availability (few-shot labels per class).

## Notes

- Dataset identifiers follow the training/evaluation artifacts (e.g., `COCO2017_mm`).
- For stable citation during review, reference a fixed repository snapshot (release/tag/commit hash).

