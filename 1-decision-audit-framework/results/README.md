# Results — Decision-Audit Framework

This file is the only source for the numbers quoted elsewhere in this
repository; if a figure is not here with a run date, it is not cited.

| File | Data | Reportable |
|---|---|---|
| [`latest-real.json`](latest-real.json) | Statlog German Credit Data (UCI ML Repository), 1000 cases | **yes** |
| [`latest.json`](latest.json) | labelled synthetic data (`is_synthetic: true`), for tests | no |

## Measured result

Run `2026-09-06T23:58:26+00:00` · policy `credit-approval-de@1.0` · 111 approve / 889 decline

| Check | Result |
|---|---|
| Hash chain intact over all decisions | true (1000 decisions) |
| Replay to the same action | 1000 of 1000 |
| Single-field edit (`installment_rate`) detected | true, at index 3 |
| Chain intact after restoring the field | true |
| Decisions changed by policy 1.0 → 2.0 | 15 (0.015) |
| Shapley attribution, case GC-0378 | exact (120 orderings), efficiency residual 0.0 |

## What this does *not* establish

- **Credit-scoring accuracy.** The policy is authored, not fitted to this data; outcome lift 1.035.
- **Income-based features.** `income_k` and `dti` were dropped: the dataset records no income figure.
