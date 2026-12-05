# Results — Optimization Under Uncertainty

This file is the only source for the numbers quoted elsewhere in this
repository; if a figure is not here with a run date, it is not cited.

| File | Data | Reportable |
|---|---|---|
| [`latest-real.json`](latest-real.json) | real daily returns of the 10 Fama-French industry portfolios, value-weighted (URL, hash and retrieval time in `data/MANIFEST.json`) | **yes** |
| [`latest.json`](latest.json) | labelled synthetic data, for tests | no |

## Measured result

Run `2026-09-07T00:12:00+00:00` · 10 assets · chronological split:
train 2014-09-09 to 2021-10-21 (1,794 days), test 2021-10-22 to 2026-07-31 (1,197 days) ·
CVaR at α = 0.9 (daily loss)

| Method | CVaR in sample | CVaR out of sample | Optimism (out − in) |
|---|---:|---:|---:|
| deterministic (mean only) | 0.0312 | 0.0522 | +0.0210 |
| robust (box) | 0.0208 | 0.0233 | +0.0025 |
| CVaR-90 | 0.0171 | 0.0160 | −0.0011 |
| equal weight | 0.0198 | 0.0180 | −0.0018 |
| SAA mean-variance | 0.0168 | 0.0149 | −0.0019 |

The mean-only plan puts all weight in one asset and its tail loss out of sample
is 67% worse than it looked in sample; the risk-aware methods do not show that gap.

## What this does *not* establish

- **Staffing.** `staffing_reported` is `false`: there is no public series of
  per-unit hospital staffing demand to download, and a proxy would not make it a
  staffing study.
- **Generality.** One market history and one chronological split. The result
  shows the method on real data; it is not evidence that one method wins in
  other periods or asset sets.
