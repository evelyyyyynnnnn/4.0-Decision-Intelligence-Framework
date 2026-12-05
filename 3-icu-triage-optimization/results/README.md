# Results — ICU Triage Optimization

This file is the only source for the numbers quoted elsewhere in this
repository; if a figure is not here with a run date, it is not cited.

| File | Data | Reportable |
|---|---|---|
| [`latest-real.json`](latest-real.json) | PhysioNet MIMIC-IV clinical database demo, open access (file hashes and retrieval times in `data/MANIFEST.json`) | **yes** |
| [`latest.json`](latest.json) | labelled synthetic data, for tests | no |

## Measured result

Run `2026-09-06T23:58:50+00:00` · 134 ICU stays built (140 in file, 6 too short) ·
5,303 test observations, event rate 0.310 · events: SpO2 < 90% or MAP < 65 mmHg ·
60 operating points each for the model and a single-threshold baseline

**False alerts at matched sensitivity (per 100 observations)**

| Target sensitivity | Model | Baseline | Reduction |
|---|---:|---:|---:|
| 0.70 | 20.37 | 23.74 | 14.22% |
| 0.80 | 25.85 | 31.76 | 18.59% |
| 0.90 | 36.30 | 45.86 | 20.85% |
| 0.95 | 45.11 | 54.93 | 17.89% |

Pooled frontier: 52 of the 60 baseline points are dominated by a model point;
3 of the 60 model points are dominated. Hypervolume 84.45 (model) vs 81.60 (baseline).

## What this does *not* establish

- **Achievable clinical performance.** `cohort_is_a_demonstration_not_a_study`
  is `true`. The frontier is drawn from a model trained on about 100 ICU stays:
  its shape demonstrates the method, its position is not an estimate of what a
  deployed system would achieve.
- **Comparability with other projects.** These figures are for this project's
  combined event definition. They are not the 19.36% hypotension result of
  `2.0-Healthcare-Ai-Systems/2-icu-early-warning`, which uses a different model
  and comparison.
