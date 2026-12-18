# 4.0 — Decision Intelligence Framework

[![tests](https://github.com/evelyyyyynnnnn/4.0-Decision-Intelligence-Framework/actions/workflows/tests.yml/badge.svg)](https://github.com/evelyyyyynnnnn/4.0-Decision-Intelligence-Framework/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24094771.svg)](https://doi.org/10.5281/zenodo.24094771)

Making AI-assisted decisions auditable: log every decision so it can be replayed
and checked for tampering, optimise under uncertainty, and benchmark decision
frameworks against exact answers.

Part of a five-repository portfolio on verifiable AI for high-stakes decisions,
alongside secure agent infrastructure (`1.0`), healthcare safety (`2.0`), financial
stability (`3.0`) and shared tooling (`5.0`).

| | |
|---|---|
| Projects with a recorded run | **4 of 4** |
| Of which on real third-party data | **3 of 4** (the benchmark suite is synthetic by design) |
| Tests across the four suites | **116** |
| Most recent reportable run | 2026-09-09 |

## Projects

| Folder | Project | Data in the recorded run | Run | Tests |
|---|---|---|---|---|
| [`1-decision-audit-framework/`](1-decision-audit-framework/) | Decision-Audit Framework | Statlog German Credit Data (UCI) | 2026-09-06 | 33 |
| [`2-optimization-under-uncertainty/`](2-optimization-under-uncertainty/) | Optimization-Under-Uncertainty Library | Fama-French 10 industry daily returns | 2026-09-07 | 33 |
| [`3-icu-triage-optimization/`](3-icu-triage-optimization/) | Multi-Objective ICU Triage Optimization | PhysioNet MIMIC-IV open-access demo | 2026-09-06 | 26 |
| [`4-decision-benchmark-suite/`](4-decision-benchmark-suite/) | Decision-Framework Benchmark Suite | Closed-form tasks with exact oracles (synthetic by design) | 2026-09-09 | 24 |

## Headline result

### Decision-Audit Framework — [`1-decision-audit-framework/`](1-decision-audit-framework/)

Every one of the **1,000** credit decisions in the German Credit data is written to a
hash-chained ledger; replay reproduces **1,000 of 1,000** to the same action, and
editing a single input field (`installment_rate`) is detected at record **3**.
Exact Shapley attributions are computed for an individual decision.

Limits: the decision policy is authored, not fitted to this data (outcome lift
1.035), so the result concerns auditability, not credit-scoring accuracy. Source:
`1-decision-audit-framework/results/latest-real.json` (generated 2026-09-06T23:58:26Z).

For the other projects, the figures are in each project's own README and results
file, with the run date. No figure is quoted on this page unless it is.

## Repository layout

```
4.0-Decision-Intelligence-Framework/
├── 1-decision-audit-framework/
├── 2-optimization-under-uncertainty/
├── 3-icu-triage-optimization/
└── 4-decision-benchmark-suite/
```

Every project carries the same default skeleton: `README.md`, `src/`, `data/`, `results/`, `tests/`, `website/`.

## Ground rules

1. **No number without a run log.** Any figure quoted anywhere in this
   repository traces to that project's results file, with the run date inside it.
2. **No simulated data under a real claim.** Synthetic data is labelled
   `is_synthetic: true` and is never the source of a real-data figure.
3. **Adoption must be documentable** — named institutions, dated
   correspondence, registry statistics. None is claimed here.
4. **Third-party and forked code stays labelled** and is never counted.

## Licence

[Apache License 2.0](LICENSE). Third-party data and vendored code kept under
`*/data/` and `historical-archive/` carry their own terms and are labelled where
they appear.
