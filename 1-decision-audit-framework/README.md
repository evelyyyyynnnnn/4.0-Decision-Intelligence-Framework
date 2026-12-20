# Decision Audit Framework

> A hash-chained decision ledger with exact replay, versioned counterfactuals, and Shapley attribution — so "why did the system do that" has an answer that survives being checked.

**Repository:** `4.0-Decision-Intelligence-Framework` &middot; **Pillar:** Cross-cutting

## Status

Working code, **33 passing tests**, and one measured run on real credit records.

The reportable run logs a decision for each of the **1,000 cases in the Statlog
German Credit Data** (UCI Machine Learning Repository).

**The finding.** The hash chain is intact over all 1,000 decisions, **1,000 of
1,000** replay to the same action, and editing a single input field is detected.
Moving from policy 1.0 to 2.0 changes 15 decisions.

**Limits.** The credit records are real; the approval policy is not. It was written
for this project, not fitted to the data, and it barely separates good from bad
risks (lift 1.035). The result is about auditability, not credit-scoring accuracy.

Synthetic applications remain as the default demo, for tests.

Last reportable run: `2026-09-06T23:58:26+00:00`

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests/ -q     # 33 tests
python -m data.fetch           # downloads the public source data
python -m src.demo --real      # the measured run -> results/latest-real.json
python -m src.demo             # demo on synthetic or authored data -> results/latest.json
```

## Layout

```
data/
  |-- README.md
  |-- __init__.py
  |-- datakit.py
  |-- fetch.py
  |-- load.py
  |-- manifests/
  |-- sample/
docs/
  |-- DATA.md
  |-- METHOD.md
README.md
requirements.txt
results/
  |-- README.md
  |-- latest-real.json
  |-- latest.json
src/
  |-- __init__.py
  |-- attribution.py
  |-- demo.py
  |-- ledger.py
  |-- site.py
  |-- sitekit.py
tests/
  |-- test_audit.py
  |-- test_data_layer.py
website/
  |-- README.md
  |-- index.html
  |-- results.json
  |-- vercel.json
```

- `src/` &mdash; the implementation.
- `tests/` &mdash; pytest suite. These guard behaviour, not just imports.
- `results/latest-real.json` &mdash; the measured run on real data. Every figure quoted
  on this page traces back to this file.
- `results/latest.json` &mdash; the demo run on synthetic or authored data, for tests.
- `website/` &mdash; a self-contained static site, deployable to Vercel by copying the
  folder into its own repository. See `website/README.md`.

## The website

`website/` has no build step. To deploy it independently:

```bash
cp -r website/ ../my-1-decision-audit-framework-site && cd ../my-1-decision-audit-framework-site
git init && git add -A && git commit -m "site"
vercel deploy --prod
```

The page is regenerated from `results.json` by every `src.demo` run (the committed page
uses the `--real` run), so the
figures on the site and the figures the code produces cannot drift apart. Do not edit
numbers on the page by hand.

## Honesty note

Every figure quoted on this page comes from `results/latest-real.json`, a dated run
on real public data, and is explained in [`results/README.md`](results/README.md).
`results/latest.json` holds the demo run on synthetic or authored data; it is for
tests and is not a measured result. What the project does not establish is listed
under **Limits** above.
