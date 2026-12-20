# Optimization Under Uncertainty

> Deterministic, sample-average, CVaR and robust formulations of the same allocation problem — fitted in-sample, judged out-of-sample, in portfolio allocation and hospital staffing.

**Repository:** `4.0-Decision-Intelligence-Framework` &middot; **Pillar:** Cross-cutting — the endeavor itself

## Status

Working code, **33 passing tests**, and one measured run on real market data.

The reportable run uses the daily returns of the **Fama-French 10 industry
portfolios**, split in time: fitted on 1,794 days (9 Sep 2014 to 21 Oct 2021) and
judged on the next 1,197 (22 Oct 2021 to 31 Jul 2026).

**The finding.** The plan that optimises the mean alone puts all its weight in one
asset, and its tail loss is **67% worse** out of sample than it looked in sample
(CVaR-90 0.0312 to 0.0522). The CVaR and mean-variance plans show no such gap.

**Limits.** One market history and one split; this is not evidence that one method
wins elsewhere. The staffing problem has no public data source, so it stays
simulated and is not reported as a result (`staffing_reported: false`).

Last reportable run: `2026-09-07T00:12:00+00:00`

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
  |-- marketdata.py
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
  |-- demo.py
  |-- evaluate.py
  |-- problems.py
  |-- site.py
  |-- sitekit.py
  |-- solvers.py
tests/
  |-- test_data_layer.py
  |-- test_optimization.py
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
cp -r website/ ../my-2-optimization-under-uncertainty-site && cd ../my-2-optimization-under-uncertainty-site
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
