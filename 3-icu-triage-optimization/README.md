# ICU Triage Optimization

> Pareto frontiers over alert thresholds and review-capacity triage — the join between the healthcare models and the operations-research framing, demonstrated rather than asserted.

**Repository:** `4.0-Decision-Intelligence-Framework` &middot; **Pillar:** Healthcare Safety

## Status

Working code, **26 passing tests**, and one measured run on real ICU charting.

The reportable run uses the **PhysioNet MIMIC-IV open-access demo**: 134 ICU stays
and 5,303 test observations. It compares a risk model with a single-threshold
alarm at matched sensitivity.

**The finding.** At 80% sensitivity the model gives **18.59%** fewer false alerts
than the single-threshold alarm (31.76 to 25.85 per 100 observations). On the
pooled frontier, 52 of the 60 baseline operating points are dominated by the model.

**Limits.** The model was trained on about 100 ICU stays. The shape of the frontier
demonstrates the method; its position is not an estimate of clinical performance,
and no clinical conclusion follows.

Last reportable run: `2026-09-06T23:58:50+00:00`

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests/ -q     # 26 tests
python -m data.fetch           # downloads the public source data
python -m src.demo --real      # the measured run -> results/latest-real.json
python -m src.demo             # demo on synthetic data -> results/latest.json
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
  |-- mimicvitals.py
  |-- physionet.py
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
  |-- frontier.py
  |-- site.py
  |-- sitekit.py
  |-- triage.py
tests/
  |-- test_data_layer.py
  |-- test_triage.py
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
cp -r website/ ../my-3-icu-triage-optimization-site && cd ../my-3-icu-triage-optimization-site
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
