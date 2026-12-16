# Drift Watch

Checks each new batch of a model's input data against the data it was trained on, using PSI, the Kolmogorov-Smirnov test, missing-value, valid-range and unseen-category checks, and says which columns changed and why, in the terminal, in an HTML report or in the browser.

[![CI](https://github.com/Hardbadidx/drift-watch/actions/workflows/ci.yml/badge.svg)](https://github.com/Hardbadidx/drift-watch/actions/workflows/ci.yml)

**Live demo (runs in your browser):** https://hardbadidx.github.io/drift-watch/

![Drift Watch: a batch where 2% of delivery distances arrived in metres is flagged on the delivery_km column](docs/screenshot.png)

## The problem

A model is trained on yesterday's data and used on today's. When today's data changes (a new customer group, an upstream bug, a unit change, a renamed category), the model keeps producing answers, just worse ones, and nothing crashes to tell you.

- Models age. Across 32 datasets from four industries and four standard model types, Vela et al. (2022) observed temporal quality degradation in **91%** of cases.
- Data errors are an everyday production problem, not a rare one. Google built data validation into its ML platform; it is used by hundreds of product teams to continuously check several petabytes of production data per day (Breck et al., 2019).
- The most common drift alarm in industry, the Population Stability Index with "rule of thumb" cut-offs of 0.10 and 0.25, is usually applied without reference to false-alarm or miss rates, and its behaviour depends on sample size and number of bins (Yurdakul & Naranjo, 2020).

So an ML engineer who looks after a model in production needs a monitor that catches real input changes early, does not cry wolf on normal day-to-day variation, and has a measured false-alarm rate and miss rate. That is what this project builds and tests.

## What it does

1. **Profiles the reference data** (`driftwatch/profile.py`): for each numeric column, the decile bins and their shares, the missing rate, the usual range (0.1st to 99.9th percentile), an optional hard valid range, and a 5,000-value sample for the KS test; for each categorical column, the categories and their shares. The profile is plain JSON, so the raw training data does not need to be kept next to the monitor.
2. **Checks a new batch** (`driftwatch/monitor.py`), column by column:
   - **Distribution drift (numeric):** PSI over the reference deciles, and the two-sample Kolmogorov-Smirnov test. KS alerts only when it is significant (p < 0.001) *and* the gap is large enough (D ≥ 0.08), so big batches do not alert on trivial differences.
   - **Distribution drift (categorical):** PSI over the category shares, plus an alert when values never seen in training make up 0.5% or more of the batch.
   - **Data quality:** missing-rate increases (at least 1 percentage point and 4 standard errors), values outside the hard valid range (any), and values outside the usual range (1% or more of the batch).
   - Missing or extra columns, and empty batches.
3. **Reports** in the terminal (exit code 1 when anything alerts, so it can stop a pipeline), as JSON, or as a self-contained HTML page with reference-vs-batch charts for every column (`driftwatch/report.py`). The same checks run in the browser demo (`docs/drift.js`); a test checks that the JavaScript and Python give the same results.
4. **Comes with labelled synthetic data** (`driftwatch/data.py`): online orders (order value, items, discount, customer age, account age, delivery distance, hour, payment method, device, region), with harmless day-to-day variation (weekends have bigger baskets and more mobile orders) and six kinds of planted drift at three sizes.

## How to use it

Requires Python 3.10+ and numpy.

```bash
git clone https://github.com/Hardbadidx/drift-watch
cd drift-watch
pip install -r requirements.txt
python -m driftwatch profile reference.csv -o profile.json
python -m driftwatch check profile.json todays_batch.csv --html report.html --json report.json
python -m driftwatch check reference.csv todays_batch.csv      # build the profile on the fly
```

Try it on the sample data in `data/` (made by `python data/generate.py`):

```bash
python -m driftwatch check data/reference.csv data/batch_clean.csv      # status OK, exit code 0
python -m driftwatch check data/reference.csv data/batch_drifted.csv --html report.html
#   ALERT delivery_km     31 value(s) outside the valid range 0 to 500; 3.2% of values outside the usual range ...
#   ALERT payment_method  unseen values (3.7%): 'crypto'; category mix changed: PSI 0.222
```

The CSVs need a header row and the same column names. Columns where every value is a number are treated as numeric; blanks, `NA`, `nan` and `null` count as missing.

```python
from driftwatch import read_csv, build_profile, check_batch, render_html

profile = build_profile(read_csv("reference.csv"))
report = check_batch(profile, read_csv("todays_batch.csv"))
print(report["status"], report["alert_columns"])
open("report.html", "w").write(render_html(report, profile))
```

Experiments and tests:

```bash
python -m pytest -q                   # 54 tests, no API key, no downloads
python eval/tune.py                   # choose thresholds on dev (144 settings)
python eval/run_dev.py                # the dev run
python eval/run_holdout.py --verify   # reproduce the recorded held-out run
python eval/diagnostics.py            # misses and false alarms, batch by batch
python eval/build_site_data.py        # data for the browser demo
```

## How accurate is it?

**Method.** The **dev set** (`eval/dev_data.py`) is 180 batches of 300 to 3,000 orders: 72 clean (weekday or weekend) and 108 with one planted drift each, 6 kinds × 3 sizes × 6 batches. On dev I chose the thresholds from 144 settings by one rule fixed in advance: catch the most planted drifts while keeping false alarms on clean dev batches at or below 5% (`eval/tuning_grid.json`; 32 settings met the false-alarm limit). Then I **froze** the seven files that decide every alert and score (SHA-256 hashes in `eval/FROZEN.txt`, checked by a test and by CI) and only then wrote the **held-out set** (`eval/holdout_data.py`): 250 new batches from a new seed, with sizes from 150 to 5,000 rows, magnitudes jittered by ×0.8 to ×1.25, different drift-column pairings, and 60 batches with **five kinds of drift never seen on dev**. It was run **once**; the result is `eval/holdout_first_run.json`.

A drifted batch counts as **caught** only when an alert is raised on the column that was changed. A **false alarm** is any alert on a clean batch. Brackets are 95% Wilson intervals.

| Measure | Dev | Held-out (first and only run) |
|---|---|---|
| Drifted batches caught | 93/108 = **86.1%** (78.3–91.4) | 103/150 = **68.7%** (60.9–75.5) |
| · six dev kinds of drift | 93/108 = 86.1% | 73/90 = **81.1%** (71.8–87.9) |
| · five new kinds of drift | – | 30/60 = **50.0%** (37.7–62.3) |
| False alarms on clean batches | 0/72 = **0.0%** (0.0–5.1) | 3/100 = **3.0%** (1.0–8.5) |
| Alerts that were on a changed column (precision) | 93/98 = **94.9%** | 109/119 = **91.6%** |
| Alerts on unchanged columns, per column checked | 5/1692 = 0.3% | 10/2314 = 0.4% |
| Planted columns flagged (recall) | 93/108 = 86.1% | 109/186 = 58.6% |

The held-out recall is lower than its batch detection rate because two new kinds change several columns at once (3 for a new segment, 2 for a broken correlation), and each one counts.

**Caught, by kind and size of drift** (dev / held-out)

| Kind of drift | Small | Medium | Large |
|---|---|---|---|
| Mean shift (0.1 / 0.25 / 0.5 SD) | 2/6 · 1/5 | 6/6 · 3/5 | 6/6 · 5/5 |
| Spread change (+15 / 30 / 60%) | 5/6 · 4/5 | 6/6 · 5/5 | 6/6 · 5/5 |
| Missing values (+3 / 8 / 25% of rows) | 6/6 · 5/5 | 6/6 · 5/5 | 6/6 · 5/5 |
| Unit error (0.5 / 2 / 10% of rows ×100 or ×1000) | 3/6 · 3/5 | 6/6 · 4/5 | 6/6 · 5/5 |
| Category mix (3 / 8 / 20% of rows moved) | 0/6 · 0/5 | 6/6 · 3/5 | 6/6 · 5/5 |
| New category (1 / 3 / 10% of rows) | 5/6 · 5/5 | 6/6 · 5/5 | 6/6 · 5/5 |

**New kinds, held-out only (never seen while tuning)**

| Kind of drift | Caught |
|---|---|
| Renamed category ('ewallet' → 'e-wallet') | 12/12 |
| New customer segment, 10–35% of rows | 10/12 |
| Default value instead of blank, 5–20% of rows | 8/12 |
| Values rounded to whole units | **0/12** |
| Broken relationship between two columns | **0/12** |

**Known misses and false alarms (held-out)**

- **Broken relationships are invisible to it.** When basket size was shuffled across rows, every column kept exactly its old distribution, so all five checks passed in all 12 batches. Catching this needs multivariate checks (correlations, or a model trained to tell reference rows from batch rows).
- **Rounding is invisible to it.** Rounding delivery distance or order value to whole units changes the precision, not the distribution, so PSI and KS stay low (0/12).
- **Small drifts are often missed:** a 0.1 SD mean shift was caught in 1 of 5 batches and a 3% category move in 0 of 5. Medium category moves were caught in only 3 of 5 (the two misses were 7% and 9% moves in the region column, one of them in a 205-row batch).
- **A broken default** filling 5% of a column was missed in all 4 batches at that size; 10% and 20% were caught in 8 of 8.
- **All 3 false alarms were on the device column** (category PSI 0.053 to 0.064 against a threshold of 0.05), in batches of 165, 208 and 529 rows; two were weekend batches, which naturally have more mobile orders. Dev batches were never smaller than 300 rows, so tuning never saw how noisy PSI is in very small batches. That is the sample-size effect Yurdakul and Naranjo (2020) warn about.
- Smaller batches are harder in general: for the six dev kinds, 23/30 (76.7%) were caught in held-out batches under 500 rows and 50/60 (83.3%) at 500 rows or more.
- On dev, the misses were all small drifts (`eval/diagnostics.json` lists every miss and false alarm by batch).

## Limitations

- **Synthetic data, written by the same person as the monitor.** The held-out set adds new kinds of drift, sizes and a new seed, but real data has messier changes, seasonality and correlated columns. The numbers say how well the checks find these planted problems, not how they will do on a given real system.
- **One column at a time.** It cannot see changes in the relationships between columns, as the broken-relationship test shows.
- **Fixed thresholds.** They do not adapt to batch size; small batches get more false alarms on categorical PSI. A sample-size-aware threshold (or a bootstrap null distribution per batch size) would be the next step.
- **No label or prediction monitoring.** It watches the inputs only. Input drift does not always hurt the model, and the model can get worse without input drift.
- **No alert history.** Each batch is judged on its own; slow drift over many batches, alert grouping and silencing are not handled.
- The browser version keeps every reference value for the KS test when you upload your own reference, while the Python version samples 5,000; results can differ slightly for large references.

## Project layout

```text
drift-watch/
├── driftwatch/
│   ├── data.py       # synthetic orders, planted drifts, CSV read/write   (frozen)
│   ├── profile.py    # reference profile as JSON                         (frozen)
│   ├── checks.py     # PSI, KS test, missing-rate z, Wilson interval     (frozen)
│   ├── monitor.py    # runs every check on every column                  (frozen)
│   ├── config.py     # thresholds chosen on dev                          (frozen)
│   ├── report.py     # self-contained HTML report
│   └── __main__.py   # command line
├── data/              # generate.py and the sample CSVs it writes
├── eval/
│   ├── dev_data.py, common.py                                            (frozen)
│   ├── tune.py, run_dev.py, freeze.py, holdout_data.py, run_holdout.py, diagnostics.py, build_site_data.py
│   ├── FROZEN.txt
│   └── tuning_grid.json, dev_results.json, holdout_first_run.json, diagnostics.json, *_records.json
├── docs/
│   ├── drift.js      # the same checks in JavaScript, for the demo
│   ├── site_data.js  # demo reference profile, 10 example batches, results
│   └── screenshot.png
├── index.html        # live demo (GitHub Pages)
├── tests/            # 54 pytest tests, incl. JS-vs-Python and README-vs-results checks
├── requirements.txt
└── .github/workflows/ci.yml   # tests on Python 3.10 and 3.13
```

## How this was built

I designed and directed this project and built it with Claude (Anthropic's AI assistant) as a coding partner. Every number above comes from the code and data in this repository and can be reproduced with the tests.

Kshitij Gund · [LinkedIn](https://www.linkedin.com/in/kshitijgund22)

## References

Breck, E., Polyzotis, N., Roy, S., Whang, S. E., & Zinkevich, M. (2019). Data validation for machine learning. In *Proceedings of Machine Learning and Systems 1 (SysML 2019)*. https://research.google/pubs/data-validation-for-machine-learning/

Vela, D., Sharp, A., Zhang, R., Nguyen, T., Hoang, A., & Pianykh, O. S. (2022). Temporal quality degradation in AI models. *Scientific Reports, 12*, Article 11654. https://doi.org/10.1038/s41598-022-15245-z

Yurdakul, B., & Naranjo, J. (2020). Statistical properties of the population stability index. *Journal of Risk Model Validation, 14*(4), 89–100. https://doi.org/10.21314/JRMV.2020.227
