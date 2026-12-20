# Drift Watch

Checks each new batch of tabular data against a reference before it reaches a model, and raises an alert when a column drifts (PSI and Kolmogorov-Smirnov test), gains missing values, holds impossible values or shows categories never seen before, with an HTML report that shows the evidence.

[![CI](https://github.com/Hardbadidx/drift-watch/actions/workflows/ci.yml/badge.svg)](https://github.com/Hardbadidx/drift-watch/actions/workflows/ci.yml)

**Live demo (runs in your browser):** https://hardbadidx.github.io/drift-watch/

![Drift Watch: a checked batch with one column flagged as drifted, evidence per column and reference-vs-batch bars](docs/screenshot.png)

## The problem

A model is trained once, but the data it scores keeps changing. Upstream systems change units, rename codes or stop filling a field, and customers change. The model keeps answering, so nothing crashes: the predictions just get worse.

- In a study of 32 datasets from four industries (healthcare operations, transportation, finance and weather), each with four standard model types, Vela et al. (2022) **observed temporal model degradation in 91% of cases**.
- Gartner estimates that poor data quality costs organisations **at least $12.9 million a year** on average (Gartner, n.d.).
- Google built data validation into its production ML platform (TFX), where it is used by **hundreds of product teams to monitor several petabytes of production data per day**, because errors in input data "can nullify any benefits" of better training and inference (Breck et al., 2019).

So an ML engineer who ships a model also needs a cheap, explainable check on every incoming batch, with measured detection and false-alarm rates rather than a threshold copied from a blog post.

## What it does

1. **Learns a reference profile** (`driftwatch/monitor.py`, `fit_reference`): for each column its type (numeric or categorical, inferred or from a schema), missing-value rate, 10 quantile bins and the sorted values for numeric columns, category shares for categorical columns, and a valid range (declared in a schema, or the reference min/max widened by 10% of the span).
2. **Checks a new batch** (`check_batch`) column by column:
   - **Drift**: Population Stability Index (PSI) on the reference bins or categories, and for numeric columns a two-sample **Kolmogorov-Smirnov** test (written in NumPy, checked against SciPy in the tests).
   - **Missing values**: alert when the missing share rises by more than 5 points *and* by more than 3 binomial standard errors.
   - **Range**: share of values outside the valid range, or not readable as numbers.
   - **New categories**: share of labels never seen in the reference (catches `MY` → `my` too).
   - **Schema**: a column that disappeared, and extra columns (reported, not alerted).
3. **Decides** (`decide`) with thresholds tuned on dev data and then frozen (`driftwatch/config.py`): a numeric column drifts only if PSI ≥ 0.15 **and** the KS test is significant (α = 0.001, Bonferroni-split over the numeric columns), because KS alone flags harmless day-to-day wobble in large batches.
4. **Reports**: a console summary, a self-contained HTML report (`--html`, example: [`docs/sample_report.html`](docs/sample_report.html)), JSON (`--json`) and an exit code for pipelines (`--fail-on-alert`).
5. **Browser version** (`index.html`, `docs/driftwatch.js`): explore sample batches or check your own two CSV files without uploading them. A test checks that the JavaScript port gives the same numbers and alerts as the Python package.

## How to use it

Requires Python 3.10+ and NumPy (pytest and SciPy only for the tests).

```bash
git clone https://github.com/Hardbadidx/drift-watch
cd drift-watch
pip install -r requirements.txt
python -m driftwatch data/reference.csv data/samples/out_of_range_age.csv --schema data/schema.json --html report.html
python -m driftwatch reference.csv todays_batch.csv --json result.json --fail-on-alert   # exit code 1 on any alert
```

```python
from driftwatch import fit_reference, monitor, read_csv, render_html

profile = fit_reference(read_csv("data/reference.csv"))          # optional schema: {column: {type, min, max}}
result = monitor(profile, read_csv("data/samples/new_category_country.csv"))
print(result["status"], result["alerts"])                         # ALERT {'country': ['new_category', 'drift']}
open("report.html", "w").write(render_html(result))
```

Experiments and tests:

```bash
python -m pytest -q                   # 38 tests, no API key, no downloads
python data/generate.py               # rebuild data/reference.csv, schema.json and data/samples/
python eval/tune.py                   # threshold search on dev only (4,140 settings)
python eval/run_dev.py                # dev evaluation with the frozen thresholds
python eval/run_holdout.py --verify   # reproduce the recorded held-out run
python eval/diagnostics.py            # why the held-out misses happened
python eval/build_site_data.py        # data for the browser demo
```

## How accurate is it?

**Data.** Synthetic online-shop checkout sessions with nine columns: age, monthly income, credit score, basket value, minutes on site, items in cart, device, marketing channel and country. Basket value depends on income and items depend on time on site, so the columns are related as in real data. Clean batches vary a little from day to day (means, category mixes and missing rates move slightly), so a monitor that flags every wobble gets punished.

**Method.** The **dev set** is a 10,000-row reference and 200 batches of 2,000 rows: 80 clean and 120 with exactly one planted problem on one random column (six kinds × mild/strong × 10). On dev I searched 4,140 threshold settings with a rule fixed in advance (`eval/tune.py`): false-alarm rate at most 5%, then highest detection, then fewest wrong-column alerts, then the most conservative thresholds. Then I **froze** the four files that decide every alert (SHA-256 hashes in `eval/FROZEN.txt`, checked by a test and by CI) and only then wrote the **held-out set** (`eval/holdout_data.py`): a different customer population for the reference (8,000 rows), 70 clean batches (30 of 2,000 rows, 30 of only 500 rows, 10 "busy days" with twice the normal variation) and 90 drifted batches: the six dev kinds on 500-row batches and **six kinds never seen on dev**. It was run **once**, on 15 December 2026; the result is `eval/holdout_first_run.json`.

A drifted batch counts as **detected** only if the planted column raised an alert (for "two columns at once", both columns). A **false alarm** is any alert on a clean batch. Intervals are 95% Wilson intervals.

| | Dev (first and only tuning set) | Held-out (first run) |
|---|---|---|
| Batches | 200 (80 clean, 120 drifted) | 160 (70 clean, 90 drifted) |
| **Detection rate** | **98.3%** (118/120; CI 94.1–99.5%) | **77.8%** (70/90; CI 68.2–85.1%) |
| **False-alarm rate** | **0.0%** (0/80; CI 0–4.6%) | **1.4%** (1/70; CI 0.3–7.7%) |
| Alerts on wrong columns, per drifted batch | 0.00 | 0.01 |

**By kind of problem**

| Planted problem | Dev | Held-out |
|---|---|---|
| Mean shift (0.35 or 0.8 sd) | 20/20 | 5/5 (500-row batches) |
| Spread change (×1.4 or ×2) | 20/20 | 5/5 (500-row batches) |
| Category mix (12% or 30% of rows moved) | 18/20 | 5/5 (500-row batches) |
| Missing spike (+6 or +25 points) | 20/20 | 5/5 (500-row batches) |
| Out of range (1.5% or 6% impossible values) | 20/20 | 5/5 (500-row batches) |
| New category (2% or 8% of rows) | 20/20 | 5/5 (500-row batches) |
| *New:* unit change (money column ×100) | – | 10/10 |
| *New:* missing written as a placeholder (0, -1, "unknown") | – | 10/10 |
| *New:* letter case change (`MY` → `my`) | – | 10/10 |
| *New:* two columns drift at once | – | 10/10 |
| *New:* tiny shift (0.15 sd) | – | **0/10** |
| *New:* broken correlation (basket value no longer follows income) | – | **0/10** |

**Known misses, honestly**

- **Tiny shifts (0/10).** For 7 of the 10 the KS test *was* significant, but PSI stayed between 0.04 and 0.11, under the frozen 0.15. The other 3 were on *items in cart*, a whole-number column where adding 0.15 sd and rounding leaves most values unchanged (PSI ≤ 0.007). Whether a 0.15 sd shift should page someone is a product decision; this monitor is tuned not to.
- **Broken correlation (0/10).** After shuffling, the correlation between log income and log basket value fell from 0.486 in the reference to between −0.03 and 0.05, but each column on its own looked normal (PSI ≤ 0.009). Single-column tests cannot see this; it needs a multivariate check or monitoring of the model's own outputs.
- **One false alarm.** A clean 500-row batch where the channel mix moved just past the threshold (PSI 0.051 vs 0.05). Categorical PSI has no significance test, so small batches are noisier.
- **Dev was easier than held-out.** All dev batches had 2,000 rows and the dev severities were moderate, so the tuning search had many equally good settings; the tie-break toward conservative thresholds decided between them.

**Why PSI and KS together?** On dev, the best KS-only setting found the same 98.3% but raised false alarms on 5% of clean batches and 0.16 wrong-column alerts per drifted batch; PSI-only and PSI+KS tied at 98.3% with no false alarms, and the tie-break chose PSI+KS. The textbook PSI cut-off of 0.25 (0.20 for categories) would have detected only 90.0% on dev. A post-hoc check on the held-out set (not the reported result, and not used to change anything) shows the trade-off: KS-only would have caught 7 of the 10 tiny shifts (85.6% overall) but with 13 false alarms in 70 clean batches (18.6%), 12 of them on 2,000-row batches, where KS is sensitive to harmless variation (`eval/diagnostics.json`).

## Limitations

- Synthetic data only; the thresholds are tuned to this generator's day-to-day variation. On real data, re-tune them on a few weeks of known-good batches before trusting the alert rate.
- Univariate checks only: no correlation, interaction or label/concept drift (it watches inputs, not model accuracy).
- One reference snapshot; no seasonality-aware or rolling reference.
- Categorical PSI has no significance test, so very small batches (hundreds of rows) give more false alarms.
- The KS p-value is the asymptotic one (as in SciPy's `method="asymp"`); with many tied values (whole numbers) it is conservative.
- Batches are read fully into memory (fine for up to a few million values per column).

## Project layout

```
driftwatch/          the package
  monitor.py         read CSV, fit_reference, check_batch, decide, monitor
  stats.py           PSI, two-sample KS test, Wilson interval (NumPy)
  config.py          frozen thresholds
  report.py          self-contained HTML report
  data.py            synthetic checkout data and the dev drift types
  __main__.py        command line
data/                reference.csv, schema.json, samples/ (6 example batches), generate.py
eval/                tune.py, run_dev.py, freeze.py, FROZEN.txt, holdout_data.py, run_holdout.py,
                     diagnostics.py, build_site_data.py and their JSON results
docs/                driftwatch.js (browser port), site_data.js, screenshot.png, sample_report.html
tests/               38 tests: statistics, monitor, data, CLI and report, JS/Python parity, reproducibility
index.html           the live demo (GitHub Pages)
```

## How this was built

I designed and directed this project and built it with Claude (Anthropic's AI assistant) as a coding partner. Every number above comes from the code and data in this repository and can be reproduced with the tests.

Kshitij Gund · [LinkedIn](https://www.linkedin.com/in/kshitijgund22)

## References

Breck, E., Polyzotis, N., Roy, S., Whang, S. E., & Zinkevich, M. (2019). Data validation for machine learning. In *Proceedings of the 2nd SysML Conference*. https://research.google/pubs/data-validation-for-machine-learning/

Gartner. (n.d.). *Data quality: Best practices for accurate insights*. Retrieved December 15, 2026, from https://www.gartner.com/en/data-analytics/topics/data-quality

Vela, D., Sharp, A., Zhang, R., Nguyen, T., Hoang, A., & Pianykh, O. S. (2022). Temporal quality degradation in AI models. *Scientific Reports, 12*, Article 11654. https://doi.org/10.1038/s41598-022-15245-z
