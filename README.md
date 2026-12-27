# Telecom customer churn

Can billing, usage and service history help identify cancellations in the next month? This reproducible experiment generates 8,000 fictional subscriber records, compares five classifier families and serves the selected model through a local REST API and interactive dashboard.

![Held-out metrics and validation scores](benchmark.svg)

### Run locally

Use a fresh Python 3.12 environment from this directory.

```sh
python -m venv .venv
# Windows PowerShell users can activate with .venv\Scripts\Activate.ps1
source .venv/bin/activate
python -m pip install -r requirements.txt
python pipeline.py
python -m unittest -v
python -m streamlit run app.py
```

The **Cohorts** tab filters accounts by plan and network. Compare cancellations across tenure bands or download the filtered rows. **Risk calculator** scores a sample account while **Model comparison** separates validation scores from the final test.

### Try the scoring API

In a second terminal with the same environment activated, run `python -m uvicorn api:app` and open [interactive API docs](http://127.0.0.1:8000/docs). Send a POST to `/predict` with this sample JSON.

```json
{"contract":"Monthly","tenure":6,"monthly_bill":700,"tickets":2,"outages":1}
```

The response includes a probability, model name and fields filled from training medians or modes. Unknown inputs and out-of-range values return HTTP 422. Use `GET /health` to check that the trained model loads. Only load artifacts you generated locally. Run the pipeline again after changing dependencies or training code and restart the API.

### Experiment

1. [Generate a cohort](cohort.py) with 21 predictors, a fictional account identifier and a binary outcome. Cancellation depends on a noisy combination of service incidents, payment history, usage and contract. Some bills are missing.
2. [Group accounts in SQLite](analysis.sql) and check totals. Of 8,000 accounts, 1,932 cancel (24.15%). The monthly plan has 1,429 cancellations among 4,378 accounts. This reflects the generator assumptions.
3. [Split and fit](pipeline.py) with 4,800 training, 1,600 validation and 1,600 test rows. Exclude the identifier and label. Fit imputation, scaling and categorical encoding only on training rows.
4. Compare logistic regression, a decision tree, a random forest, extra trees and two XGBoost depths on validation ROC-AUC. Only the validation winner is scored on the test set.

| Selected model | Test ROC-AUC | Average precision | Brier loss |
|---|---:|---:|---:|
| XGBoost, depth 2 | 0.8607 | 0.6949 | 0.1215 |

See [metrics](metrics.json), [SQL output](segments.csv), [Power BI setup and measures](powerbi.md) and [tests](test_churn.py). The results are from the seeded simulation. A real deployment would need authorised data, out-of-time evaluation and probability calibration checks. A score alone cannot identify an effective retention intervention.
